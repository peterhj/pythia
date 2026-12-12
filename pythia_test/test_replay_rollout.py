"""Unit tests for `pythia.interaction.replay` rollouts, coldstart compaction, fake Model, and CLI."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from pythia.interaction.items import Message, ToolCall
from pythia.interaction.model import ModelContextWindowError, ModelSample, SampleParams, TokenUsage
from pythia.interaction.replay import (
    AdaptiveFixSampler,
    BranchColdstartManager,
    ExecutionStatus,
    MissingFileFault,
    ModelAction,
    PartialObservationReplay,
    ProposedToolCall,
    ScriptedSampler,
    TraceEchoSampler,
    format_exec_envelope,
    parse_interaction_trace,
    run_branch_rollout,
    run_model_rollout,
    run_pass_at_k,
)
from pythia.interaction.replay.cli import main as replay_cli_main
from pythia.interaction.tokens import TokenRecord


def _write_trace(path: Path, items: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def _tc_pair(cid: str, name: str, args: dict, output: str, *, success: bool = True) -> list:
    out = format_exec_envelope(output, exit_code=(0 if success else 1)) if name == "exec_command" else output
    return [
        {"type": "tool_call", "name": name, "call_id": cid, "arguments_json": json.dumps(args)},
        {"type": "tool_result", "call_id": cid, "output": out, "success": success},
    ]


class _FakeReplayModel:
    """In-process `pythia.interaction.Model` double testing multi-turn tools, overflow recovery & icron compact."""

    name = "fake-replay-model"

    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.seen_contexts = []

    def sample(self, context, *, tools=(), sample_params=None) -> ModelSample:
        del tools, sample_params
        self.seen_contexts.append(list(context))
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class ReplayRolloutTests(unittest.TestCase):
    def test_pass_at_k_policies_and_adaptive_recovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="por_roll_") as td:
            ws = Path(td)
            items = [
                {"type": "init", "cwd": str(ws)},
                {"type": "message", "role": "user", "content": "Fix calc.py so add returns a + b"},
                *_tc_pair("c0", "exec_command", {"cmd": "cat calc.py"}, "def add(a, b):\n    return a - b\n"),
            ]
            tp = ws / "t.jsonl"
            _write_trace(tp, items)
            trace = parse_interaction_trace(tp, default_cwd=str(ws))

            r_opt = PartialObservationReplay(trace, 1, workspace_root=ws, enable_git_backing=False)
            r_pes = PartialObservationReplay(trace, 1, workspace_root=ws, exec_policy="pessimistic", enable_git_backing=False)

            buggy = "*** Begin Patch\n*** Update File: calc.py\n@@\n def add(a, b):\n-    return a - b\n+    return a * b\n*** End Patch\n"
            fixed = "*** Begin Patch\n*** Update File: calc.py\n@@\n def add(a, b):\n-    return a * b\n+    return a + b\n*** End Patch\n"
            verify_cmd = "python3 -c 'import calc; assert calc.add(2, 3) == 5'"

            def _ver(h) -> bool:
                return h.step("exec_command", {"cmd": verify_cmd}).status == ExecutionStatus.OK

            s_adapt = AdaptiveFixSampler(
                first_action=ModelAction(tool_calls=[ProposedToolCall("apply_patch", {"patch": buggy})]),
                verify_action=ModelAction(tool_calls=[ProposedToolCall("exec_command", {"cmd": verify_cmd})]),
                on_error_action=ModelAction(tool_calls=[ProposedToolCall("apply_patch", {"patch": fixed})]),
            )
            s_missing = ScriptedSampler(
                [
                    ModelAction(tool_calls=[ProposedToolCall("exec_command", {"cmd": "cat missing.py"})]),
                    ModelAction(assistant_text="Adapted after missing file.", done=True),
                ]
            )
            outs_pes = run_pass_at_k(r_pes, [s_adapt, s_missing], verifier=_ver)
            self.assertEqual([o.outcome for o in outs_pes], ["verified_pass", "unverifiable"])

            # Under optimistic exec_policy, s_missing recovers naturally instead of aborting!
            out_opt = run_branch_rollout(r_opt, s_missing)
            self.assertEqual(out_opt.outcome, "completed_unverified")
            self.assertEqual(out_opt.to_jsonl_items()[0]["type"], "replay_meta")

            # prefix policy stops cleanly at boundary, preserving prior valid turns
            s_prefix = ScriptedSampler(
                [
                    ModelAction(tool_calls=[ProposedToolCall("exec_command", {"cmd": "cat calc.py"})]),
                    ModelAction(tool_calls=[ProposedToolCall("exec_command", {"cmd": "cat missing.py"})]),
                ]
            )
            out_prefix = run_branch_rollout(r_pes, s_prefix, policy="prefix")
            self.assertEqual(out_prefix.outcome, "prefix_stopped")
            self.assertEqual(len([it for it in out_prefix.generated_items if it["type"] == "tool_result"]), 1)

            # fault_synthesizer forbidden in pessimistic, allowed in optimistic/prefix
            r_syn = PartialObservationReplay(
                trace, 1, workspace_root=ws, enable_git_backing=False,
                fault_synthesizer=lambda fault, _b: [f"# synth {fault.path}"],
            )
            with self.assertRaises(ValueError):
                run_branch_rollout(r_syn, s_prefix, policy="pessimistic")
            out_syn = run_branch_rollout(r_syn, s_prefix, policy="prefix")
            self.assertTrue(out_syn.synthetic_oracle_used)

    def test_run_model_rollout_coldstart_overflow_icron_compact_and_cli(self) -> None:
        with tempfile.TemporaryDirectory(prefix="por_model_") as td:
            ws = Path(td)
            items = [
                {"type": "init", "cwd": str(ws)},
                {"type": "message", "role": "user", "content": "Inspect secret=TOPSECRET123 in app.py and edit it"},
                *_tc_pair("c0", "exec_command", {"cmd": "cat app.py"}, "TOKEN = 'TOPSECRET123'\nVAL = 1\n"),
                *_tc_pair("c1", "exec_command", {"cmd": "echo done"}, "done\n"),
            ]
            tp = ws / "trace.jsonl"
            _write_trace(tp, items)

            patch_app = "*** Begin Patch\n*** Update File: app.py\n@@\n TOKEN = 'TOPSECRET123'\n-VAL = 1\n+VAL = 42\n*** End Patch\n"
            fake = _FakeReplayModel(
                [
                    # Step 0: apply_patch + request icron compact()
                    ModelSample(
                        items=(
                            ToolCall(name="apply_patch", call_id="m1", arguments_json=json.dumps({"patch": patch_app})),
                            ToolCall(name="icron", call_id="m2", arguments_json=json.dumps({"call": "compact()"})),
                        ),
                        stop_reason="tool_use",
                        usage=TokenUsage(input_tokens=100, output_tokens=20, cached_input_tokens=64),
                        tokens=TokenRecord(prefix_offset=64, prefix_token_ids=(1, 2, 3), sample_token_ids=(10, 11, 12)),
                        elapsed_seconds=0.1,
                    ),
                    # Step 1: read patched file (adds post-compaction items so a second compaction is valid)
                    ModelSample(
                        items=(
                            ToolCall(name="exec_command", call_id="m3", arguments_json=json.dumps({"cmd": "cat app.py"})),
                        ),
                        stop_reason="tool_use",
                        usage=TokenUsage(input_tokens=80, output_tokens=10, cached_input_tokens=32),
                        tokens=TokenRecord(prefix_offset=32, prefix_token_ids=(4, 5), sample_token_ids=(13, 14)),
                        elapsed_seconds=0.1,
                    ),
                    # Step 2: simulate context window overflow -> triggers automatic coldstart compaction retry!
                    ModelContextWindowError("too long"),
                    # Step 2 retry: final answer
                    ModelSample(
                        items=(Message(role="assistant", content="Updated VAL to 42."),),
                        stop_reason="end_turn",
                        usage=TokenUsage(input_tokens=90, output_tokens=8, cached_input_tokens=80),
                        tokens=TokenRecord(prefix_offset=80, prefix_token_ids=(6,), sample_token_ids=(15, 16, 17)),
                        elapsed_seconds=0.05,
                    ),
                ]
            )

            rec = run_model_rollout(
                fake,
                tp,
                workspace_root=ws,
                branch_at_turn=1,
                sample_params=SampleParams(token_trace="token_ids"),
                redact=lambda s: s.replace("TOPSECRET123", "[REDACTED]"),
            )
            self.assertEqual(rec["num_steps"], 3)
            self.assertEqual(rec["total_sampled_tokens"], 8)  # 3 + 2 + 3
            self.assertEqual(rec["coldstart_compactions"], 2)  # 1 via icron compact() + 1 via ModelContextWindowError
            self.assertEqual(rec["samples"][0]["cached_tokens"], 64)
            # Verify secret was redacted in initial prompt AND in live tool_result output (`m3`)!
            self.assertNotIn("TOPSECRET123", json.dumps([str(it) for it in fake.seen_contexts[0]]))
            m3_results = [it for it in fake.seen_contexts[-1] if getattr(it, "call_id", None) == "m3" and hasattr(it, "output")]
            self.assertEqual(len(m3_results), 1)
            self.assertIn("[REDACTED]", m3_results[0].output)
            self.assertIn("VAL = 42", m3_results[0].output)
            self.assertNotIn("TOPSECRET123", m3_results[0].output)

            # Verify lazy coldstart materialization (does NOT write replay_*.jsonl into CoW overlay before compact!)
            trace = parse_interaction_trace(tp, default_cwd=str(ws))
            rep = PartialObservationReplay(trace, 1, workspace_root=ws, enable_git_backing=False)
            h = rep.fork_branch("lazy_cs")
            with tempfile.TemporaryDirectory(prefix="por_cs_unit_") as csd:
                mgr = BranchColdstartManager("lazy_cs", Path(csd))
                from pythia.interaction.replay import build_replay_context, canonical_replay_tool_specs

                ctx = build_replay_context(rep.prompt_context(), model_name="m", tool_specs=canonical_replay_tool_specs(str(ws)))
                assert ctx is not None
                mgr.sync_to_branch(ctx, h)
                self.assertNotIn(mgr.rel_log, h.branch.overlay)

            # Verify CLI inspect + echo subcommands return 0 cleanly
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(replay_cli_main(["inspect", str(tp), "--turn", "1", "--workspace", str(ws)]), 0)
                self.assertEqual(replay_cli_main(["echo", str(tp), "--turn", "1", "--steps", "1", "--workspace", str(ws), "--non-stop"]), 0)
            self.assertIn("ExecPolicy: optimistic", buf.getvalue())
            self.assertIn("Trace-echo audit", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
