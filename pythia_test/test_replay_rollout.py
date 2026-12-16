"""Unit tests for `pythia.interaction.replay` rollouts, coldstart compaction, fake Model, and CLI."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from pythia.interaction._cli_save import full_log_path, prepare_cli_save, public_log_path, resume_cli_save
from pythia.interaction.items import Instructions, Message, Reasoning, ToolCall, TurnSummary
from pythia.interaction.model import ModelContextWindowError, ModelSample, SampleParams, TokenUsage
from pythia.interaction.save import load_interaction_save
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
                            Reasoning("Verify patched file and update plan.", summary=("Check app.py",)),
                            ToolCall(name="exec_command", call_id="m3", arguments_json=json.dumps({"cmd": "cat app.py"})),
                            ToolCall(
                                name="update_plan",
                                call_id="m4",
                                arguments_json=json.dumps({"explanation": "Verified patch", "plan": [{"step": "Patch app.py", "status": "completed"}]}),
                            ),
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
                        tokens=None,
                        elapsed_seconds=0.05,
                    ),
                ]
            )

            save_prefix_p = ws / "saves" / "replay_sess"
            rec = run_model_rollout(
                fake,
                tp,
                workspace_root=ws,
                branch_at_turn=1,
                sample_params=SampleParams(token_trace="token_ids"),
                redact=lambda s: s.replace("TOPSECRET123", "[REDACTED]"),
                save_path=save_prefix_p,
            )
            self.assertEqual(rec["num_steps"], 3)
            self.assertEqual(rec["total_sampled_tokens"], 5)  # 3 + 2 + 0 (last step has tokens=None)
            self.assertEqual(rec["total_output_tokens"], 38)  # usage.output_tokens: 20 + 10 + 8
            self.assertEqual(rec["samples"][2]["output_tokens"], 8)
            self.assertEqual(rec["final_stop_reason"], "end_turn")
            self.assertEqual(rec["final_assistant_text"], "Updated VAL to 42.")
            self.assertEqual(
                rec["final_plan"],
                {"explanation": "Verified patch", "plan": [{"step": "Patch app.py", "status": "completed"}]},
            )
            self.assertIn("app.py", rec["modified_files"])
            self.assertEqual(rec["coldstart_compactions"], 2)  # 1 via icron compact() + 1 via ModelContextWindowError
            self.assertEqual(rec["samples"][0]["cached_tokens"], 64)

            # Verify canonical Pythia CLI save layout: PREFIX.jsonl (public) + PREFIX._private/context.jsonl (full) + TurnSummary + timestamps!
            pub_p = public_log_path(save_prefix_p)
            full_p = full_log_path(save_prefix_p)
            self.assertTrue(pub_p.is_file())
            self.assertTrue(full_p.is_file())
            self.assertEqual(rec["save_public_log"], str(pub_p))
            self.assertEqual(rec["save_full_log"], str(full_p))
            saved_ctx = load_interaction_save(full_p)
            self.assertIsInstance(saved_ctx.items[-1], TurnSummary)
            self.assertIsNotNone(saved_ctx.items[-1].timestamp)
            self.assertTrue(any(isinstance(it, Reasoning) for it in saved_ctx.items))
            self.assertTrue(any(isinstance(it, Message) and it.content == "Updated VAL to 42." for it in saved_ctx.items))
            # Public log redacts Reasoning as {"type": "nil"} and keeps exact 1-to-1 line count with full log!
            pub_lines = pub_p.read_text(encoding="utf-8").splitlines()
            full_lines = full_p.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(pub_lines), len(full_lines))
            self.assertTrue(any(json.loads(ln).get("type") == "nil" for ln in pub_lines))
            self.assertTrue(any(json.loads(ln).get("content") == "Updated VAL to 42." for ln in pub_lines))
            # Coldstart summary mirrored next to PREFIX.jsonl, and save is directly resumable via prepare_cli_save/resume_cli_save!
            self.assertTrue((ws / "saves" / "replay_sess.summary.md").is_file())
            resumed_ctx, _resumed_writer, resumed_inc = resume_cli_save(prepare_cli_save(save_prefix_p, resume=True))
            self.assertIsNone(resumed_inc)
            self.assertEqual(resumed_ctx.items, saved_ctx.items)
            self.assertIsNone(resumed_ctx.assert_model_ready())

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

    def test_run_model_rollout_toolset_icron_auto_coldstart_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "data.txt").write_text("alpha=123\nbeta=456\n", encoding="utf-8")
            tp = ws / "trace.jsonl"
            _write_trace(
                tp,
                [
                    {"type": "init", "prefix_id": "ctx_icron_cs", "model": "test"},
                    {"type": "message", "role": "user", "content": "Investigate data.txt and compute alpha + beta."},
                    {"type": "message", "role": "assistant", "content": "I will check data.txt shortly. " + ("notes " * 450)},
                    {"type": "tool_call", "name": "exec_command", "call_id": "c1", "arguments_json": json.dumps({"cmd": "cat data.txt"})},
                    {"type": "tool_result", "call_id": "c1", "output": format_exec_envelope("alpha=123\nbeta=456\n"), "success": True},
                    {"type": "message", "role": "user", "content": "Please verify the sum of alpha and beta from data.txt."},
                    {"type": "tool_call", "name": "exec_command", "call_id": "c2", "arguments_json": json.dumps({"cmd": "wc -l data.txt"})},
                    {"type": "tool_result", "call_id": "c2", "output": format_exec_envelope("2 data.txt\n"), "success": True},
                ],
            )

            class _IcronColdstartModel:
                def __init__(self) -> None:
                    self.seen_tool_names: List[List[str]] = []
                    self.seen_pointers: List[str] = []
                    self._step = 0

                def sample(self, context, *, tools=(), sample_params=None):
                    del sample_params
                    self.seen_tool_names.append([s.name for s in tools])
                    items = context.model_items()
                    self._step += 1
                    if self._step == 1:
                        pointer_text = next(
                            it.content for it in items
                            if isinstance(it, Message) and it.role == "user" and "compacted" in it.content
                        )
                        self.seen_pointers.append(pointer_text)
                        import re as _re
                        log_m = _re.search(r"saved in `([^`]+)`", pointer_text)
                        sum_m = _re.search(r"template is in `([^`]+)`", pointer_text)
                        line_m = _re.search(r'first line to "(Covers lines [^"]+)"', pointer_text)
                        assert log_m and sum_m and line_m, pointer_text
                        log_rel, sum_rel, first_line = log_m.group(1), sum_m.group(1), line_m.group(1)
                        code = (
                            "import json, pathlib, subprocess\n"
                            f"lines = pathlib.Path({log_rel!r}).read_text().splitlines()\n"
                            f"pathlib.Path({sum_rel!r}).write_text(text)\n"
                            "out = subprocess.check_output(['cat', 'data.txt'], text=True)\n"
                            "print(f'LOG_LINES={len(lines)}')\n"
                            "print(out.strip())\n"
                        )
                        return ModelSample(
                            items=(
                                ToolCall(
                                    name="icron",
                                    call_id="ic1",
                                    arguments_json=json.dumps({
                                        "code": code,
                                        "text": f"{first_line}\n\n## Goal\nSum alpha and beta from data.txt.\n",
                                    }),
                                ),
                            ),
                            stop_reason="tool_use",
                        )
                    return ModelSample(
                        items=(Message(role="assistant", content="alpha + beta = 579."),),
                        stop_reason="end_turn",
                    )

            model = _IcronColdstartModel()
            save_prefix_p = ws / "saves" / "icron_cs"
            rec = run_model_rollout(
                model,
                tp,
                model_name="fake-codex",
                workspace_root=ws,
                branch_at_turn=1,
                toolset="icron",
                auto_compaction_context_tokens=600,
                save_path=save_prefix_p,
            )
            self.assertEqual(rec["coldstart_compactions"], 1)
            self.assertEqual(model.seen_tool_names, [["icron"], ["icron"]])
            saved_full = load_interaction_save(full_log_path(save_prefix_p))
            self.assertFalse(any(isinstance(it, Instructions) for it in saved_full.items))
            self.assertEqual(len(model.seen_pointers), 1)
            self.assertEqual(rec["final_assistant_text"], "alpha + beta = 579.")
            self.assertEqual(rec["tool_status_counts"], {"ok": 1})
            summary_p = ws / "saves" / "icron_cs.summary.md"
            self.assertTrue(summary_p.is_file())
            summary_txt = summary_p.read_text(encoding="utf-8")
            self.assertIn("Covers lines 1", summary_txt)
            self.assertIn("Sum alpha and beta from data.txt.", summary_txt)
            self.assertFalse((ws / ".interaction").exists())

    def test_build_replay_context_follows_cli_instructions_flow(self) -> None:
        from pythia.interaction.replay import build_replay_context, canonical_replay_tool_specs

        specs = canonical_replay_tool_specs(".", toolset="icron")
        # Trace without Instructions -> no Instructions injected by default.
        ctx_none = build_replay_context(
            [{"type": "message", "role": "user", "content": "hi"}],
            model_name="m",
            tool_specs=specs,
        )
        assert ctx_none is not None
        self.assertFalse(any(isinstance(it, Instructions) for it in ctx_none.items))

        # Trace with recorded Instructions -> preserved when caller omits instructions.
        ctx_recorded = build_replay_context(
            [
                {"type": "instructions", "text": "From trace."},
                {"type": "message", "role": "user", "content": "hi"},
            ],
            model_name="m",
            tool_specs=specs,
        )
        assert ctx_recorded is not None
        self.assertEqual([it.text for it in ctx_recorded.items if isinstance(it, Instructions)], ["From trace."])

        # Explicit caller instructions override recorded ones.
        ctx_override = build_replay_context(
            [{"type": "instructions", "text": "From trace."}, {"type": "message", "role": "user", "content": "hi"}],
            model_name="m",
            tool_specs=specs,
            instructions="Explicit override.",
        )
        assert ctx_override is not None
        self.assertEqual([it.text for it in ctx_override.items if isinstance(it, Instructions)], ["Explicit override."])


if __name__ == "__main__":
    unittest.main()
