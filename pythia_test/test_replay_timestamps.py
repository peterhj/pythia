"""Unit tests for `pythia.interaction.replay.timestamps` inference, causal-bias eval, and integration."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Dict, Optional
import unittest

from pythia.interaction.replay import (
    PartialObservationReplay,
    TimeAnchor,
    evaluate_timestamp_inference,
    format_epoch_utc,
    format_exec_envelope,
    infer_trace_timestamps,
    parse_interaction_trace,
)
from pythia.interaction.replay.cli import main as replay_cli_main


def _git(cwd: Path, *args: str, env: Optional[Dict[str, str]] = None) -> str:
    full_env = {**os.environ, **(env or {})}
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=full_env,
        check=True,
    ).stdout


def _write_trace(path: Path, items: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


class ReplayTimestampInferenceTests(unittest.TestCase):
    def test_heuristics_anchors_causal_bias_eval_and_cli(self) -> None:
        # Build a realistic 3-turn trace with exact ground-truth recorded timestamps,
        # a real local git commit anchor in Turn 0, a `date` anchor in Turn 1, a stale
        # historical date inside `cat` output in Turn 2 (must be ignored!), and real
        # inter-turn idle gaps (+600s between Turn 0->1, +120s between Turn 1->2).
        with tempfile.TemporaryDirectory(prefix="por_ts_") as td:
            ws = Path(td)
            repo = ws / "app"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "test")
            _git(repo, "config", "user.email", "test@local")
            (repo / "a.py").write_text("X = 1\n", encoding="utf-8")
            _git(repo, "add", "a.py")

            # T0 = 1765800000.0 (2025-12-15T12:00:00Z)
            t0 = 1765800000.0
            # Turn 0:
            #   user arrives at t0 + 0.0
            #   sample 0 finishes at t0 + 5.0 (elapsed=5.0), emits 2 tool_calls:
            #     call_1: echo hi (wall=1.2 -> finishes at t0 + 6.2)
            #     call_2: git -C app commit (wall=0.8 -> committer date t0+6, finishes at t0 + 7.0)
            #   sample 1 finishes at t0 + 10.0 (elapsed=3.0) -> turn_summary (elapsed=10.0)
            commit_epoch = int(t0 + 6)
            commit_iso = format_epoch_utc(commit_epoch)
            c_out = _git(
                repo,
                "commit",
                "-m",
                "first commit",
                env={"GIT_AUTHOR_DATE": commit_iso, "GIT_COMMITTER_DATE": commit_iso},
            )

            # Turn 1 (after 600s user idle pause -> starts at t1 = t0 + 610.0):
            t1 = t0 + 610.0
            #   user arrives at t1
            #   sample 2 finishes at t1 + 4.0 (elapsed=4.0), emits `date -u +%Y-%m-%dT%H:%M:%SZ`
            #     wall=0.2 -> date prints t1 + 4, finishes at t1 + 4.2
            #   sample 3 finishes at t1 + 6.2 (elapsed=2.0) -> turn_summary (elapsed=6.2)
            date_str = format_epoch_utc(int(t1 + 4)).replace(".000000Z", "Z")

            # Turn 2 (after 120s user idle pause -> starts at t2 = t1 + 126.2):
            t2 = t1 + 126.2
            #   user arrives at t2
            #   sample 4 finishes at t2 + 6.0 (elapsed=6.0), emits `cat notes.txt` with a stale 2020 date
            #     wall=0.1 -> finishes at t2 + 6.1
            #   sample 5 finishes at t2 + 8.1 (elapsed=2.0) -> turn_summary (elapsed=8.1)

            items = [
                {"type": "init", "prefix_id": "ctx_1", "timestamp": format_epoch_utc(t0)},
                # --- Turn 0 ---
                {"type": "message", "role": "user", "content": "commit a.py", "timestamp": format_epoch_utc(t0)},
                {"type": "user_interaction_boundary", "timestamp": format_epoch_utc(t0)},
                {"type": "nil"},
                {
                    "type": "tool_call",
                    "name": "exec_command",
                    "call_id": "c1",
                    "arguments_json": json.dumps({"cmd": "echo hi"}),
                    "timestamp": format_epoch_utc(t0 + 5.0),
                },
                {
                    "type": "tool_call",
                    "name": "exec_command",
                    "call_id": "c2",
                    "arguments_json": json.dumps({"cmd": "git -C app commit -m 'first commit'"}),
                    "timestamp": format_epoch_utc(t0 + 5.0),
                },
                {"type": "sample_metadata", "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cached_input_tokens": 0}, "elapsed_seconds": 5.0, "timestamp": format_epoch_utc(t0 + 5.0)},
                {"type": "model_sample_boundary", "timestamp": format_epoch_utc(t0 + 5.0)},
                {"type": "tool_result", "call_id": "c1", "output": format_exec_envelope("hi\n", exit_code=0, wall_sec=1.2), "success": True, "timestamp": format_epoch_utc(t0 + 6.2)},
                {"type": "tool_result", "call_id": "c2", "output": format_exec_envelope(c_out, exit_code=0, wall_sec=0.8), "success": True, "timestamp": format_epoch_utc(t0 + 7.0)},
                {"type": "message", "role": "assistant", "content": "Committed.", "timestamp": format_epoch_utc(t0 + 10.0)},
                {"type": "sample_metadata", "usage": {"input_tokens": 15, "output_tokens": 3, "total_tokens": 18, "cached_input_tokens": 10}, "elapsed_seconds": 3.0, "timestamp": format_epoch_utc(t0 + 10.0)},
                {"type": "model_sample_boundary", "timestamp": format_epoch_utc(t0 + 10.0)},
                {"type": "turn_summary", "input_tokens_sum": 25, "output_tokens_sum": 8, "cached_input_tokens_sum": 10, "cached_input_tokens_max": 10, "non_cached_input_tokens_sum": 15, "context_tokens": 18, "sample_count": 2, "compaction_count": 0, "elapsed_seconds": 10.0, "timestamp": format_epoch_utc(t0 + 10.0)},
                # --- Turn 1 (+600s user pause) ---
                {"type": "message", "role": "user", "content": "check date", "timestamp": format_epoch_utc(t1)},
                {"type": "user_interaction_boundary", "timestamp": format_epoch_utc(t1)},
                {
                    "type": "tool_call",
                    "name": "exec_command",
                    "call_id": "c3",
                    "arguments_json": json.dumps({"cmd": "date -u +%Y-%m-%dT%H:%M:%SZ"}),
                    "timestamp": format_epoch_utc(t1 + 4.0),
                },
                {"type": "sample_metadata", "usage": {"input_tokens": 20, "output_tokens": 4, "total_tokens": 24, "cached_input_tokens": 15}, "elapsed_seconds": 4.0, "timestamp": format_epoch_utc(t1 + 4.0)},
                {"type": "model_sample_boundary", "timestamp": format_epoch_utc(t1 + 4.0)},
                {"type": "tool_result", "call_id": "c3", "output": format_exec_envelope(date_str + "\n", exit_code=0, wall_sec=0.2), "success": True, "timestamp": format_epoch_utc(t1 + 4.2)},
                {"type": "message", "role": "assistant", "content": "Checked.", "timestamp": format_epoch_utc(t1 + 6.2)},
                {"type": "sample_metadata", "usage": {"input_tokens": 24, "output_tokens": 2, "total_tokens": 26, "cached_input_tokens": 20}, "elapsed_seconds": 2.0, "timestamp": format_epoch_utc(t1 + 6.2)},
                {"type": "model_sample_boundary", "timestamp": format_epoch_utc(t1 + 6.2)},
                {"type": "turn_summary", "input_tokens_sum": 44, "output_tokens_sum": 6, "cached_input_tokens_sum": 35, "cached_input_tokens_max": 20, "non_cached_input_tokens_sum": 9, "context_tokens": 26, "sample_count": 2, "compaction_count": 0, "elapsed_seconds": 6.2, "timestamp": format_epoch_utc(t1 + 6.2)},
                # --- Turn 2 (+120s user pause; cat prints stale 2020 date which MUST be ignored) ---
                {"type": "message", "role": "user", "content": "read notes", "timestamp": format_epoch_utc(t2)},
                {"type": "user_interaction_boundary", "timestamp": format_epoch_utc(t2)},
                {
                    "type": "tool_call",
                    "name": "exec_command",
                    "call_id": "c4",
                    "arguments_json": json.dumps({"cmd": "cat notes.txt"}),
                    "timestamp": format_epoch_utc(t2 + 6.0),
                },
                {"type": "sample_metadata", "usage": {"input_tokens": 30, "output_tokens": 4, "total_tokens": 34, "cached_input_tokens": 24}, "elapsed_seconds": 6.0, "timestamp": format_epoch_utc(t2 + 6.0)},
                {"type": "model_sample_boundary", "timestamp": format_epoch_utc(t2 + 6.0)},
                {"type": "tool_result", "call_id": "c4", "output": format_exec_envelope("archived: 2020-01-01T00:00:00Z\n", exit_code=0, wall_sec=0.1), "success": True, "timestamp": format_epoch_utc(t2 + 6.1)},
                {"type": "message", "role": "assistant", "content": "Read.", "timestamp": format_epoch_utc(t2 + 8.1)},
                {"type": "sample_metadata", "usage": {"input_tokens": 34, "output_tokens": 2, "total_tokens": 36, "cached_input_tokens": 30}, "elapsed_seconds": 2.0, "timestamp": format_epoch_utc(t2 + 8.1)},
                {"type": "model_sample_boundary", "timestamp": format_epoch_utc(t2 + 8.1)},
                {"type": "turn_summary", "input_tokens_sum": 64, "output_tokens_sum": 6, "cached_input_tokens_sum": 54, "cached_input_tokens_max": 30, "non_cached_input_tokens_sum": 10, "context_tokens": 36, "sample_count": 2, "compaction_count": 0, "elapsed_seconds": 8.1, "timestamp": format_epoch_utc(t2 + 8.1)},
            ]
            tp = ws / "timed.jsonl"
            _write_trace(tp, items)
            trace = parse_interaction_trace(tp, default_cwd=str(ws))
            # Verify trace.py captures both call timestamp and result_timestamp.
            self.assertEqual(trace.tool_turns[0].timestamp, format_epoch_utc(t0 + 5.0))
            self.assertEqual(trace.tool_turns[0].result_timestamp, format_epoch_utc(t0 + 6.2))

            # 1. Retrospective inference with recorded timestamps masked:
            #    only git_commit (Turn 0) and date_cmd (Turn 1) anchors; 2020 cat output ignored!
            tl_ret = infer_trace_timestamps(trace, mode="retrospective", git_repo_roots=[repo], use_recorded=False, use_file_mtime=False)
            self.assertEqual([a.source for a in tl_ret.anchors], ["git_commit", "date_cmd"])
            # Turn 0 user message (line 2) inferred accurately backward across sample 0 + tool 1 + tool 2!
            u0 = tl_ret.at_line(2)
            self.assertIsNotNone(u0)
            self.assertEqual(u0.provenance, "within_turn_propagated")
            self.assertLess(abs(u0.t_est - t0), 1.0)
            # Turn 1 user message (line 15) inferred accurately backward from `date` anchor!
            u1 = tl_ret.at_line(15)
            self.assertIsNotNone(u1)
            self.assertEqual(u1.provenance, "within_turn_propagated")
            self.assertLess(abs(u1.t_est - t1), 1.0)

            # 2. Causal-bias evaluation (masking recorded timestamps):
            ev_causal = evaluate_timestamp_inference(trace, mode="causal", git_repo_roots=[repo], use_file_mtime=False)
            # Same-turn propagated items (after git_commit in Turn 0 & after date in Turn 1): near-zero bias!
            self.assertIn("within_turn_propagated", ev_causal.by_provenance)
            self.assertLess(ev_causal.by_provenance["within_turn_propagated"].mae, 1.0)
            # Cross-turn forward_causal items (Turn 1 pre-anchor & Turn 2 after +120s pause):
            # negative (early) causal bias explicitly identified, and 100% non-overshoot (anti-leakage)!
            fc = ev_causal.by_provenance["forward_causal"]
            self.assertLess(fc.signed_bias_mean, -100.0)
            self.assertEqual(fc.non_overshoot_rate, 1.0)
            self.assertEqual(ev_causal.overall.interval_coverage, 1.0)

            ev_ret = evaluate_timestamp_inference(trace, mode="retrospective", git_repo_roots=[repo], use_file_mtime=False)
            self.assertLess(ev_ret.by_provenance["within_turn_propagated"].mae, 1.0)
            self.assertEqual(ev_ret.overall.interval_coverage, 1.0)

            # 3. Replay `deterministic_env` integrates inferred git_commit clock even on an untimed copy!
            untimed_items = [{k: v for k, v in it.items() if k != "timestamp"} for it in items[:14]]
            tp_u = ws / "untimed.jsonl"
            _write_trace(tp_u, untimed_items)
            trace_u = parse_interaction_trace(tp_u, default_cwd=str(ws))
            rep = PartialObservationReplay(trace_u, 2, workspace_root=ws, repro="deterministic_env")
            self.assertLess(abs(rep.repro.clock_start_epoch - int(t0 + 7)), 3)

            # 4. CLI `timestamps` subcommand (inference + --eval JSON report)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(replay_cli_main(["timestamps", str(tp), "--workspace", str(ws), "--eval", "--mode", "causal"]), 0)
            parsed_report = json.loads(buf.getvalue())
            self.assertEqual(parsed_report["mode"], "causal")
            self.assertEqual(parsed_report["overall"]["interval_coverage"], 1.0)

    def test_resumed_turn_anomaly_and_outlier_anchor_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="por_ts_anom_") as td:
            ws = Path(td)
            t0 = 1765800000.0
            items = [
                {"type": "message", "role": "user", "content": "start"},
                {"type": "sample_metadata", "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "cached_input_tokens": 0}, "elapsed_seconds": 100.0},
                {"type": "error"},
                {"type": "sample_metadata", "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "cached_input_tokens": 0}, "elapsed_seconds": 50.0},
                {"type": "turn_summary", "input_tokens_sum": 2, "output_tokens_sum": 2, "cached_input_tokens_sum": 0, "cached_input_tokens_max": 0, "non_cached_input_tokens_sum": 2, "context_tokens": 2, "sample_count": 2, "compaction_count": 0, "elapsed_seconds": 50.0},
            ]
            tp = ws / "anom.jsonl"
            _write_trace(tp, items)
            trace = parse_interaction_trace(tp, default_cwd=str(ws))
            # Inject a valid anchor at line 2 and an impossible backwards outlier anchor at line 4!
            tl = infer_trace_timestamps(
                trace,
                mode="retrospective",
                use_file_mtime=False,
                extra_anchors=[
                    TimeAnchor(line_no=2, epoch=t0 + 100.0, source="recorded"),
                    TimeAnchor(line_no=4, epoch=t0 + 10.0, source="date_cmd"),
                ],
            )
            self.assertEqual(len(tl.anomalies), 1)
            self.assertIn("interrupted/resumed", tl.anomalies[0])
            self.assertEqual(len(tl.rejected_anchors), 1)
            self.assertEqual(tl.rejected_anchors[0][0].source, "date_cmd")


if __name__ == "__main__":
    unittest.main()
