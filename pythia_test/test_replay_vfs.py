"""Unit tests for `pythia.interaction.replay` trace parsing, `_patch`, `git_backing`, and `vfs`."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from pythia.interaction.replay import (
    ExecutionStatus,
    PartialObservationReplay,
    format_exec_envelope,
    parse_interaction_trace,
)
from pythia.interaction.replay._patch import apply_hunks_to_lines, invert_hunk, parse_patch


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    ).stdout


def _write_trace(path: Path, items: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def _tc_pair(cid: str, name: str, args: dict, output: str, *, success: bool = True, ts: str = "") -> list:
    out = format_exec_envelope(output, exit_code=(0 if success else 1)) if name == "exec_command" else output
    tc = {"type": "tool_call", "name": name, "call_id": cid, "arguments_json": json.dumps(args)}
    if ts:
        tc["timestamp"] = ts
    return [tc, {"type": "tool_result", "call_id": cid, "output": out, "success": success}]


class ReplayPatchAndVFSTests(unittest.TestCase):
    def test_v4a_and_unified_roundtrip_inversion(self) -> None:
        orig = ["def add(a, b):", "    return a - b", "", "def mul(a, b):", "    return a * b"]
        v4a = (
            "*** Begin Patch\n"
            "*** Update File: math_lib.py\n"
            "@@ def add(a, b):\n"
            " def add(a, b):\n"
            "-    return a - b\n"
            "+    return a + b\n"
            "*** End Patch\n"
        )
        ops = parse_patch(v4a)
        self.assertEqual(len(ops), 1)
        updated = apply_hunks_to_lines(orig, ops[0].hunks, path="math_lib.py")
        self.assertEqual(updated[1], "    return a + b")
        inv_hunks = tuple(invert_hunk(h) for h in reversed(ops[0].hunks))
        recovered = apply_hunks_to_lines(updated, inv_hunks, path="math_lib.py")
        self.assertEqual(recovered, orig)

        # Also verify unified diff via Pythia's canonical parser
        udiff = (
            "--- a/math_lib.py\n"
            "+++ b/math_lib.py\n"
            "@@ -1,3 +1,3 @@\n"
            " def add(a, b):\n"
            "-    return a + b\n"
            "+    return a + b + 0\n"
            " \n"
        )
        uops = parse_patch(udiff)
        self.assertEqual(len(uops), 1)
        updated2 = apply_hunks_to_lines(updated, uops[0].hunks, path="math_lib.py")
        self.assertEqual(updated2[1], "    return a + b + 0")

    def test_git_anti_leakage_commit_alignment_and_time_travel(self) -> None:
        with tempfile.TemporaryDirectory(prefix="por_vfs_") as td:
            ws = Path(td)
            repo = ws / "proj"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "test")
            _git(repo, "config", "user.email", "test@local")
            (repo / "calc.py").write_text("def compute(x):\n    return x + 1\n", encoding="utf-8")
            _git(repo, "add", "calc.py")
            c1_out = _git(repo, "commit", "-m", "initial commit")
            c1_sha = _git(repo, "rev-parse", "HEAD").strip()

            (repo / "calc.py").write_text("def compute(x):\n    return x * 2\n", encoding="utf-8")
            (repo / "future_only.py").write_text("FUTURE = True\n", encoding="utf-8")
            _git(repo, "add", "calc.py", "future_only.py")
            c2_out = _git(repo, "commit", "-m", "second commit")
            c2_sha = _git(repo, "rev-parse", "HEAD").strip()

            items = [
                {"type": "init", "cwd": str(ws)},
                {"type": "message", "role": "user", "content": "Fix calc.py"},
                *_tc_pair("c0", "exec_command", {"cmd": "cd proj && git init -b main"}, "Initialized empty Git repo\n"),
                *_tc_pair("c1", "exec_command", {"cmd": "git -C proj commit -m 'initial commit'"}, c1_out),
                *_tc_pair(
                    "c2",
                    "apply_patch",
                    {
                        "patch": (
                            "*** Begin Patch\n"
                            "*** Update File: proj/calc.py\n"
                            "@@\n"
                            " def compute(x):\n"
                            "-    return x + 1\n"
                            "+    return x + 10\n"
                            "*** End Patch\n"
                        )
                    },
                    "M proj/calc.py",
                ),
                *_tc_pair(
                    "c3",
                    "exec_command",
                    {"cmd": "nl -ba notes.txt | sed -n '10,12p'"},
                    "    10\tline ten\n    11\tline eleven\n    12\tline twelve\n",
                ),
                *_tc_pair("c4", "exec_command", {"cmd": "git -C proj commit -m 'second commit'"}, c2_out),
                *_tc_pair("c5", "exec_command", {"cmd": "cat untracked_late.txt"}, "hello from future read\n"),
                *_tc_pair(
                    "c6",
                    "apply_patch",
                    {
                        "patch": (
                            "*** Begin Patch\n"
                            "*** Update File: tt_patched.txt\n"
                            "@@\n"
                            " header\n"
                            "-old_val = 1\n"
                            "+new_val = 2\n"
                            "*** End Patch\n"
                        )
                    },
                    "M tt_patched.txt",
                ),
                *_tc_pair("c7", "exec_command", {"cmd": "cat tt_patched.txt"}, "header\nnew_val = 2\n"),
                *_tc_pair("c8", "exec_command", {"cmd": "echo dirty > opaque.txt"}, ""),
                *_tc_pair("c9", "exec_command", {"cmd": "cat opaque.txt"}, "dirty\n"),
            ]
            tp = ws / "trace.jsonl"
            _write_trace(tp, items)
            trace = parse_interaction_trace(tp, default_cwd=str(ws))

            # Turn 0: pre_init anti-leakage
            r0 = PartialObservationReplay(trace, 0, workspace_root=ws)
            self.assertEqual(r0.git_pins["proj"].provenance, "pre_init")
            self.assertIsNone(r0.git_pins["proj"].commit_sha)
            self.assertEqual(r0.fork_branch().step("exec_command", {"cmd": "cat proj/calc.py"}).status, ExecutionStatus.MISSING_FILE_FAULT)

            # Turn 4: after c1 + dirty patch, strictly BEFORE c2
            r4 = PartialObservationReplay(trace, 4, workspace_root=ws, exec_policy="pessimistic")
            self.assertEqual(r4.git_pins["proj"].commit_sha, c1_sha)
            self.assertNotEqual(r4.git_pins["proj"].commit_sha, c2_sha)
            b = r4.fork_branch("main")
            self.assertIn("return x + 10", b.step("exec_command", {"cmd": "cat proj/calc.py"}).output)
            self.assertEqual(b.step("exec_command", {"cmd": "cat proj/future_only.py"}).status, ExecutionStatus.MISSING_FILE_FAULT)
            # Backward time-travel + patch inversion + opaque write blocking
            self.assertIn("hello from future read", b.step("exec_command", {"cmd": "cat untracked_late.txt"}).output)
            inv_out = b.step("exec_command", {"cmd": "cat tt_patched.txt"}).output
            self.assertIn("old_val = 1", inv_out)
            self.assertNotIn("new_val = 2", inv_out)
            self.assertEqual(b.step("exec_command", {"cmd": "cat opaque.txt"}).status, ExecutionStatus.MISSING_FILE_FAULT)
            # Partial interval read vs hole vs full read
            self.assertIn("line eleven", b.step("exec_command", {"cmd": "nl -ba notes.txt | sed -n '10,12p'"}).output)
            res_hole = b.step("exec_command", {"cmd": "nl -ba notes.txt | sed -n '10,15p'"})
            self.assertEqual(res_hole.status, ExecutionStatus.MISSING_FILE_FAULT)
            self.assertEqual(res_hole.fault.reason, "partial_hole")
            self.assertEqual(b.step("exec_command", {"cmd": "cat notes.txt"}).fault.reason, "partial_only")

    def test_parent_of_future_commit_anti_leakage(self) -> None:
        with tempfile.TemporaryDirectory(prefix="por_parent_") as td:
            ws = Path(td)
            repo = ws / "lib"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "test")
            _git(repo, "config", "user.email", "test@local")
            (repo / "v.py").write_text("VER = 1\n", encoding="utf-8")
            _git(repo, "add", "v.py")
            _git(repo, "commit", "-m", "v1")
            c1 = _git(repo, "rev-parse", "HEAD").strip()
            (repo / "v.py").write_text("VER = 2\n", encoding="utf-8")
            _git(repo, "add", "v.py")
            c2_out = _git(repo, "commit", "-m", "v2")

            items = [
                {"type": "init", "cwd": str(ws)},
                *_tc_pair("t0", "exec_command", {"cmd": "echo start"}, "start\n"),
                *_tc_pair("t1", "exec_command", {"cmd": "git -C lib commit -m 'v2'"}, c2_out),
            ]
            tp = ws / "t.jsonl"
            _write_trace(tp, items)
            trace = parse_interaction_trace(tp, default_cwd=str(ws))
            replay = PartialObservationReplay(trace, 1, workspace_root=ws)
            self.assertEqual(replay.git_pins["lib"].commit_sha, c1)
            self.assertEqual(replay.git_pins["lib"].provenance, "parent_of_future_commit")
            self.assertIn("VER = 1", replay.fork_branch().step("exec_command", {"cmd": "cat lib/v.py"}).output)

    def test_coldstart_log_private_context_and_summary_anti_leakage(self) -> None:
        with tempfile.TemporaryDirectory(prefix="por_cs_leak_") as td:
            ws = Path(td)
            inter = ws / ".interaction"
            inter.mkdir()
            pub = inter / "sess.jsonl"
            priv_dir = inter / "sess._private"
            priv_dir.mkdir()
            priv = priv_dir / "context.jsonl"
            summary = inter / "sess.summary.md"

            pub_items = [
                {"type": "init", "cwd": str(ws)},
                {"type": "message", "role": "user", "content": "start task"},
                {"type": "nil"},  # public placeholder for private reasoning
                *_tc_pair("c0", "exec_command", {"cmd": "echo before"}, "before\n"),
                *_tc_pair("c1", "exec_command", {"cmd": "echo FUTURE_SECRET_TURN"}, "FUTURE_SECRET_TURN\n"),
            ]
            priv_items = [
                {"type": "init", "cwd": str(ws)},
                {"type": "message", "role": "user", "content": "start task"},
                {"type": "reasoning", "text": "private pre-branch thought"},
                *_tc_pair("c0", "exec_command", {"cmd": "echo before"}, "before\n"),
                *_tc_pair("c1", "exec_command", {"cmd": "echo FUTURE_PRIVATE_TURN"}, "FUTURE_PRIVATE_TURN\n"),
            ]
            _write_trace(pub, pub_items)
            _write_trace(priv, priv_items)

            # Case A: summary covers future lines (1-99) -> MUST be blocked!
            summary.write_text("Covers lines 1–99 of sess.\nFuture summary leak.\n", encoding="utf-8")
            trace = parse_interaction_trace(pub, default_cwd=str(ws))
            # Branch right before turn 1 (c1 starts at line 6, so cutoff_line == 5)
            rep_future_sum = PartialObservationReplay(trace, 1, workspace_root=ws, enable_git_backing=False)
            b = rep_future_sum.fork_branch()
            pub_txt = b.step("exec_command", {"cmd": "cat .interaction/sess.jsonl"}).output
            self.assertIn("before", pub_txt)
            self.assertNotIn("FUTURE_SECRET_TURN", pub_txt)
            priv_txt = b.step("exec_command", {"cmd": "cat .interaction/sess._private/context.jsonl"}).output
            self.assertIn("private pre-branch thought", priv_txt)
            self.assertNotIn("FUTURE_PRIVATE_TURN", priv_txt)
            self.assertEqual(
                b.step("exec_command", {"cmd": "cat .interaction/sess.summary.md"}).status,
                ExecutionStatus.MISSING_FILE_FAULT,
            )

            # Case B: summary covers only lines 1-3 (<= cutoff_line=5) -> safe & readable!
            summary.write_text("Covers lines 1–3 of sess.\nSafe historical summary.\n", encoding="utf-8")
            rep_safe_sum = PartialObservationReplay(trace, 1, workspace_root=ws, enable_git_backing=False)
            sum_out = rep_safe_sum.fork_branch().step("exec_command", {"cmd": "cat .interaction/sess.summary.md"}).output
            self.assertIn("Safe historical summary.", sum_out)


if __name__ == "__main__":
    unittest.main()
