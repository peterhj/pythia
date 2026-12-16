"""Unit tests for `pythia.interaction.replay` interceptor, ReproConfig/bwrap, errata, and ReplayEnvironment."""
from __future__ import annotations

import json
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest

from pythia.interaction.items import ToolCall
from pythia.interaction.replay import (
    ExecutionStatus,
    PartialObservationReplay,
    ReplayEnvironment,
    ReproConfig,
    format_exec_envelope,
    parse_interaction_trace,
    probe_bwrap_capabilities,
)
from pythia.interaction.replay._shell import has_unsafe_host_mutation


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    ).stdout


def _write_trace(path: Path, items: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def _tc_pair(cid: str, name: str, args: dict, output: str, *, success: bool = True, ts: str = "") -> list:
    out = format_exec_envelope(output, exit_code=(0 if success else 1)) if name == "exec_command" else output
    tc = {"type": "tool_call", "name": name, "call_id": cid, "arguments_json": json.dumps(args)}
    if ts:
        tc["timestamp"] = ts
    return [tc, {"type": "tool_result", "call_id": cid, "output": out, "success": success}]


class ReplayInterceptorTests(unittest.TestCase):
    def test_host_mutation_parser_ignores_quotes_and_heredocs(self) -> None:
        self.assertFalse(has_unsafe_host_mutation("python3 -c 'import os; os.kill(1, 0)'"))
        self.assertFalse(has_unsafe_host_mutation("cat > .probe.py <<'PYEOF'\nimport os\nos.kill(999, 9)\nrm -rf /etc/passwd\nPYEOF\n"))
        self.assertFalse(has_unsafe_host_mutation("kill %1"))
        self.assertFalse(has_unsafe_host_mutation("echo hi > /tmp/ok.txt 2> /dev/stderr"))
        self.assertTrue(has_unsafe_host_mutation("sudo rm -rf /tmp/x"))
        self.assertTrue(has_unsafe_host_mutation("rm -rf /etc/hosts"))
        self.assertTrue(has_unsafe_host_mutation("echo x > /etc/evil"))
        self.assertTrue(has_unsafe_host_mutation("kill -9 12345"))

    def test_optimistic_vs_pessimistic_partial_completion_and_fuzzy_cache(self) -> None:
        with tempfile.TemporaryDirectory(prefix="por_opt_") as td:
            ws = Path(td)
            (ws / "untracked.py").write_text("VAL = 7\n", encoding="utf-8")
            (ws / "partial_ok.py").write_text("line1\nobs2 = 2\nobs3 = 3\nline4\n", encoding="utf-8")
            (ws / "partial_drifted.py").write_text("completely\ndifferent\ncontent\nhere\n", encoding="utf-8")
            repo = ws / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "test")
            _git(repo, "config", "user.email", "test@local")
            (repo / "base.py").write_text("BASE = 1\n", encoding="utf-8")
            _git(repo, "add", "base.py")
            c1_out = _git(repo, "commit", "-m", "c1")
            (repo / "later.py").write_text("LATER = 2\n", encoding="utf-8")
            _git(repo, "add", "later.py")
            c2_out = _git(repo, "commit", "-m", "c2")

            items = [
                {"type": "init", "cwd": str(ws)},
                *_tc_pair("t0", "exec_command", {"cmd": "git -C repo commit -m 'c1'"}, c1_out),
                *_tc_pair("t1", "exec_command", {"cmd": "nl -ba partial_ok.py | sed -n '2,3p'"}, "     2\tobs2 = 2\n     3\tobs3 = 3\n"),
                *_tc_pair("t2", "exec_command", {"cmd": "nl -ba partial_drifted.py | sed -n '2,3p'"}, "     2\torig_a = 1\n     3\torig_b = 2\n"),
                *_tc_pair("t3", "exec_command", {"cmd": "ssh remote 'uname -a'"}, "Linux remote 6.8.0\n"),
                *_tc_pair("t4", "exec_command", {"cmd": "git -C repo commit -m 'c2'"}, c2_out),
            ]
            tp = ws / "t.jsonl"
            _write_trace(tp, items)
            trace = parse_interaction_trace(tp, default_cwd=str(ws))

            r_opt = PartialObservationReplay(trace, 4, workspace_root=ws)
            r_pes = PartialObservationReplay(trace, 4, workspace_root=ws, exec_policy="pessimistic")
            self.assertEqual(r_opt.exec_policy, "optimistic")
            b_opt, b_pes = r_opt.fork_branch("opt"), r_pes.fork_branch("pes")

            # Untracked host file read-only fallback
            res_u = b_opt.step("exec_command", {"cmd": "cat untracked.py"})
            self.assertEqual(res_u.status, ExecutionStatus.OK)
            self.assertIn("host_disk_ro", res_u.optimistic_sources)
            self.assertEqual(b_pes.step("exec_command", {"cmd": "cat untracked.py"}).status, ExecutionStatus.MISSING_FILE_FAULT)

            # Future git commit file blocked even in optimistic mode, with POSIX stderr (no harness jargon)
            res_fut = b_opt.step("exec_command", {"cmd": "cat repo/later.py"})
            self.assertEqual(res_fut.status, ExecutionStatus.MISSING_FILE_FAULT)
            self.assertNotIn("PartialObservationFault", res_fut.output)
            self.assertIn("No such file or directory", res_fut.output)

            # Constraint-preserving partial completion
            res_pok = b_opt.step("exec_command", {"cmd": "cat partial_ok.py"})
            self.assertEqual(res_pok.status, ExecutionStatus.OK)
            self.assertIn("partial_completed_host", res_pok.optimistic_sources)
            self.assertEqual(b_pes.step("exec_command", {"cmd": "cat partial_ok.py"}).status, ExecutionStatus.MISSING_FILE_FAULT)
            self.assertEqual(b_opt.step("exec_command", {"cmd": "cat partial_drifted.py"}).status, ExecutionStatus.MISSING_FILE_FAULT)

            # Fuzzy read-only remote cache hit
            fuzzy = "set -euo pipefail\ntimeout 30 ssh remote   'uname -a'"
            res_f = b_opt.step("exec_command", {"cmd": fuzzy})
            self.assertEqual(res_f.status, ExecutionStatus.CACHED_HIT)
            self.assertIn("fuzzy_cache", res_f.optimistic_sources)
            self.assertEqual(b_pes.step("exec_command", {"cmd": fuzzy}).status, ExecutionStatus.UNVERIFIABLE_EXTERNAL)

    def test_dotfiles_modes_pinsafe_git_tmp_scrubbing_and_sigint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="por_errata_") as td:
            ws = Path(td)
            _git(ws, "init", "-b", "main")
            _git(ws, "config", "user.name", "test")
            _git(ws, "config", "user.email", "test@local")
            (ws / "a.py").write_text("A = 1\n", encoding="utf-8")
            _git(ws, "add", "a.py")
            c1_out = _git(ws, "commit", "-m", "commit_one")
            (ws / "b_future.py").write_text("B = 2\n", encoding="utf-8")
            _git(ws, "add", "b_future.py")
            c2_out = _git(ws, "commit", "-m", "commit_two_future")

            items = [
                {"type": "init", "cwd": str(ws)},
                *_tc_pair("t0", "exec_command", {"cmd": "git commit -m 'commit_one'"}, c1_out),
                *_tc_pair("t1", "exec_command", {"cmd": "git commit -m 'commit_two_future'"}, c2_out),
            ]
            tp = ws / "t.jsonl"
            _write_trace(tp, items)
            trace = parse_interaction_trace(tp, default_cwd=str(ws))
            replay = PartialObservationReplay(trace, 1, workspace_root=ws)
            b = replay.fork_branch("errata")

            # 1. Dotfile + executable bit persistence across sandbox_exec calls
            r1 = b.step(
                "exec_command",
                {"cmd": "python3 -c 'import pathlib, os; p=pathlib.Path(\".tool.sh\"); p.write_text(\"#!/bin/sh\\necho EXEC_OK\\n\"); os.chmod(p, 0o755)'"},
            )
            self.assertEqual(r1.status, ExecutionStatus.OK)
            self.assertIn(".tool.sh", b.branch.overlay)
            r2 = b.step("exec_command", {"cmd": "./.tool.sh"})
            self.assertEqual(r2.status, ExecutionStatus.OK)
            self.assertIn("EXEC_OK", r2.output)

            # 2. Persistent cross-turn /tmp overlay + temp path scrubbing
            r_t1 = b.step("exec_command", {"cmd": "python3 -c 'open(\"/tmp/cross_turn.txt\", \"w\").write(\"PERSISTED\\n\")'"})
            self.assertEqual(r_t1.status, ExecutionStatus.OK)
            r_t2 = b.step("exec_command", {"cmd": "python3 -c 'import os; print(os.getcwd(), open(\"/tmp/cross_turn.txt\").read().strip())'"})
            self.assertEqual(r_t2.status, ExecutionStatus.OK)
            self.assertIn("PERSISTED", r_t2.output)
            self.assertNotIn("por_sandbox_", r_t2.output)
            self.assertNotIn("por_aux_", r_t2.output)
            self.assertFalse(Path("/tmp/cross_turn.txt").exists())

            # 3. Pin-safe .git inside sandbox_exec (supports git log/show strictly <= commit_one; hides future commit!)
            r_git = b.step("exec_command", {"cmd": "python3 -c 'import subprocess; print(subprocess.check_output([\"git\", \"log\", \"--oneline\"], text=True))'"})
            self.assertEqual(r_git.status, ExecutionStatus.OK)
            self.assertIn("commit_one", r_git.output)
            self.assertNotIn("commit_two_future", r_git.output)

            # 4. SIGINT restored to SIG_DFL even if parent sets SIG_IGN
            # (Python maps inherited SIG_DFL -> default_int_handler, whereas inherited SIG_IGN stays SIG_IGN!)
            prev_sig = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                r_sig = b.step(
                    "exec_command",
                    {"cmd": "python3 -c 'import signal; print(\"SIGINT_OK:\", signal.getsignal(signal.SIGINT) == signal.default_int_handler)'"},
                )
                self.assertEqual(r_sig.status, ExecutionStatus.OK)
                self.assertIn("SIGINT_OK: True", r_sig.output)
            finally:
                signal.signal(signal.SIGINT, prev_sig)

            # 5. Glob grep fallback & POSIX multi-target ls & read-only icron
            r_glob = b.step("exec_command", {"cmd": "grep -rn 'A = 1' *.py"})
            self.assertEqual(r_glob.status, ExecutionStatus.OK)
            self.assertIn("1:A = 1", r_glob.output)
            r_ls = b.step("exec_command", {"cmd": "ls -d a.py missing_xyz"})
            self.assertIn("a.py", r_ls.output)
            self.assertEqual(b.step("icron", {"call": "jobs()"}).status, ExecutionStatus.OK)

    def test_repro_presets_and_replay_environment(self) -> None:
        with tempfile.TemporaryDirectory(prefix="por_repro_") as td:
            ws = Path(td)
            (ws / "hello.py").write_text("MSG = 'hi'\n", encoding="utf-8")
            items = [
                {"type": "init", "cwd": str(ws)},
                *_tc_pair("c0", "exec_command", {"cmd": "cat hello.py"}, "MSG = 'hi'\n", ts="2026-12-09T18:00:00Z"),
            ]
            tp = ws / "t.jsonl"
            _write_trace(tp, items)
            trace = parse_interaction_trace(tp, default_cwd=str(ws))

            # Default repro is ambient
            r_amb = PartialObservationReplay(trace, 1, workspace_root=ws)
            self.assertEqual(r_amb.repro.requested_level, "ambient")
            self.assertFalse(r_amb.repro.use_bwrap)

            # deterministic_env: monotonic virtual date + shim + PYTHONHASHSEED + pinned mtimes
            r_det = PartialObservationReplay(trace, 1, workspace_root=ws, repro="deterministic_env")
            b_det = r_det.fork_branch("det")
            self.assertIn("2026-12-09T18:00:00Z", b_det.step("exec_command", {"cmd": "date -u +%Y-%m-%dT%H:%M:%SZ"}).output)
            self.assertIn("2026-12-09T18:00:01Z", b_det.step("exec_command", {"cmd": "date -u +%Y-%m-%dT%H:%M:%SZ"}).output)
            py_det = b_det.step(
                "exec_command",
                {
                    "cmd": (
                        "python3 -c 'import os, subprocess; "
                        "assert os.environ[\"PYTHONHASHSEED\"] == \"0\"; "
                        "assert int(os.stat(\"hello.py\").st_mtime) == int(os.environ[\"SOURCE_DATE_EPOCH\"]); "
                        "print(subprocess.check_output([\"date\", \"-u\", \"+%Y-%m-%dT%H:%M:%SZ\"], text=True).strip())'"
                    )
                },
            )
            self.assertEqual(py_det.status, ExecutionStatus.OK)
            self.assertIn("2026-12-09T18:00:02Z", py_det.output)

            # ambient_sandbox & isolated_ns via live bwrap when available
            has_bwrap, has_full = probe_bwrap_capabilities()
            r_asb = PartialObservationReplay(trace, 1, workspace_root=ws, repro="ambient_sandbox")
            self.assertEqual(r_asb.repro.use_bwrap, has_bwrap)
            if has_bwrap:
                b_asb = r_asb.fork_branch("asb")
                res_w = b_asb.step(
                    "exec_command",
                    {"cmd": "python3 -c 'import pathlib; pathlib.Path(\"created_bwrap.txt\").write_text(\"x\\n\"); print(\"BWRAP_OK\")'"},
                )
                self.assertEqual(res_w.status, ExecutionStatus.OK)
                self.assertEqual(res_w.provenance, "sandbox_bwrap")
                self.assertFalse((ws / "created_bwrap.txt").exists())
                self.assertIn("created_bwrap.txt", b_asb.branch.overlay)
            if has_full:
                r_iso = PartialObservationReplay(
                    trace, 1, workspace_root=ws, exec_policy="pessimistic",
                    repro=ReproConfig(level="isolated_ns", pin_hostname="pythia-replay"),
                )
                res_iso = r_iso.fork_branch("iso").step(
                    "exec_command",
                    {"cmd": "python3 -c 'import socket; print(socket.gethostname())'"},
                )
                self.assertIn("pythia-replay", res_iso.output)

            # First-class ReplayEnvironment(Environment) with PlanStore, redaction, and canonical ToolSpecs
            with ReplayEnvironment(
                r_amb.fork_branch("env_test"),
                redact_output=lambda s: s.replace("hi", "[REDACTED]"),
            ) as env:
                spec_names = {s.name for s in env.tool_specs}
                self.assertEqual(spec_names, {"exec_command", "write_stdin", "apply_patch", "update_plan", "icron"})
                res = env.execute_tool_calls(
                    [
                        ToolCall(name="exec_command", call_id="e1", arguments_json=json.dumps({"cmd": "cat hello.py"})),
                        ToolCall(
                            name="update_plan",
                            call_id="e2",
                            arguments_json=json.dumps({"plan": [{"step": "Check hello", "status": "completed"}]}),
                        ),
                    ]
                )
                self.assertEqual(len(res.items), 2)
                self.assertTrue(all(it.success for it in res.items))
                self.assertIn("[REDACTED]", res.items[0].output)
                self.assertIsNotNone(env.latest_plan)
                self.assertEqual(env.latest_plan.plan[0].step, "Check hello")

    def test_icron_exec_in_sandbox_and_toolset_selection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "hello.py").write_text("VALUE = 7\n", encoding="utf-8")
            tp = ws / "trace.jsonl"
            _write_trace(
                tp,
                [
                    {"type": "init", "prefix_id": "ctx_icron_sb", "model": "test"},
                    {"type": "message", "role": "user", "content": "Inspect hello.py"},
                    {"type": "tool_call", "name": "exec_command", "call_id": "c1", "arguments_json": json.dumps({"cmd": "cat hello.py"})},
                    {"type": "tool_result", "call_id": "c1", "output": format_exec_envelope("VALUE = 7\n"), "success": True},
                ],
            )
            trace = parse_interaction_trace(tp, default_cwd=str(ws))
            repro_level = "ambient_sandbox" if probe_bwrap_capabilities()[0] else "ambient"
            rep = PartialObservationReplay(
                trace, 1, workspace_root=ws, exec_policy="optimistic", repro=repro_level, enable_git_backing=False,
            )
            with ReplayEnvironment(rep.fork_branch("icron_only"), toolset="icron") as env:
                self.assertEqual([s.name for s in env.tool_specs], ["icron"])
                # Execute Python with file I/O, os.system, top-level await, and text write.
                res = env.execute_tool_calls(
                    [
                        ToolCall(
                            name="icron",
                            call_id="i1",
                            arguments_json=json.dumps({
                                "code": (
                                    "import asyncio, os, pathlib\n"
                                    "txt = pathlib.Path('hello.py').read_text().strip()\n"
                                    "os.system('echo SHELL_FROM_ICRON')\n"
                                    "val = await asyncio.to_thread(lambda: txt + ':ok')\n"
                                    "pathlib.Path('written_by_icron.txt').write_text(text)\n"
                                    "val\n"
                                ),
                                "text": "SAVED_BY_ICRON\n",
                            }),
                        ),
                    ]
                )
                self.assertTrue(res.items[0].success, res.items[0].output)
                self.assertIn("SHELL_FROM_ICRON", res.items[0].output)
                self.assertIn("VALUE = 7:ok", res.items[0].output)
                self.assertFalse((ws / "written_by_icron.txt").exists())
                self.assertIn("written_by_icron.txt", env.handle.branch.overlay)
                self.assertEqual(env.handle.branch.overlay["written_by_icron.txt"].to_text(), "SAVED_BY_ICRON\n")
                # Variables and imports persist across icron calls (matching live Icron).
                res2 = env.execute_tool_calls(
                    [
                        ToolCall(
                            name="icron",
                            call_id="i2",
                            arguments_json=json.dumps({"code": "f'{txt}:{pathlib.Path(\"written_by_icron.txt\").read_text().strip()}'"}),
                        ),
                    ]
                )
                self.assertTrue(res2.items[0].success, res2.items[0].output)
                self.assertIn("VALUE = 7:SAVED_BY_ICRON", res2.items[0].output)


if __name__ == "__main__":
    unittest.main()
