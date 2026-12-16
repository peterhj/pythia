"""Lightweight Tool Interceptor for Partial Observation Replay.

Intercepts Pythia agent tool calls (`exec_command`, `apply_patch`, `update_plan`, `write_stdin`,
`icron`) and executes them against a lazy Copy-on-Write branch (`CoWBranch`) layered over
`BaseVFS` + `GitBacking`, with zero host workspace mutation and two orthogonal axes:
- Axis 1 (`exec_policy`): `"optimistic"` *(default)* | `"pessimistic"`
- Axis 2 (`repro`): `"ambient"` *(default)* | `"ambient_sandbox"` | `"deterministic_env"` |
  `"isolated_ns"` | `ReproConfig(...)`
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import difflib
from enum import Enum
import fnmatch
import hashlib
import json
from pathlib import Path
import posixpath
import re
import secrets
import shlex
import time
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Set, Tuple, Union

from ..loop.icron import IcronError as _IcronError
from ..loop.icron import _read_call as _read_icron_call
from ._patch import apply_hunks_to_lines, parse_patch
from ._sandbox import run_sandbox_subprocess
from ._shell import (
    EXTERNAL_NET_RE,
    HEREDOC_CMD_RE_1,
    HEREDOC_CMD_RE_2,
    PIPE_FILTERS,
    SANDBOX_EXEC_BINS,
    VFS_BUILTINS,
    bre_to_python_regex,
    extract_stdout_redirect,
    has_unsafe_host_mutation,
    split_top_level_chains,
    split_top_level_pipes,
    strip_stderr_devnull,
)
from .git_backing import GitBacking, GitRepoPin, reverse_engineer_git_pins
from .repro import (
    ReproConfig,
    ReproLevel,
    ResolvedRepro,
    format_virtual_date,
    resolve_repro_config,
)
from .trace import ParsedTrace, format_exec_envelope
from .vfs import (
    BaseVFS,
    CoWBranch,
    FileState,
    MissingFileFault,
    build_base_vfs,
    canonicalize_cmd_for_cache,
    is_likely_mutating_remote,
    normalize_vfs_path,
)

ExecPolicy = Literal["optimistic", "pessimistic"]


class ExecutionStatus(str, Enum):
    OK = "ok"
    CACHED_HIT = "cached_hit"
    TOOL_ERROR = "tool_error"
    MISSING_FILE_FAULT = "missing_file_fault"
    UNVERIFIABLE_EXTERNAL = "unverifiable_external"
    UNSUPPORTED_COMMAND = "unsupported_command"


_ICRON_MAX_OUTPUT_CHARS = 16_000
_ICRON_SANDBOX_RUNNER = (
    "import ast, asyncio, base64, datetime, importlib, json, pickle, sys, traceback, types\n"
    "from types import SimpleNamespace\n"
    "payload = json.loads(sys.stdin.read())\n"
    "source = payload['code']\n"
    "given_text = payload.get('text')\n"
    "state_b64 = payload.get('state_b64') or ''\n"
    "sentinel = payload.get('sentinel') or ''\n"
    "class _ReplayIcron:\n"
    "    def __init__(self, txt):\n"
    "        self.current = SimpleNamespace(text=txt)\n"
    "    def jobs(self):\n"
    "        return ()\n"
    "    def now(self):\n"
    "        return datetime.datetime.now(datetime.timezone.utc).astimezone()\n"
    "_RESERVED = {'__builtins__', '__name__', '__pythia_icron_last__', '__pythia_defs__', 'icron', 'text'}\n"
    "ns = {\n"
    "    '__name__': '__main__',\n"
    "    'asyncio': asyncio,\n"
    "    'print': print,\n"
    "    'icron': _ReplayIcron(given_text),\n"
    "}\n"
    "_saved_defs = {}\n"
    "if state_b64:\n"
    "    try:\n"
    "        saved = pickle.loads(base64.b64decode(state_b64))\n"
    "        _saved_defs = dict(saved.pop('__pythia_defs__', {}))\n"
    "        for k, entry in saved.items():\n"
    "            kind = entry[0]\n"
    "            try:\n"
    "                if kind == 'module':\n"
    "                    ns[k] = importlib.import_module(entry[1])\n"
    "                elif kind == 'attr':\n"
    "                    obj = importlib.import_module(entry[1])\n"
    "                    for part in entry[2].split('.'):\n"
    "                        obj = getattr(obj, part)\n"
    "                    ns[k] = obj\n"
    "                elif kind == 'pickle':\n"
    "                    ns[k] = pickle.loads(entry[1])\n"
    "            except Exception:\n"
    "                pass\n"
    "        for _dname, _dsrc in _saved_defs.items():\n"
    "            try:\n"
    "                exec(compile(_dsrc, '<icron exec>', 'exec'), ns, ns)\n"
    "            except Exception:\n"
    "                pass\n"
    "    except Exception:\n"
    "        pass\n"
    "if given_text is not None:\n"
    "    ns['text'] = given_text\n"
    "exit_code = 0\n"
    "has_expr = False\n"
    "try:\n"
    "    tree = ast.parse(source, '<icron exec>', 'exec')\n"
    "    for _node in tree.body:\n"
    "        if isinstance(_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):\n"
    "            _seg = ast.get_source_segment(source, _node)\n"
    "            if _seg:\n"
    "                _saved_defs[_node.name] = _seg\n"
    "    has_expr = bool(tree.body) and isinstance(tree.body[-1], ast.Expr)\n"
    "    if has_expr:\n"
    "        tree.body[-1] = ast.Assign(\n"
    "            targets=[ast.Name(id='__pythia_icron_last__', ctx=ast.Store())],\n"
    "            value=tree.body[-1].value,\n"
    "        )\n"
    "        ast.fix_missing_locations(tree)\n"
    "    code_obj = compile(tree, '<icron exec>', 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)\n"
    "    res = eval(code_obj, ns, ns)\n"
    "    if asyncio.iscoroutine(res):\n"
    "        asyncio.run(res)\n"
    "except SystemExit as exc:\n"
    "    sys.stdout.flush()\n"
    "    sys.stderr.flush()\n"
    "    code = exc.code\n"
    "    if code not in (None, 0):\n"
    "        exit_code = code if isinstance(code, int) else 1\n"
    "except BaseException:\n"
    "    sys.stdout.flush()\n"
    "    traceback.print_exc()\n"
    "    exit_code = 1\n"
    "else:\n"
    "    if has_expr and '__pythia_icron_last__' in ns:\n"
    "        val = ns['__pythia_icron_last__']\n"
    "        if val is not None:\n"
    "            r = repr(val)\n"
    "            if len(r) > 2000:\n"
    "                r = r[:2000] + f'... [truncated {len(r) - 2000} chars]'\n"
    "            print(r)\n"
    "finally:\n"
    "    sys.stdout.flush()\n"
    "    sys.stderr.flush()\n"
    "    if sentinel:\n"
    "        out_state = {}\n"
    "        for k, v in ns.items():\n"
    "            if k in _RESERVED or (k.startswith('__') and k.endswith('__')):\n"
    "                continue\n"
    "            if isinstance(v, types.ModuleType):\n"
    "                out_state[k] = ('module', v.__name__)\n"
    "                continue\n"
    "            mod = getattr(v, '__module__', None)\n"
    "            qual = getattr(v, '__qualname__', None)\n"
    "            if isinstance(mod, str) and mod != '__main__' and isinstance(qual, str) and '<locals>' not in qual:\n"
    "                out_state[k] = ('attr', mod, qual)\n"
    "                continue\n"
    "            if k in _saved_defs and mod == '__main__':\n"
    "                continue\n"
    "            try:\n"
    "                raw = pickle.dumps(v)\n"
    "            except Exception:\n"
    "                continue\n"
    "            out_state[k] = ('pickle', raw)\n"
    "        live_defs = {k: src for k, src in _saved_defs.items() if k in ns}\n"
    "        if live_defs:\n"
    "            out_state['__pythia_defs__'] = live_defs\n"
    "        try:\n"
    "            blob = base64.b64encode(pickle.dumps(out_state)).decode('ascii')\n"
    "            sys.stdout.write(f'\\n{sentinel}:{blob}\\n')\n"
    "            sys.stdout.flush()\n"
    "        except Exception:\n"
    "            pass\n"
    "if exit_code:\n"
    "    sys.exit(exit_code)\n"
)


@dataclass
class ToolExecResult:
    tool_name: str
    status: ExecutionStatus
    output: str
    success: bool
    exit_code: Optional[int] = None
    provenance: str = ""
    fault: Optional[MissingFileFault] = None
    touched_paths: List[str] = field(default_factory=list)
    wall_sec: float = 0.0
    optimistic_sources: List[str] = field(default_factory=list)


class PartialObservationInterceptor:
    """Executes tool calls against a single lazy Copy-on-Write branch (`CoWBranch`)."""

    def __init__(
        self,
        branch: CoWBranch,
        *,
        exec_policy: ExecPolicy = "optimistic",
        repro: Optional[ResolvedRepro] = None,
        allow_sandbox_exec: bool = True,
        broad_sandbox_exec: Optional[bool] = None,
        allow_network: bool = False,
        allow_fuzzy_cache: Optional[bool] = None,
        sandbox_timeout_sec: float = 60.0,
        fault_synthesizer: Optional[Callable[[MissingFileFault, CoWBranch], Optional[List[str]]]] = None,
        external_handler: Optional[Callable[[str, str, CoWBranch], Optional[ToolExecResult]]] = None,
        clock_ticks: int = 0,
        icron_state_b64: str = "",
    ) -> None:
        self.branch = branch
        self.exec_policy: ExecPolicy = exec_policy
        self.repro: ResolvedRepro = repro if repro is not None else resolve_repro_config("ambient")
        self.allow_sandbox_exec = allow_sandbox_exec
        self.broad_sandbox_exec = (exec_policy == "optimistic") if broad_sandbox_exec is None else broad_sandbox_exec
        self.allow_network = bool(allow_network)
        self.allow_fuzzy_cache = (exec_policy == "optimistic") if allow_fuzzy_cache is None else allow_fuzzy_cache
        self.sandbox_timeout_sec = sandbox_timeout_sec
        self.fault_synthesizer = fault_synthesizer
        self.external_handler = external_handler
        self._chunk_seq = 0
        self._clock_ticks = clock_ticks
        self._turn_opt_sources: List[str] = []
        self._icron_state_b64: str = icron_state_b64

    def _next_virtual_epoch(self) -> int:
        ep = self.repro.clock_start_epoch + self._clock_ticks * self.repro.clock_step_sec
        self._clock_ticks += 1
        return ep

    def _note_provenance(self, prov: str) -> None:
        if prov in ("host_disk_ro", "partial_completed_git", "partial_completed_host", "synthetic_oracle", "fuzzy_cache"):
            if prov not in self._turn_opt_sources:
                self._turn_opt_sources.append(prov)

    def _next_chunk(self) -> int:
        self._chunk_seq += 1
        return self._chunk_seq

    def execute(self, tool_name: str, arguments: Mapping[str, Any]) -> ToolExecResult:
        t0 = time.monotonic()
        self._turn_opt_sources = []
        if tool_name == "update_plan":
            plan = arguments.get("plan")
            if isinstance(plan, list):
                self.branch.plan = [dict(x) for x in plan if isinstance(x, Mapping)]
            return ToolExecResult(
                tool_name=tool_name,
                status=ExecutionStatus.OK,
                output="Plan updated",
                success=True,
                exit_code=0,
                provenance="vfs_builtin",
                wall_sec=time.monotonic() - t0,
            )
        if tool_name == "apply_patch":
            return self._exec_apply_patch(str(arguments.get("patch", "")), t0)
        if tool_name == "exec_command":
            cmd = str(arguments.get("cmd", ""))
            workdir = str(arguments.get("workdir") or "")
            yield_ms = arguments.get("yield_time_ms")
            timeout_override: Optional[float] = None
            if isinstance(yield_ms, (int, float)) and yield_ms > 0:
                timeout_override = max(self.sandbox_timeout_sec, min(120.0, float(yield_ms) / 1000.0 + 5.0))
            return self._exec_command(cmd, workdir, t0, timeout_sec=timeout_override)
        if tool_name == "icron":
            if self.external_handler is not None:
                handled = self.external_handler("icron", str(arguments), self.branch)
                if handled is not None:
                    return handled
            return self._exec_icron(arguments, t0)
        if tool_name == "write_stdin":
            return ToolExecResult(
                tool_name=tool_name,
                status=ExecutionStatus.UNSUPPORTED_COMMAND,
                output="No active interactive command session (commands run to completion synchronously in exec_command).",
                success=False,
                exit_code=1,
                provenance="unsupported",
                wall_sec=time.monotonic() - t0,
            )
        return ToolExecResult(
            tool_name=tool_name,
            status=ExecutionStatus.UNSUPPORTED_COMMAND,
            output=f"Unknown tool: {tool_name}",
            success=False,
            exit_code=1,
            provenance="unsupported",
            wall_sec=time.monotonic() - t0,
        )

    def _exec_icron(self, arguments: Mapping[str, Any], t0: float) -> ToolExecResult:
        try:
            call = _read_icron_call(arguments)
        except _IcronError as exc:
            return ToolExecResult(
                tool_name="icron",
                status=ExecutionStatus.TOOL_ERROR,
                output=str(exc),
                success=False,
                exit_code=1,
                provenance="icron_error",
                wall_sec=time.monotonic() - t0,
            )

        if call.name == "jobs":
            return ToolExecResult(
                tool_name="icron",
                status=ExecutionStatus.OK,
                output="0 pending jobs\n",
                success=True,
                exit_code=0,
                provenance="vfs_builtin",
                wall_sec=time.monotonic() - t0,
            )
        if call.name == "help":
            return ToolExecResult(
                tool_name="icron",
                status=ExecutionStatus.OK,
                output=(
                    "Available in replay: exec(wait=10) (runs Python in the replay sandbox with "
                    "os/subprocess/file I/O and optional text), compact(focus=None), jobs(). "
                    "Background scheduling and yield are disabled in replay.\n"
                ),
                success=True,
                exit_code=0,
                provenance="vfs_builtin",
                wall_sec=time.monotonic() - t0,
            )
        if call.name == "compact":
            return ToolExecResult(
                tool_name="icron",
                status=ExecutionStatus.OK,
                output="Compaction scheduled once this tool batch is saved.",
                success=True,
                exit_code=0,
                provenance="coldstart_compact",
                wall_sec=time.monotonic() - t0,
            )
        if call.name == "exec":
            code = str(call.arguments["code"])
            given_text = call.arguments.get("text")
            wait = call.arguments.get("wait", 10)
            if not self.allow_sandbox_exec:
                return ToolExecResult(
                    tool_name="icron",
                    status=ExecutionStatus.UNVERIFIABLE_EXTERNAL,
                    output="icron code execution is disabled when sandbox execution is off.",
                    success=False,
                    exit_code=1,
                    provenance="external_fail_closed",
                    wall_sec=time.monotonic() - t0,
                )
            if (
                not self.repro.ro_host_bind
                and has_unsafe_host_mutation(code, workspace_root=self.branch.base.workspace_root)
            ):
                return ToolExecResult(
                    tool_name="icron",
                    status=ExecutionStatus.UNVERIFIABLE_EXTERNAL,
                    output="icron code blocked: potentially mutates paths outside the replay workspace.",
                    success=False,
                    exit_code=1,
                    provenance="external_fail_closed",
                    wall_sec=time.monotonic() - t0,
                )
            cur_epoch = self._next_virtual_epoch() if (self.repro.pin_clock or self.repro.pin_mtimes) else 0
            wait_sec = float(wait) if isinstance(wait, (int, float)) and wait > 0 else 10.0
            eff_timeout = min(self.sandbox_timeout_sec, max(10.0, wait_sec))
            sentinel = f"__PYTHIA_ICRON_STATE_{secrets.token_hex(8)}__"
            payload_json = json.dumps({
                "code": code,
                "text": given_text,
                "state_b64": self._icron_state_b64,
                "sentinel": sentinel,
            })
            runner_cmd = f"python3 -c {shlex.quote(_ICRON_SANDBOX_RUNNER)}"
            out, ec, prov_name, touched, timed_out = run_sandbox_subprocess(
                self.branch,
                self.repro,
                runner_cmd,
                exec_policy=self.exec_policy,
                cur_epoch=cur_epoch,
                timeout_sec=eff_timeout,
                hydrate_hint=code,
                stdin_text=payload_json,
                note_provenance=self._note_provenance,
            )
            marker = f"\n{sentinel}:"
            if marker in out:
                head_out, tail_state = out.rsplit(marker, 1)
                state_line = tail_state.splitlines()[0].strip() if tail_state else ""
                if state_line:
                    self._icron_state_b64 = state_line
                out = head_out
            wall = time.monotonic() - t0
            if len(out) > _ICRON_MAX_OUTPUT_CHARS:
                head_n = int(_ICRON_MAX_OUTPUT_CHARS * 0.8)
                tail_n = _ICRON_MAX_OUTPUT_CHARS - head_n
                out = out[:head_n] + "\n...[truncated]...\n" + out[-tail_n:]
            return ToolExecResult(
                tool_name="icron",
                status=(ExecutionStatus.OK if (not timed_out and ec == 0) else ExecutionStatus.TOOL_ERROR),
                output=out if out else f"(no output; wall time: {wall:.3f}s)\n",
                success=(not timed_out and ec == 0),
                exit_code=(124 if timed_out else ec),
                provenance=prov_name,
                touched_paths=touched,
                wall_sec=wall,
                optimistic_sources=list(self._turn_opt_sources),
            )
        return ToolExecResult(
            tool_name="icron",
            status=ExecutionStatus.UNVERIFIABLE_EXTERNAL,
            output="icron background scheduling/yield is disabled in replay; use exec() to run Python directly.",
            success=False,
            exit_code=1,
            provenance="external_fail_closed",
            wall_sec=time.monotonic() - t0,
        )

    # --- apply_patch (backed by `pythia.interaction.local_tools.patch`) ---
    def _exec_apply_patch(self, patch_text: str, t0: float) -> ToolExecResult:
        try:
            ops = parse_patch(patch_text)
        except ValueError as exc:
            return ToolExecResult(
                tool_name="apply_patch",
                status=ExecutionStatus.TOOL_ERROR,
                output=f"Tool 'apply_patch' failed: ValueError: {exc}",
                success=False,
                exit_code=1,
                provenance="vfs_patch",
                wall_sec=time.monotonic() - t0,
            )

        staged: Dict[str, FileState] = {}
        summary_lines: List[str] = []
        touched: List[str] = []

        def _get_staged_or_branch(path: str) -> Tuple[List[str], Optional[int]]:
            p = self.branch.norm(path)
            if p in staged:
                st = staged[p]
                if st.kind == "deleted":
                    raise FileNotFoundError(f"No such file or directory: {p}")
                return st.lines, st.mode
            lines, prov = self._read_complete_with_optional_synth(p)
            self._note_provenance(prov)
            st_cur = self.branch.get_file_state(p)
            return lines, (st_cur.mode if st_cur is not None else None)

        for op in ops:
            p = self.branch.norm(op.path)
            if op.kind == "add":
                staged[p] = FileState(kind="complete", lines=list(op.content_lines), provenance="branch_cow")
                summary_lines.append(f"A {op.path}")
                touched.append(p)
            elif op.kind == "delete":
                try:
                    _get_staged_or_branch(p)
                except MissingFileFault as fault:
                    return self._fault_result("apply_patch", fault, t0)
                except FileNotFoundError as exc:
                    return ToolExecResult(
                        tool_name="apply_patch",
                        status=ExecutionStatus.TOOL_ERROR,
                        output=f"Tool 'apply_patch' failed: FileNotFoundError: {exc}",
                        success=False,
                        exit_code=1,
                        provenance="vfs_patch",
                        wall_sec=time.monotonic() - t0,
                    )
                staged[p] = FileState(kind="deleted", provenance="branch_cow")
                summary_lines.append(f"D {op.path}")
                touched.append(p)
            else:
                try:
                    old_lines, old_mode = _get_staged_or_branch(p)
                except MissingFileFault as fault:
                    return self._fault_result("apply_patch", fault, t0)
                except FileNotFoundError as exc:
                    return ToolExecResult(
                        tool_name="apply_patch",
                        status=ExecutionStatus.TOOL_ERROR,
                        output=f"Tool 'apply_patch' failed: FileNotFoundError: {exc}",
                        success=False,
                        exit_code=1,
                        provenance="vfs_patch",
                        wall_sec=time.monotonic() - t0,
                    )
                try:
                    new_lines = apply_hunks_to_lines(old_lines, op.hunks, path=op.path)
                except ValueError as exc:
                    return ToolExecResult(
                        tool_name="apply_patch",
                        status=ExecutionStatus.TOOL_ERROR,
                        output=f"Tool 'apply_patch' failed: ValueError: {exc}",
                        success=False,
                        exit_code=1,
                        provenance="vfs_patch",
                        wall_sec=time.monotonic() - t0,
                    )
                dst = self.branch.norm(op.move_to) if op.move_to else p
                if op.move_to and dst != p:
                    staged[p] = FileState(kind="deleted", provenance="branch_cow")
                    staged[dst] = FileState(kind="complete", lines=new_lines, provenance="branch_cow", mode=old_mode)
                    summary_lines.append(f"M {op.move_to}")
                    touched.extend([p, dst])
                else:
                    staged[p] = FileState(kind="complete", lines=new_lines, provenance="branch_cow", mode=old_mode)
                    summary_lines.append(f"M {op.path}")
                    touched.append(p)

        self.branch.overlay.update(staged)
        return ToolExecResult(
            tool_name="apply_patch",
            status=ExecutionStatus.OK,
            output="\n".join(summary_lines),
            success=True,
            exit_code=0,
            provenance="vfs_patch",
            touched_paths=touched,
            wall_sec=time.monotonic() - t0,
            optimistic_sources=list(self._turn_opt_sources),
        )

    def _read_complete_with_optional_synth(self, norm_path: str) -> Tuple[List[str], str]:
        try:
            lines, prov = self.branch.read_complete_lines(norm_path)
            self._note_provenance(prov)
            return lines, prov
        except MissingFileFault as fault:
            if self.fault_synthesizer is not None:
                synth_lines = self.fault_synthesizer(fault, self.branch)
                if synth_lines is not None:
                    self.branch.overlay[norm_path] = FileState(
                        kind="complete", lines=list(synth_lines), provenance="synthetic_oracle"
                    )
                    self._note_provenance("synthetic_oracle")
                    return synth_lines, "synthetic_oracle"
            raise

    def _fault_result(self, tool_name: str, fault: MissingFileFault, t0: float) -> ToolExecResult:
        wall = time.monotonic() - t0
        if self.exec_policy == "optimistic":
            if tool_name == "exec_command":
                out_msg = format_exec_envelope(
                    f"{fault.path}: No such file or directory\n",
                    exit_code=1,
                    chunk_id=self._next_chunk(),
                    wall_sec=wall,
                )
            else:
                out_msg = f"File not found: {fault.path}"
        else:
            out_msg = f"PartialObservationFault: {fault}"
        return ToolExecResult(
            tool_name=tool_name,
            status=ExecutionStatus.MISSING_FILE_FAULT,
            output=out_msg,
            success=False,
            exit_code=1,
            provenance="missing_file_fault",
            fault=fault,
            touched_paths=[fault.path],
            wall_sec=wall,
        )

    # --- exec_command ---
    def _exec_command(
        self, cmd: str, workdir: str, t0: float, *, timeout_sec: Optional[float] = None
    ) -> ToolExecResult:
        stripped = cmd.strip()
        if not stripped:
            wall = time.monotonic() - t0
            return ToolExecResult(
                tool_name="exec_command",
                status=ExecutionStatus.OK,
                output=format_exec_envelope("", exit_code=0, chunk_id=self._next_chunk(), wall_sec=wall),
                success=True,
                exit_code=0,
                provenance="vfs_builtin",
                wall_sec=wall,
            )

        if EXTERNAL_NET_RE.search(stripped):
            cached = self.branch.base.cmd_cache.get(stripped)
            if cached is not None and not is_likely_mutating_remote(stripped):
                raw_out, ec, cprov = cached
                return ToolExecResult(
                    tool_name="exec_command",
                    status=ExecutionStatus.CACHED_HIT,
                    output=raw_out,
                    success=(ec == 0),
                    exit_code=ec,
                    provenance=f"cache:{cprov}",
                    wall_sec=time.monotonic() - t0,
                )
            if self.allow_fuzzy_cache and not is_likely_mutating_remote(stripped):
                ckey = canonicalize_cmd_for_cache(stripped)
                fcached = self.branch.base.fuzzy_cmd_cache.get(ckey) if ckey else None
                if fcached is not None:
                    raw_out, ec, cprov = fcached
                    return ToolExecResult(
                        tool_name="exec_command",
                        status=ExecutionStatus.CACHED_HIT,
                        output=raw_out,
                        success=(ec == 0),
                        exit_code=ec,
                        provenance=f"cache:fuzzy:{cprov}",
                        wall_sec=time.monotonic() - t0,
                        optimistic_sources=["fuzzy_cache"],
                    )
            if self.external_handler is not None:
                handled = self.external_handler("exec_command", stripped, self.branch)
                if handled is not None:
                    return handled
            return ToolExecResult(
                tool_name="exec_command",
                status=ExecutionStatus.UNVERIFIABLE_EXTERNAL,
                output=f"Replay policy: external/remote command has no valid read-only cache hit: {stripped[:160]}",
                success=False,
                exit_code=126,
                provenance="external_fail_closed",
                wall_sec=time.monotonic() - t0,
            )

        orig_cwd = self.branch.cwd
        if workdir:
            self.branch.cwd = normalize_vfs_path(workdir, workspace_root=self.branch.base.workspace_root)

        try:
            m_hd1 = HEREDOC_CMD_RE_1.match(stripped)
            m_hd2 = HEREDOC_CMD_RE_2.match(stripped) if not m_hd1 else None
            if m_hd1 or m_hd2:
                if m_hd1:
                    redir_op, raw_target, raw_body = m_hd1.group(2), m_hd1.group(3), m_hd1.group(4)
                else:
                    assert m_hd2 is not None
                    redir_op, raw_target, raw_body = m_hd2.group(1), m_hd2.group(2), m_hd2.group(4)
                target = self.branch.norm(raw_target)
                new_lines = raw_body.splitlines()
                if redir_op == ">>":
                    st = self.branch.get_file_state(target)
                    if st is not None and st.kind == "complete":
                        new_lines = list(st.lines) + new_lines
                self.branch.write_complete_lines(target, new_lines)
                wall = time.monotonic() - t0
                return ToolExecResult(
                    tool_name="exec_command",
                    status=ExecutionStatus.OK,
                    output=format_exec_envelope("", exit_code=0, chunk_id=self._next_chunk(), wall_sec=wall),
                    success=True,
                    exit_code=0,
                    provenance="vfs_builtin",
                    touched_paths=[target],
                    wall_sec=wall,
                )

            outside_wd = bool(workdir and (self.branch.cwd.startswith("..") or self.branch.cwd.startswith("/")))
            if not (outside_wd and self.exec_policy == "optimistic" and self.allow_sandbox_exec):
                chains = split_top_level_chains(stripped)
                chain_res = self._try_exec_vfs_chain(chains, t0)
                if chain_res is not None:
                    return chain_res

            if not self.branch.overlay:
                cached_local = self.branch.base.cmd_cache.get(stripped)
                if cached_local is not None:
                    raw_out, ec, cprov = cached_local
                    return ToolExecResult(
                        tool_name="exec_command",
                        status=ExecutionStatus.CACHED_HIT,
                        output=raw_out,
                        success=(ec == 0),
                        exit_code=ec,
                        provenance=f"cache:{cprov}",
                        wall_sec=time.monotonic() - t0,
                    )
                if self.allow_fuzzy_cache:
                    ckey = canonicalize_cmd_for_cache(stripped)
                    fcached_local = self.branch.base.fuzzy_cmd_cache.get(ckey) if ckey else None
                    if fcached_local is not None:
                        raw_out, ec, cprov = fcached_local
                        return ToolExecResult(
                            tool_name="exec_command",
                            status=ExecutionStatus.CACHED_HIT,
                            output=raw_out,
                            success=(ec == 0),
                            exit_code=ec,
                            provenance=f"cache:fuzzy:{cprov}",
                            wall_sec=time.monotonic() - t0,
                            optimistic_sources=["fuzzy_cache"],
                        )

            if self.allow_sandbox_exec and self._can_sandbox_exec(stripped):
                return self._exec_in_ephemeral_sandbox(
                    stripped, t0, timeout_sec=timeout_sec, raw_workdir=workdir
                )

            return ToolExecResult(
                tool_name="exec_command",
                status=ExecutionStatus.UNSUPPORTED_COMMAND,
                output=f"Replay policy: command unsupported by lightweight interceptor: {stripped[:160]}",
                success=False,
                exit_code=127,
                provenance="unsupported",
                wall_sec=time.monotonic() - t0,
            )
        finally:
            self.branch.cwd = orig_cwd

    def _try_exec_vfs_chain(self, chains: List[Tuple[str, str]], t0: float) -> Optional[ToolExecResult]:
        if not chains or any("<<" in seg for seg, _ in chains):
            return None
        opt_fallback = self.exec_policy == "optimistic" and self.allow_sandbox_exec
        for seg, _ in chains:
            if opt_fallback and ("$(" in seg or "`" in seg):
                return None
            pipes = split_top_level_pipes(strip_stderr_devnull(seg))
            if not pipes:
                continue
            for pi, pseg in enumerate(pipes):
                lhs, redir = extract_stdout_redirect(pseg)
                try:
                    toks = shlex.split(lhs)
                except ValueError:
                    return None
                if not toks:
                    continue
                cmd0 = toks[0]
                if cmd0 == "date":
                    if not self.repro.pin_clock:
                        return None
                    continue
                if cmd0 not in VFS_BUILTINS:
                    return None
                if pi > 0 and cmd0 not in PIPE_FILTERS:
                    return None
                if opt_fallback:
                    args0 = toks[1:]
                    if cmd0 == "sed":
                        if "-i" in args0 or any(a.startswith("-i") for a in args0):
                            return None
                        pos_s = [a for a in args0 if not a.startswith("-")]
                        if pos_s and not re.fullmatch(r"\d+(?:,\d+)?p", pos_s[0]):
                            return None
                    elif cmd0 in ("grep", "rg"):
                        if any(
                            a.startswith("--include")
                            or a.startswith("--exclude")
                            or (a.startswith("-") and bool(set(a[1:]) & {"l", "L", "c", "o", "w", "F"}))
                            for a in args0
                        ):
                            return None
                        if any(any(ch in a for ch in "*?[") for a in args0[1:] if not a.startswith("-")):
                            return None
                    elif cmd0 == "git":
                        if redir is not None:
                            return None
                        sub_g = ""
                        gi = 0
                        while gi < len(args0):
                            if args0[gi] in ("-C", "-c") and gi + 1 < len(args0):
                                gi += 2
                                continue
                            if not args0[gi].startswith("-"):
                                sub_g = args0[gi]
                                break
                            gi += 1
                        if sub_g not in ("status", "diff", "log", "rev-parse", "show", "ls-files", "add", "commit"):
                            return None

        outputs: List[str] = []
        touched: List[str] = []
        last_ec = 0
        provs: Set[str] = set()
        saved_cwd = self.branch.cwd

        for seg, op_before in chains:
            if op_before == "&&" and last_ec != 0:
                continue
            if op_before == "||" and last_ec == 0:
                continue
            try:
                body, ec, prov, seg_touched = self._exec_vfs_pipeline(strip_stderr_devnull(seg))
            except MissingFileFault as fault:
                self.branch.cwd = saved_cwd
                return self._fault_result("exec_command", fault, t0)
            last_ec = ec
            provs.add(prov)
            touched.extend(seg_touched)
            if body:
                outputs.append(body)

        wall = time.monotonic() - t0
        joined = "".join(o if o.endswith("\n") else (o + "\n") for o in outputs) if outputs else ""
        return ToolExecResult(
            tool_name="exec_command",
            status=(ExecutionStatus.OK if last_ec == 0 else ExecutionStatus.TOOL_ERROR),
            output=format_exec_envelope(joined, exit_code=last_ec, chunk_id=self._next_chunk(), wall_sec=wall),
            success=(last_ec == 0),
            exit_code=last_ec,
            provenance=",".join(sorted(provs)) or "vfs_builtin",
            touched_paths=touched,
            wall_sec=wall,
            optimistic_sources=list(self._turn_opt_sources),
        )

    def _exec_vfs_pipeline(self, seg: str) -> Tuple[str, int, str, List[str]]:
        pipes = split_top_level_pipes(seg)
        touched: List[str] = []
        if len(pipes) == 2:
            t0 = shlex.split(pipes[0])
            t1 = shlex.split(pipes[1])
            if len(t0) >= 2 and t0[0] == "nl" and len(t1) >= 3 and t1[0] == "sed" and "-n" in t1:
                m_rng = re.fullmatch(r"(\d+),(\d+)p", t1[-1])
                if m_rng:
                    path_arg = [x for x in t0[1:] if not x.startswith("-")]
                    if len(path_arg) == 1:
                        lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
                        rows, prov = self.branch.read_line_range(path_arg[0], lo, hi)
                        self._note_provenance(prov)
                        out = "".join(f"{lno:6d}\t{txt}\n" for lno, txt in rows)
                        return out, 0, f"vfs_builtin({prov})", [self.branch.norm(path_arg[0])]

        stdin_text: Optional[str] = None
        last_ec = 0
        last_prov = "vfs_builtin"
        for pseg in pipes:
            lhs, redir = extract_stdout_redirect(pseg)
            toks = shlex.split(lhs)
            if not toks:
                continue
            out, ec, prov, seg_touched = self._exec_single_vfs_cmd(toks, stdin_text=stdin_text)
            last_ec = ec
            last_prov = prov
            touched.extend(seg_touched)
            if redir is not None:
                rop, rpath = redir
                if rpath != "/dev/null":
                    np = self.branch.norm(rpath)
                    new_lines = out.splitlines()
                    if rop == ">>":
                        st = self.branch.get_file_state(np)
                        if st is not None and st.kind == "complete":
                            new_lines = list(st.lines) + new_lines
                    self.branch.write_complete_lines(np, new_lines)
                    touched.append(np)
                stdin_text = ""
            else:
                stdin_text = out
        return stdin_text or "", last_ec, last_prov, touched

    def _exec_single_vfs_cmd(
        self, toks: List[str], *, stdin_text: Optional[str] = None
    ) -> Tuple[str, int, str, List[str]]:
        cmd = toks[0]
        args = toks[1:]

        if cmd in ("true", "set"):
            return "", 0, "vfs_builtin", []
        if cmd == "false":
            return "", 1, "vfs_builtin", []
        if cmd == "date" and self.repro.pin_clock:
            return format_virtual_date(self._next_virtual_epoch(), args), 0, "vfs_builtin(pinned_clock)", []
        if cmd == "sleep" and (self.exec_policy == "optimistic" or self.repro.pin_clock):
            return "", 0, "vfs_builtin(sleep_stub)", []
        if cmd == "pwd":
            ws = self.branch.base.workspace_root or "/"
            full = posixpath.join(ws, self.branch.cwd) if self.branch.cwd else ws
            return full + "\n", 0, "vfs_builtin", []
        if cmd == "cd":
            target = args[0] if args else ""
            if not target or target == "~":
                self.branch.cwd = ""
            else:
                self.branch.cwd = normalize_vfs_path(
                    target, cwd=self.branch.cwd, workspace_root=self.branch.base.workspace_root
                )
            return "", 0, "vfs_builtin", []
        if cmd == "echo":
            no_nl = False
            if args and args[0] == "-n":
                no_nl = True
                args = args[1:]
            s = " ".join(args)
            return (s if no_nl else s + "\n"), 0, "vfs_builtin", []

        if cmd == "cat":
            files = [a for a in args if not a.startswith("-")]
            if not files:
                return stdin_text or "", 0, "vfs_builtin", []
            chunks: List[str] = []
            touched: List[str] = []
            for f in files:
                np = self.branch.norm(f)
                try:
                    lines, _ = self._read_complete_with_optional_synth(np)
                except FileNotFoundError:
                    return f"cat: {f}: No such file or directory\n", 1, "vfs_builtin", [np]
                chunks.append("\n".join(lines) + ("\n" if lines else ""))
                touched.append(np)
            return "".join(chunks), 0, "vfs_builtin", touched

        if cmd == "nl":
            files = [a for a in args if not a.startswith("-") and a not in ("a", "t", "n")]
            if not files and stdin_text is not None:
                lines = stdin_text.splitlines()
                return "".join(f"{i:6d}\t{ln}\n" for i, ln in enumerate(lines, 1)), 0, "vfs_builtin", []
            np = self.branch.norm(files[0])
            try:
                lines, _ = self._read_complete_with_optional_synth(np)
            except FileNotFoundError:
                return f"nl: {files[0]}: No such file or directory\n", 1, "vfs_builtin", [np]
            return "".join(f"{i:6d}\t{ln}\n" for i, ln in enumerate(lines, 1)), 0, "vfs_builtin", [np]

        if cmd == "head":
            n = 10
            files = []
            i = 0
            while i < len(args):
                if args[i] == "-n" and i + 1 < len(args):
                    n = int(args[i + 1])
                    i += 2
                elif args[i].startswith("-n") and args[i][2:].isdigit():
                    n = int(args[i][2:])
                    i += 1
                elif args[i].startswith("-") and args[i][1:].isdigit():
                    n = int(args[i][1:])
                    i += 1
                else:
                    files.append(args[i])
                    i += 1
            if not files:
                lines = (stdin_text or "").splitlines()[:n]
                return ("\n".join(lines) + ("\n" if lines else "")), 0, "vfs_builtin", []
            np = self.branch.norm(files[0])
            try:
                rows, prov = self.branch.read_line_range(np, 1, n)
                self._note_provenance(prov)
            except FileNotFoundError:
                return f"head: cannot open '{files[0]}': No such file or directory\n", 1, "vfs_builtin", [np]
            return "".join(f"{txt}\n" for _, txt in rows), 0, "vfs_builtin", [np]

        if cmd == "tail":
            n = 10
            from_line: Optional[int] = None
            files = []
            i = 0
            while i < len(args):
                if args[i] == "-n" and i + 1 < len(args):
                    val = args[i + 1]
                    if val.startswith("+"):
                        from_line = int(val[1:])
                    else:
                        n = int(val)
                    i += 2
                elif args[i].startswith("-n"):
                    val = args[i][2:]
                    if val.startswith("+"):
                        from_line = int(val[1:])
                    else:
                        n = int(val)
                    i += 1
                elif args[i].startswith("-") and args[i][1:].isdigit():
                    n = int(args[i][1:])
                    i += 1
                else:
                    files.append(args[i])
                    i += 1
            if not files:
                lines = (stdin_text or "").splitlines()
            else:
                np = self.branch.norm(files[0])
                try:
                    lines, _ = self._read_complete_with_optional_synth(np)
                except FileNotFoundError:
                    return f"tail: cannot open '{files[0]}': No such file or directory\n", 1, "vfs_builtin", [np]
            sliced = lines[max(0, from_line - 1) :] if from_line is not None else lines[-n:]
            return ("\n".join(sliced) + ("\n" if sliced else "")), 0, "vfs_builtin", []

        if cmd == "sed":
            pos_args = [a for a in args if a not in ("-n", "-e")]
            if not pos_args:
                return stdin_text or "", 0, "vfs_builtin", []
            expr = pos_args[0]
            files = pos_args[1:]
            m_rng = re.fullmatch(r"(\d+),(\d+)p", expr)
            m_one = re.fullmatch(r"(\d+)p", expr)
            if m_rng or m_one:
                lo = int(m_rng.group(1)) if m_rng else int(m_one.group(1))
                hi = int(m_rng.group(2)) if m_rng else lo
                if not files:
                    lines = (stdin_text or "").splitlines()
                    sel = lines[max(0, lo - 1) : hi]
                    return ("\n".join(sel) + ("\n" if sel else "")), 0, "vfs_builtin", []
                np = self.branch.norm(files[0])
                try:
                    rows, prov = self.branch.read_line_range(np, lo, hi)
                    self._note_provenance(prov)
                except FileNotFoundError:
                    return f"sed: can't read {files[0]}: No such file or directory\n", 2, "vfs_builtin", [np]
                return "".join(f"{txt}\n" for _, txt in rows), 0, "vfs_builtin", [np]
            return f"sed: unsupported expression in VFS builtin: {expr}\n", 1, "vfs_builtin", []

        if cmd == "wc":
            flags = {a for a in args if a.startswith("-")}
            files = [a for a in args if not a.startswith("-")]
            only_l = "-l" in flags and "-w" not in flags and "-c" not in flags
            if not files:
                txt = stdin_text or ""
                if only_l:
                    return f"{len(txt.splitlines())}\n", 0, "vfs_builtin", []
                return f"{len(txt.splitlines())} {len(txt.split())} {len(txt.encode())}\n", 0, "vfs_builtin", []
            out_lines: List[str] = []
            for f in files:
                np = self.branch.norm(f)
                try:
                    lines, _ = self._read_complete_with_optional_synth(np)
                except FileNotFoundError:
                    return f"wc: {f}: No such file or directory\n", 1, "vfs_builtin", [np]
                txt = "\n".join(lines) + ("\n" if lines else "")
                if only_l:
                    out_lines.append(f"{len(lines)} {f}")
                else:
                    out_lines.append(f"{len(lines)} {len(txt.split())} {len(txt.encode())} {f}")
            return "\n".join(out_lines) + "\n", 0, "vfs_builtin", []

        if cmd == "ls":
            targets = [a for a in args if not a.startswith("-")] or [""]
            d_flag = any(a.startswith("-") and "d" in a[1:] for a in args)
            out_chunks: List[str] = []
            err_chunks: List[str] = []
            for t in targets:
                resolved = self.branch.resolve_symlink(t) if t else ""
                st = self.branch.get_file_state(resolved) if resolved else None
                if st is not None and st.kind != "deleted":
                    out_chunks.append(t + "\n")
                elif d_flag:
                    try:
                        self.branch.list_dir(t)
                        out_chunks.append(t + "\n")
                    except MissingFileFault:
                        if len(targets) == 1:
                            raise
                        err_chunks.append(f"ls: cannot access '{t}': No such file or directory\n")
                else:
                    try:
                        ents = self.branch.list_dir(t)
                        if len(targets) > 1:
                            out_chunks.append(f"{t}:\n")
                        out_chunks.append("\n".join(ents) + ("\n" if ents else ""))
                    except MissingFileFault:
                        if len(targets) == 1:
                            raise
                        err_chunks.append(f"ls: cannot access '{t}': No such file or directory\n")
            return "".join(out_chunks) + "".join(err_chunks), (2 if err_chunks else 0), "vfs_builtin", []

        if cmd == "find":
            root_arg = args[0] if (args and not args[0].startswith("-")) else ""
            name_pat: Optional[str] = None
            max_depth: Optional[int] = None
            i = 1 if root_arg else 0
            while i < len(args):
                if args[i] == "-name" and i + 1 < len(args):
                    name_pat = args[i + 1]
                    i += 2
                elif args[i] == "-maxdepth" and i + 1 < len(args):
                    max_depth = int(args[i + 1])
                    i += 2
                else:
                    i += 1
            norm_root = self.branch.norm(root_arg).strip("/")
            files = self.branch.iter_known_files_under(norm_root)
            if not files and norm_root:
                self.branch.list_dir(norm_root)
            res: List[str] = []
            pref_depth = len(norm_root.split("/")) if norm_root else 0
            for fp in files:
                if max_depth is not None and (len(fp.split("/")) - pref_depth) > max_depth:
                    continue
                if name_pat is not None and not fnmatch.fnmatch(posixpath.basename(fp), name_pat):
                    continue
                res.append(fp)
            return ("\n".join(res) + ("\n" if res else "")), 0, "vfs_builtin", []

        if cmd in ("grep", "rg"):
            return self._exec_grep(cmd, args, stdin_text)

        if cmd == "mkdir":
            for d in [a for a in args if not a.startswith("-")]:
                self.branch.created_dirs.add(self.branch.norm(d).strip("/"))
            return "", 0, "vfs_builtin", []

        if cmd == "touch":
            touched = []
            for f in [a for a in args if not a.startswith("-")]:
                np = self.branch.norm(f)
                if self.branch.get_file_state(np) is None:
                    self.branch.write_complete_lines(np, [])
                touched.append(np)
            return "", 0, "vfs_builtin", touched

        if cmd == "rm":
            force = any("f" in a for a in args if a.startswith("-"))
            touched = []
            for t in [a for a in args if not a.startswith("-")]:
                np = self.branch.norm(t)
                st = self.branch.get_file_state(np)
                if st is None or st.kind == "deleted":
                    if not force:
                        return f"rm: cannot remove '{t}': No such file or directory\n", 1, "vfs_builtin", touched
                    continue
                self.branch.delete_file(np)
                touched.append(np)
            return "", 0, "vfs_builtin", touched

        if cmd in ("mv", "cp"):
            paths = [a for a in args if not a.startswith("-")]
            if len(paths) != 2:
                return f"{cmd}: expected 2 path arguments\n", 1, "vfs_builtin", []
            src, dst = self.branch.norm(paths[0]), self.branch.norm(paths[1])
            try:
                lines, _ = self._read_complete_with_optional_synth(src)
            except FileNotFoundError:
                return f"{cmd}: cannot stat '{paths[0]}': No such file or directory\n", 1, "vfs_builtin", []
            src_st = self.branch.get_file_state(src)
            self.branch.write_complete_lines(dst, lines, mode=(src_st.mode if src_st else None))
            if cmd == "mv":
                self.branch.delete_file(src)
            return "", 0, "vfs_builtin", [src, dst]

        if cmd in ("test", "["):
            expr = args[:-1] if (cmd == "[" and args and args[-1] == "]") else args
            if len(expr) == 2 and expr[0] in ("-L", "-h"):
                np = self.branch.norm(expr[1])
                ok = self.branch.read_symlink(np) is not None
                return "", (0 if ok else 1), "vfs_builtin", [np]
            if len(expr) == 2 and expr[0] in ("-f", "-e", "-s"):
                np = self.branch.resolve_symlink(expr[1])
                st = self.branch.get_file_state(np)
                ok = st is not None and st.kind not in ("deleted", "symlink")
                if ok and expr[0] == "-s" and st.kind == "complete":
                    ok = len(st.lines) > 0
                elif ok and expr[0] == "-s" and st.kind == "binary":
                    ok = len(st.raw_bytes or b"") > 0
                if not ok and expr[0] == "-e":
                    try:
                        self.branch.list_dir(np)
                        ok = True
                    except MissingFileFault:
                        pass
                return "", (0 if ok else 1), "vfs_builtin", [np]
            if len(expr) == 2 and expr[0] == "-d":
                try:
                    self.branch.list_dir(expr[1])
                    return "", 0, "vfs_builtin", []
                except MissingFileFault:
                    return "", 1, "vfs_builtin", []
            return "", 1, "vfs_builtin", []

        if cmd == "git":
            return self._exec_virtual_git(args)

        return f"{cmd}: unsupported in VFS\n", 127, "unsupported", []

    def _exec_grep(self, cmd: str, args: List[str], stdin_text: Optional[str]) -> Tuple[str, int, str, List[str]]:
        ignore_case = False
        fixed = False
        extended = cmd == "rg"
        show_lno = cmd == "rg"
        files_only = False
        count_only = False
        ctx_before = 0
        ctx_after = 0
        pattern: Optional[str] = None
        targets: List[str] = []
        i = 0
        while i < len(args):
            a = args[i]
            if a == "-e" and i + 1 < len(args):
                pattern = args[i + 1]
                i += 2
            elif a == "-A" and i + 1 < len(args) and args[i + 1].isdigit():
                ctx_after = int(args[i + 1])
                i += 2
            elif a == "-B" and i + 1 < len(args) and args[i + 1].isdigit():
                ctx_before = int(args[i + 1])
                i += 2
            elif a == "-C" and i + 1 < len(args) and args[i + 1].isdigit():
                ctx_before = ctx_after = int(args[i + 1])
                i += 2
            elif a in ("--include", "--glob", "-g", "-m") and i + 1 < len(args):
                i += 2
            elif a.startswith("-") and a != "-":
                if "i" in a:
                    ignore_case = True
                if "F" in a:
                    fixed = True
                if "E" in a or "P" in a:
                    extended = True
                if "n" in a:
                    show_lno = True
                if "l" in a:
                    files_only = True
                if "c" in a:
                    count_only = True
                i += 1
            else:
                if pattern is None:
                    pattern = a
                else:
                    targets.append(a)
                i += 1
        if pattern is None:
            return f"{cmd}: missing pattern\n", 2, "vfs_builtin", []
        flags = re.IGNORECASE if ignore_case else 0
        py_pat = re.escape(pattern) if fixed else (pattern if extended else bre_to_python_regex(pattern))
        try:
            rx = re.compile(py_pat, flags)
        except re.error as exc:
            return f"{cmd}: invalid regex {pattern!r}: {exc}\n", 2, "vfs_builtin", []

        if not targets and stdin_text is not None:
            hits = [ln for ln in stdin_text.splitlines() if rx.search(ln)]
            return ("\n".join(hits) + ("\n" if hits else "")), (0 if hits else 1), "vfs_builtin", []

        target_files: List[str] = []
        if not targets:
            target_files = self.branch.iter_known_files_under(self.branch.cwd)
        else:
            for t in targets:
                np = self.branch.norm(t)
                st = self.branch.get_file_state(np)
                if st is not None and st.kind != "deleted":
                    target_files.append(np)
                else:
                    sub_files = self.branch.iter_known_files_under(np)
                    if not sub_files:
                        self.branch.list_dir(np)
                    target_files.extend(sub_files)

        out_lines: List[str] = []
        multi = len(target_files) > 1
        for fp in target_files:
            st = self.branch.get_file_state(fp)
            if st is None or st.kind == "deleted":
                continue
            iter_rows = (
                [(idx, ln) for idx, ln in enumerate(st.lines, 1)]
                if st.kind == "complete"
                else sorted(st.line_map.items())
            )
            hit_indices = [idx for idx, (_, ln) in enumerate(iter_rows) if rx.search(ln)]
            if not hit_indices:
                continue
            if files_only:
                out_lines.append(fp)
            elif count_only:
                out_lines.append(f"{fp}:{len(hit_indices)}" if multi else str(len(hit_indices)))
            else:
                selected: Set[int] = set()
                hit_set = set(hit_indices)
                for hi in hit_indices:
                    for j in range(max(0, hi - ctx_before), min(len(iter_rows), hi + ctx_after + 1)):
                        selected.add(j)
                for j in sorted(selected):
                    lno, ln = iter_rows[j]
                    sep = ":" if j in hit_set else "-"
                    pref = f"{fp}{sep}" if multi else ""
                    lpart = f"{lno}{sep}" if show_lno else ""
                    out_lines.append(f"{pref}{lpart}{ln}")
        return ("\n".join(out_lines) + ("\n" if out_lines else "")), (0 if out_lines else 1), "vfs_builtin", []

    # --- Virtualized read-only & branch-local git ---
    def _resolve_git_pin(self, repo_arg: str) -> Optional[GitRepoPin]:
        gb = self.branch.base.git_backing
        if gb is None:
            return None
        np = self.branch.norm(repo_arg).strip("/")
        if np in gb.pins:
            pin = gb.pins[np]
            gb._ensure_pin_resolved(pin)
            return pin
        if not np and "." in gb.pins:
            pin = gb.pins["."]
            gb._ensure_pin_resolved(pin)
            return pin
        res = gb.resolve_repo(np)
        return res[0] if res is not None else None

    def _exec_virtual_git(self, args: List[str]) -> Tuple[str, int, str, List[str]]:
        repo_dir = ""
        i = 0
        while i < len(args) and args[i].startswith("-"):
            if args[i] == "-C" and i + 1 < len(args):
                repo_dir = args[i + 1]
                i += 2
            else:
                i += 1
        if i >= len(args):
            return "usage: git <command>\n", 1, "git_virtual", []
        subcmd = args[i]
        subargs = args[i + 1 :]
        pin = self._resolve_git_pin(repo_dir)
        gb = self.branch.base.git_backing
        if pin is None or gb is None:
            return "fatal: not a git repository (or no pinned repo found)\n", 128, "git_virtual", []

        pref = "" if pin.rel_root == "." else (pin.rel_root + "/")
        vcommits = self.branch.git_virtual_commits.get(pin.rel_root, [])

        def _head_committed_state(fp: str) -> Optional[FileState]:
            for _, _, snap in reversed(vcommits):
                if fp in snap:
                    return snap[fp]
            if pin.commit_sha and gb.file_exists(fp):
                gtxt = gb.read_file(fp)
                if gtxt is not None:
                    return FileState(kind="complete", lines=gtxt.splitlines(), provenance="git")
            return None

        def _current_head_sha() -> Optional[str]:
            return vcommits[-1][0] if vcommits else pin.commit_sha

        if subcmd == "rev-parse":
            short = "--short" in subargs
            head_sha = _current_head_sha()
            if head_sha is None:
                return "fatal: ambiguous argument 'HEAD': unknown revision\n", 128, "git_virtual", []
            return (head_sha[:7] if short else head_sha) + "\n", 0, "git_virtual", []

        if subcmd == "log":
            if _current_head_sha() is None:
                return "fatal: your current branch does not have any commits yet\n", 128, "git_virtual", []
            n = 10
            for idx, a in enumerate(subargs):
                if a == "-n" and idx + 1 < len(subargs) and subargs[idx + 1].isdigit():
                    n = int(subargs[idx + 1])
                elif a.startswith("-n") and a[2:].isdigit():
                    n = int(a[2:])
            v_lines = [f"{sha[:7]} {msg}" for sha, msg, _ in reversed(vcommits)]
            rem = max(0, n - len(v_lines))
            base_out = (gb.log_oneline(pin.rel_root, n=rem) or "") if (rem > 0 and pin.commit_sha) else ""
            out = ("\n".join(v_lines[:n]) + "\n" if v_lines else "") + base_out
            return out, 0, "git_virtual", []

        if subcmd == "add":
            targets = [a for a in subargs if not a.startswith("-")]
            staged_now: List[str] = []
            if any(a in ("-A", "--all", "-u") for a in subargs) or "." in targets:
                targets = [""]
            for t in targets:
                full_t = normalize_vfs_path(
                    posixpath.join(pref.rstrip("/"), t) if t else pref.rstrip("/"),
                    workspace_root=self.branch.base.workspace_root,
                )
                st = self.branch.get_file_state(full_t) if full_t else None
                if st is not None:
                    self.branch.git_staged.add(full_t)
                    staged_now.append(full_t)
                else:
                    sub_pref = (full_t + "/") if full_t else ""
                    for fp in (*self.branch.base.files.keys(), *self.branch.overlay.keys()):
                        if fp.startswith(sub_pref):
                            self.branch.git_staged.add(fp)
                            staged_now.append(fp)
            return "", 0, "git_virtual", staged_now

        if subcmd == "commit":
            msg = ""
            quiet = "-q" in subargs or "--quiet" in subargs
            add_all_mod = "-a" in subargs or "-am" in subargs
            idx = 0
            while idx < len(subargs):
                if subargs[idx] in ("-m", "-am") and idx + 1 < len(subargs):
                    msg = subargs[idx + 1]
                    idx += 2
                else:
                    idx += 1
            if add_all_mod:
                for fp in self.branch.overlay:
                    if fp.startswith(pref):
                        self.branch.git_staged.add(fp)
            to_commit = sorted(fp for fp in self.branch.git_staged if fp.startswith(pref))
            if not to_commit:
                return "nothing to commit\n", 1, "git_virtual", []
            snap: Dict[str, FileState] = {}
            h = hashlib.sha1()
            h.update((_current_head_sha() or "root").encode())
            h.update(msg.encode())
            for fp in to_commit:
                st = self.branch.get_file_state(fp)
                if st is not None:
                    snap[fp] = st.clone()
                    h.update(fp.encode())
                    if st.kind == "complete":
                        h.update(st.to_text().encode())
                self.branch.git_staged.discard(fp)
            fake_sha = h.hexdigest()
            self.branch.git_virtual_commits.setdefault(pin.rel_root, []).append(
                (fake_sha, msg or "(virtual commit)", snap)
            )
            if quiet:
                return "", 0, "git_virtual", to_commit
            first_line = (msg or "(virtual commit)").splitlines()[0]
            return f"[main {fake_sha[:7]}] {first_line}\n {len(to_commit)} file(s) changed\n", 0, "git_virtual", to_commit

        if subcmd == "status":
            lines: List[str] = []
            all_dirty_paths = sorted(
                {fp for fp in (*self.branch.base.files.keys(), *self.branch.overlay.keys()) if fp.startswith(pref)}
            )
            for fp in all_dirty_paths:
                st = self.branch.get_file_state(fp)
                if st is None:
                    continue
                rel_p = fp[len(pref) :]
                head_st = _head_committed_state(fp)
                in_git = head_st is not None and head_st.kind != "deleted"
                if st.kind == "deleted":
                    if in_git:
                        lines.append(f" D {rel_p}")
                elif st.kind == "complete":
                    if not in_git:
                        lines.append(f"?? {rel_p}")
                    elif head_st is not None and head_st.lines != st.lines:
                        lines.append(f" M {rel_p}")
            return ("\n".join(lines) + ("\n" if lines else "")), 0, "git_virtual", []

        if subcmd == "diff":
            stat_only = "--stat" in subargs
            filter_paths = [a for a in subargs if not a.startswith("-")]
            all_dirty_paths = sorted(
                {fp for fp in (*self.branch.base.files.keys(), *self.branch.overlay.keys()) if fp.startswith(pref)}
            )
            chunks: List[str] = []
            for fp in all_dirty_paths:
                rel_p = fp[len(pref) :]
                if filter_paths and not any(rel_p == p or rel_p.startswith(p.rstrip("/") + "/") for p in filter_paths):
                    continue
                st = self.branch.get_file_state(fp)
                if st is None or st.kind == "partial":
                    continue
                head_st = _head_committed_state(fp)
                old_lines = head_st.lines if (head_st is not None and head_st.kind == "complete") else []
                new_lines = [] if st.kind == "deleted" else st.lines
                if old_lines == new_lines:
                    continue
                if stat_only:
                    chunks.append(f" {rel_p} | changed\n")
                else:
                    diff = difflib.unified_diff(
                        old_lines, new_lines, fromfile=f"a/{rel_p}", tofile=f"b/{rel_p}", lineterm=""
                    )
                    chunks.append("\n".join(diff) + "\n")
            return "".join(chunks), 0, "git_virtual", []

        if subcmd == "ls-files":
            files = gb.list_files_under(pin.rel_root) if pin.commit_sha else []
            rels = [f[len(pref) :] for f in files]
            return ("\n".join(rels) + ("\n" if rels else "")), 0, "git_virtual", []

        if subcmd == "show":
            if pin.commit_sha is None:
                return "fatal: bad default revision 'HEAD'\n", 128, "git_virtual", []
            spec = subargs[0] if subargs else "HEAD"
            if ":" in spec:
                ref, subpath = spec.split(":", 1)
                sha = pin.commit_sha if ref in ("HEAD", "") else ref
                txt = gb.read_file_at_commit(pin.rel_root, sha, subpath)
                if txt is None:
                    return f"fatal: path '{subpath}' does not exist in '{ref}'\n", 128, "git_virtual", []
                return txt, 0, "git_virtual", []
            out = gb.log_oneline(pin.rel_root, n=1) or ""
            return out, 0, "git_virtual", []

        return f"git {subcmd}: read-only virtualized git does not allow host mutation\n", 1, "git_virtual", []

    # --- Sandboxed local execution ---
    def _can_sandbox_exec(self, cmd: str) -> bool:
        if not self.repro.ro_host_bind and has_unsafe_host_mutation(cmd, workspace_root=self.branch.base.workspace_root):
            return False
        if self.broad_sandbox_exec:
            return True if self.allow_network else (not EXTERNAL_NET_RE.search(cmd))
        for raw_ln in cmd.strip().splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            if re.match(r"^(?:set\s+-[a-zA-Z]+|cd\s+\S+|export\s+\S+)", ln):
                continue
            toks = re.split(r"\s+", ln)
            i = 0
            while i < len(toks) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", toks[i]):
                i += 1
            if i < len(toks) and posixpath.basename(toks[i]) in SANDBOX_EXEC_BINS:
                return True
            return False
        return False

    def _exec_in_ephemeral_sandbox(
        self, cmd: str, t0: float, *, timeout_sec: Optional[float] = None, raw_workdir: str = ""
    ) -> ToolExecResult:
        cur_epoch = self._next_virtual_epoch() if (self.repro.pin_clock or self.repro.pin_mtimes) else 0
        eff_timeout = timeout_sec if timeout_sec is not None else self.sandbox_timeout_sec
        out, ec, prov_name, touched, timed_out = run_sandbox_subprocess(
            self.branch,
            self.repro,
            cmd,
            exec_policy=self.exec_policy,
            cur_epoch=cur_epoch,
            timeout_sec=eff_timeout,
            raw_workdir=raw_workdir,
            note_provenance=self._note_provenance,
        )
        wall = time.monotonic() - t0
        if timed_out:
            return ToolExecResult(
                tool_name="exec_command",
                status=ExecutionStatus.TOOL_ERROR,
                output=format_exec_envelope(out, exit_code=124, chunk_id=self._next_chunk(), wall_sec=wall),
                success=False,
                exit_code=124,
                provenance=prov_name,
                wall_sec=wall,
            )
        if ec != 0:
            m_fnf = re.search(r"No such file or directory:\s*'([^']+)'", out)
            if m_fnf:
                missing_p = self.branch.norm(m_fnf.group(1))
                st = self.branch.get_file_state(missing_p)
                if st is None or st.kind == "partial":
                    fault = MissingFileFault(
                        missing_p,
                        "partial_only" if (st and st.kind == "partial") else "unseen_path",
                        "referenced during sandbox execution",
                    )
                    return self._fault_result("exec_command", fault, t0)
        return ToolExecResult(
            tool_name="exec_command",
            status=(ExecutionStatus.OK if ec == 0 else ExecutionStatus.TOOL_ERROR),
            output=format_exec_envelope(out, exit_code=ec, chunk_id=self._next_chunk(), wall_sec=wall),
            success=(ec == 0),
            exit_code=ec,
            provenance=prov_name,
            touched_paths=touched,
            wall_sec=wall,
            optimistic_sources=list(self._turn_opt_sources),
        )


@dataclass
class ReplayBranchHandle:
    branch_id: str
    branch: CoWBranch
    interceptor: PartialObservationInterceptor
    replay: Optional["PartialObservationReplay"] = None
    history: List[ToolExecResult] = field(default_factory=list)

    def step(self, tool_name: str, arguments: Mapping[str, Any]) -> ToolExecResult:
        res = self.interceptor.execute(tool_name, arguments)
        self.history.append(res)
        return res

    def fork(self, new_branch_id: str) -> "ReplayBranchHandle":
        child_cow = self.branch.fork()
        child_int = PartialObservationInterceptor(
            child_cow,
            exec_policy=self.interceptor.exec_policy,
            repro=self.interceptor.repro,
            allow_sandbox_exec=self.interceptor.allow_sandbox_exec,
            broad_sandbox_exec=self.interceptor.broad_sandbox_exec,
            allow_network=self.interceptor.allow_network,
            allow_fuzzy_cache=self.interceptor.allow_fuzzy_cache,
            sandbox_timeout_sec=self.interceptor.sandbox_timeout_sec,
            fault_synthesizer=self.interceptor.fault_synthesizer,
            external_handler=self.interceptor.external_handler,
            clock_ticks=self.interceptor._clock_ticks,
            icron_state_b64=self.interceptor._icron_state_b64,
        )
        return ReplayBranchHandle(branch_id=new_branch_id, branch=child_cow, interceptor=child_int, replay=self.replay)


class PartialObservationReplay:
    """Partial Observation Replay session anchored at `(trace, branch_at_turn)`.

    Two orthogonal configuration axes:
    - Axis 1 (`exec_policy`): `"optimistic"` *(default)* vs `"pessimistic"`.
    - Axis 2 (`repro`): `"ambient"` *(default)* | `"ambient_sandbox"` | `"deterministic_env"` |
      `"isolated_ns"` | `ReproConfig(...)`.
    """

    def __init__(
        self,
        trace: ParsedTrace,
        branch_at_turn: int,
        *,
        workspace_root: Union[str, Path] = "",
        exec_policy: ExecPolicy = "optimistic",
        repro: Union[ReproLevel, ReproConfig] = "ambient",
        enable_git_backing: bool = True,
        enable_time_travel_bwd: bool = True,
        enable_host_disk_fallback: Optional[bool] = None,
        enable_partial_completion: Optional[bool] = None,
        allow_sandbox_exec: bool = True,
        broad_sandbox_exec: Optional[bool] = None,
        allow_network: bool = False,
        allow_fuzzy_cache: Optional[bool] = None,
        sandbox_timeout_sec: float = 60.0,
        fault_synthesizer: Optional[Callable[[MissingFileFault, CoWBranch], Optional[List[str]]]] = None,
        external_handler: Optional[Callable[[str, str, CoWBranch], Optional[ToolExecResult]]] = None,
    ) -> None:
        self.trace = trace
        self.branch_at_turn = max(0, min(branch_at_turn, len(trace.tool_turns)))
        self.workspace_root = str(Path(workspace_root or trace.workspace_cwd).resolve())
        self.exec_policy: ExecPolicy = exec_policy
        self.enable_host_disk_fallback = (
            (exec_policy == "optimistic") if enable_host_disk_fallback is None else enable_host_disk_fallback
        )
        self.enable_partial_completion = (
            (exec_policy == "optimistic") if enable_partial_completion is None else enable_partial_completion
        )
        self.allow_sandbox_exec = allow_sandbox_exec
        self.broad_sandbox_exec = (
            (exec_policy == "optimistic") if broad_sandbox_exec is None else broad_sandbox_exec
        )
        self.allow_network = bool(allow_network)
        self.allow_fuzzy_cache = (
            (exec_policy == "optimistic") if allow_fuzzy_cache is None else allow_fuzzy_cache
        )
        self.sandbox_timeout_sec = sandbox_timeout_sec
        self.fault_synthesizer = fault_synthesizer
        self.external_handler = external_handler

        self.git_pins: Dict[str, GitRepoPin] = {}
        self.git_backing: Optional[GitBacking] = None
        if enable_git_backing:
            self.git_pins = reverse_engineer_git_pins(self.trace, self.branch_at_turn, self.workspace_root)
            self.git_backing = GitBacking(self.workspace_root, self.git_pins)

        eff_repro: Union[ReproLevel, ReproConfig] = repro
        if self.allow_network:
            if isinstance(repro, str):
                eff_repro = ReproConfig(level=repro, isolate_network=False)
            elif repro.isolate_network is None:
                eff_repro = replace(repro, isolate_network=False)
        self.repro: ResolvedRepro = resolve_repro_config(
            eff_repro,
            trace=self.trace,
            branch_at_turn=self.branch_at_turn,
            git_pins=self.git_pins,
        )

        self.base_vfs: BaseVFS = build_base_vfs(
            self.trace,
            self.branch_at_turn,
            workspace_root=self.workspace_root,
            git_backing=self.git_backing,
            enable_time_travel_bwd=enable_time_travel_bwd,
            enable_host_disk_fallback=self.enable_host_disk_fallback,
            enable_partial_completion=self.enable_partial_completion,
        )
        self._branch_counter = 0

    def prompt_context(self) -> List[Dict[str, Any]]:
        """Return the model's exact compacted prompt items immediately prior to `branch_at_turn`."""
        if self.branch_at_turn >= len(self.trace.tool_turns):
            return []
        return self.trace.active_context_items_before(self.branch_at_turn)

    def fork_branch(self, branch_id: Optional[str] = None) -> ReplayBranchHandle:
        """Spawn a fresh, isolated lazy CoW branch at `branch_at_turn` in O(1) time."""
        self._branch_counter += 1
        bid = branch_id or f"branch_{self._branch_counter}"
        cow = CoWBranch(self.base_vfs)
        interceptor = PartialObservationInterceptor(
            cow,
            exec_policy=self.exec_policy,
            repro=self.repro,
            allow_sandbox_exec=self.allow_sandbox_exec,
            broad_sandbox_exec=self.broad_sandbox_exec,
            allow_network=self.allow_network,
            allow_fuzzy_cache=self.allow_fuzzy_cache,
            sandbox_timeout_sec=self.sandbox_timeout_sec,
            fault_synthesizer=self.fault_synthesizer,
            external_handler=self.external_handler,
        )
        return ReplayBranchHandle(branch_id=bid, branch=cow, interceptor=interceptor, replay=self)
