"""First-class `ReplayEnvironment(Environment)` mirroring `DefaultEnvironment` for Partial Observation Replay."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import List, Optional, Tuple

from ..default_environment import DefaultEnvironment
from ..environment import Environment, Tool, ToolOutcome, ToolSpec
from ..local_tools import PlanState, PlanStore, create_update_plan_tool
from ..loop import icron as _pythia_icron
from ..toolsets import TOOLSETS, parse_toolset
from .coldstart import parse_icron_compact_focus
from .interceptor import ExecutionStatus, ReplayBranchHandle, ToolExecResult


def canonical_replay_tool_specs(
    workspace_root: str = ".",
    *,
    include_icron: bool = True,
    toolset: Optional[str] = None,
) -> Tuple[ToolSpec, ...]:
    """Return Pythia's canonical local ToolSpecs (+ `icron`) so replay schemas match live sessions verbatim."""
    if toolset is not None:
        resolved = TOOLSETS[parse_toolset(toolset)]
        include_local = resolved.local_tools
        include_icron = resolved.icron
    else:
        include_local = True
    specs: List[ToolSpec] = []
    if include_local:
        with DefaultEnvironment(cwd=workspace_root or ".") as tmp_env:
            specs.extend(tmp_env.tool_specs)
    if include_icron and all(s.name != "icron" for s in specs):
        specs.append(
            ToolSpec(
                name="icron",
                description=_pythia_icron._description(_pythia_icron.IcronLimits(), ()),
                parameters=_pythia_icron._PARAMETERS,
            )
        )
    return tuple(specs)


class ReplayEnvironment(Environment):
    """Pythia `Environment` backed by a `ReplayBranchHandle` (lazy CoW partial-observation branch).

    Mirrors `DefaultEnvironment`: exposes Pythia's canonical `exec_command`, `write_stdin`,
    `apply_patch`, `update_plan` (backed by `PlanStore`), and `icron` tools, supports context
    management, tracks full `ToolExecResult` telemetry in `exec_log`, and routes `icron compact()`
    calls to an optional `on_compact_request(focus)` callback.
    """

    def __init__(
        self,
        handle: ReplayBranchHandle,
        *,
        enable_icron: bool = True,
        toolset: Optional[str] = None,
        on_plan_update: Optional[Callable[[PlanState], None]] = None,
        on_compact_request: Optional[Callable[[Optional[str]], None]] = None,
        redact_output: Optional[Callable[[str], str]] = None,
        extra_tools: Iterable[Tool] = (),
    ) -> None:
        self._handle = handle
        self._plan_store = PlanStore(on_update=on_plan_update)
        self._on_compact_request = on_compact_request
        self._redact = redact_output
        self._exec_log: List[ToolExecResult] = []
        self._closed = False

        ws = handle.replay.workspace_root if handle.replay is not None else (handle.branch.base.workspace_root or ".")
        specs = canonical_replay_tool_specs(ws, include_icron=enable_icron, toolset=toolset)
        plan_tool = create_update_plan_tool(self._plan_store)

        def _make_handler(name: str):
            if name == "update_plan":
                def _plan_handler(arguments: Mapping[str, object], *, timeout_seconds: Optional[float] = None) -> ToolOutcome:
                    outcome = plan_tool.handler(arguments, timeout_seconds=timeout_seconds)
                    res = handle.step("update_plan", dict(arguments))
                    self._exec_log.append(res)
                    return outcome

                return _plan_handler

            def _handler(arguments: Mapping[str, object], *, timeout_seconds: Optional[float] = None) -> ToolOutcome:
                del timeout_seconds
                args_dict = dict(arguments)
                if name == "icron" and self._on_compact_request is not None:
                    parsed = parse_icron_compact_focus(args_dict)
                    if parsed is not None:
                        _, focus = parsed
                        self._on_compact_request(focus)
                        res = ToolExecResult(
                            tool_name="icron",
                            status=ExecutionStatus.OK,
                            output="Compaction scheduled once this tool batch is saved.",
                            success=True,
                            exit_code=0,
                            provenance="coldstart_compact",
                        )
                        self._exec_log.append(res)
                        return ToolOutcome(output=res.output, success=True)
                res = handle.step(name, args_dict)
                self._exec_log.append(res)
                out = self._redact(res.output) if self._redact is not None else res.output
                if name == "exec_command":
                    req_toks = args_dict.get("max_output_tokens")
                    if isinstance(req_toks, (int, float)) and req_toks > 0:
                        char_budget = max(4_000, int(req_toks) * 4)
                        if len(out) > char_budget:
                            head_n = int(char_budget * 0.85)
                            tail_n = max(500, char_budget - head_n)
                            out = out[:head_n] + "\n...[truncated]...\n" + out[-tail_n:]
                return ToolOutcome(output=out, success=res.success)

            return _handler

        tools = [Tool(spec=s, handler=_make_handler(s.name)) for s in specs]
        super().__init__(tools=(*tools, *tuple(extra_tools)))

    @property
    def handle(self) -> ReplayBranchHandle:
        return self._handle

    @property
    def exec_log(self) -> List[ToolExecResult]:
        return self._exec_log

    @property
    def latest_plan(self) -> Optional[PlanState]:
        return self._plan_store.latest

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "ReplayEnvironment":
        if self._closed:
            raise RuntimeError("replay environment is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self.close()


def make_pythia_environment(handle: ReplayBranchHandle, **kwargs) -> ReplayEnvironment:
    """Compatibility helper wrapping `handle` in a `ReplayEnvironment`."""
    return ReplayEnvironment(handle, **kwargs)
