"""In-branch Coldstart Compaction manager for Partial Observation Replay.

Drives `pythia.interaction.compaction.ColdstartCompactor` against an isolated temp directory
without ever touching the host `.interaction/` directory, lazily materializing the branch's
`.interaction/replay_<id>.jsonl` and `.summary.md` into `CoWBranch.overlay` only once compaction
actually fires.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, Optional, Sequence, Tuple

from ..compaction import ColdstartCompactor, CompactionError, CompactionLog, NothingToCompact
from ..context import InteractionContext
from ..environment import ToolSpec
from ..save import public_log_lines, save_interaction_save
from .interceptor import ReplayBranchHandle

_ICRON_COMPACT_RE = re.compile(r"^\s*compact\s*\((.*)\)\s*$", re.DOTALL)


def parse_icron_compact_focus(arguments: Dict[str, Any]) -> Optional[Tuple[bool, Optional[str]]]:
    """Detect an `icron(call='compact(...)')` invocation and extract its optional focus expression."""
    call_s = str(arguments.get("call") or "").strip()
    m = _ICRON_COMPACT_RE.match(call_s)
    if not m:
        return None
    arg_s = m.group(1).strip()
    return True, (arg_s if arg_s else None)


class BranchColdstartManager:
    """Manages an isolated save log + summary for live `ColdstartCompactor` during replay."""

    def __init__(self, branch_id: str, temp_root: Path) -> None:
        self.temp_root = temp_root
        self.rel_log = f".interaction/replay_{branch_id}.jsonl"
        self.rel_summary = f".interaction/replay_{branch_id}.summary.md"
        self.log_path = temp_root / self.rel_log
        self.full_log_path = temp_root / f".interaction/replay_{branch_id}._private/context.jsonl"
        self.summary_path = temp_root / self.rel_summary
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.full_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.comp_log = CompactionLog(path=self.log_path, cwd=temp_root, source=self.full_log_path)
        self.compactor = ColdstartCompactor(self.comp_log)
        self.compactions = 0
        self.materialized = False

    def sync_to_branch(self, ctx: InteractionContext, handle: ReplayBranchHandle) -> None:
        save_interaction_save(self.full_log_path, ctx)
        raw = self.full_log_path.read_bytes()
        self.log_path.write_bytes(b"".join(public_log_lines(raw)))
        if self.materialized:
            txt = self.log_path.read_text(encoding="utf-8", errors="replace")
            handle.branch.write_complete_lines(self.rel_log, txt.splitlines())
        st = handle.branch.overlay.get(self.rel_summary)
        if st is not None and st.kind == "complete":
            self.summary_path.parent.mkdir(parents=True, exist_ok=True)
            self.summary_path.write_text(st.to_text(), encoding="utf-8")

    def compact(
        self,
        ctx: InteractionContext,
        tools: Sequence[ToolSpec],
        handle: ReplayBranchHandle,
        *,
        instructions: Optional[str] = None,
    ) -> bool:
        self.sync_to_branch(ctx, handle)
        try:
            res = self.compactor.compact(ctx, tools=tuple(tools), instructions=instructions)
        except (NothingToCompact, CompactionError):
            return False
        ctx.extend(res.items)
        self.compactions += 1
        self.materialized = True
        if self.summary_path.is_file():
            s_txt = self.summary_path.read_text(encoding="utf-8", errors="replace")
            handle.branch.write_complete_lines(self.rel_summary, s_txt.splitlines())
        self.sync_to_branch(ctx, handle)
        return True
