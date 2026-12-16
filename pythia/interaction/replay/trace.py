"""Parser for Pythia interaction JSONL traces (both public `.interaction/<name>.jsonl` and `._private/context.jsonl`).

Separates the **physical tool timeline** (all `tool_call`/`tool_result` pairs from lines `1..N`,
needed to reconstruct filesystem & git state across compaction boundaries) from the **active prompt
context** (starting at the latest `context_prefix` before any chosen branch turn `k`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
import uuid

from ..context import InteractionContext
from ..environment import ToolSpec
from ..items import (
    Init,
    Instructions,
    InteractionItem,
    Message,
    ToolCall,
    ToolResult,
    Tools,
    UserInteractionBoundary,
)


_ENVELOPE_RE = re.compile(
    r"^Chunk ID:\s*(?P<chunk>\d+)\n"
    r"Wall time:\s*(?P<wall>[0-9.]+)\s*seconds\n"
    r"(?:Process exited with code (?P<exit>-?\d+)|Process running with session ID (?P<sid>\d+))\n"
    r"(?:Original token count:\s*\d+\n)?"
    r"Output:\n?(?P<body>.*)$",
    re.DOTALL,
)

DEFAULT_REPLAY_INSTRUCTIONS = (
    "You are a software engineering assistant working in a local repository. "
    "Use the provided tools (`exec_command`, `write_stdin`, `apply_patch`, `update_plan`, `icron`) "
    "to inspect files, make edits, and verify with tests."
)


@dataclass
class ParsedToolOutput:
    raw: str
    body: str
    exit_code: Optional[int] = None
    session_id: Optional[int] = None
    chunk_id: Optional[int] = None
    wall_sec: Optional[float] = None
    success: bool = True


def parse_tool_output_envelope(output: str, *, success: bool = True) -> ParsedToolOutput:
    m = _ENVELOPE_RE.match(output or "")
    if not m:
        return ParsedToolOutput(
            raw=output or "",
            body=output or "",
            exit_code=(0 if success else 1),
            success=success,
        )
    ec = int(m.group("exit")) if m.group("exit") is not None else None
    sid = int(m.group("sid")) if m.group("sid") is not None else None
    return ParsedToolOutput(
        raw=output,
        body=m.group("body"),
        exit_code=ec,
        session_id=sid,
        chunk_id=int(m.group("chunk")),
        wall_sec=float(m.group("wall")),
        success=success and (ec is None or ec == 0),
    )


def format_exec_envelope(
    body: str,
    *,
    exit_code: int = 0,
    chunk_id: int = 1,
    wall_sec: float = 0.002,
) -> str:
    """Format a synthetic `exec_command` output in Pythia's exact `CommandRuntime` tool_result envelope."""
    est_toks = max(1, len(body) // 4)
    return (
        f"Chunk ID: {chunk_id}\n"
        f"Wall time: {wall_sec:.4f} seconds\n"
        f"Process exited with code {exit_code}\n"
        f"Original token count: {est_toks}\n"
        f"Output:\n{body}"
    )


@dataclass
class ToolTurn:
    turn_idx: int               # 0-based index among all tool calls in this trace
    line_no: int                # 1-based JSONL line of tool_call
    result_line_no: Optional[int]
    call_id: str
    name: str
    arguments: Dict[str, Any]
    output: ParsedToolOutput
    timestamp: Optional[str] = None
    result_timestamp: Optional[str] = None
    compaction_epoch: int = 0   # increments after each `context_prefix`


@dataclass
class ParsedTrace:
    path: Path
    total_lines: int
    workspace_cwd: str
    tool_turns: List[ToolTurn] = field(default_factory=list)
    compaction_lines: List[int] = field(default_factory=list)
    raw_items: List[Tuple[int, Dict[str, Any]]] = field(default_factory=list)

    def active_context_items_before(self, turn_idx: int) -> List[Dict[str, Any]]:
        """Return the model's active prompt items right before `tool_turns[turn_idx]`, starting at
        the latest `context_prefix` (matching exact compacted prompt context)."""
        if not self.tool_turns:
            return []
        target_line = (
            self.tool_turns[turn_idx].line_no
            if 0 <= turn_idx < len(self.tool_turns)
            else self.total_lines + 1
        )
        start_line = 1
        for cl in self.compaction_lines:
            if cl < target_line:
                start_line = cl
        out: List[Dict[str, Any]] = []
        for ln, it in self.raw_items:
            if ln < start_line or ln >= target_line:
                continue
            t = it.get("type")
            if t == "context_prefix":
                out.extend(it.get("prefix_items", []))
            elif t in ("instructions", "message", "tool_call", "tool_result"):
                out.append(it)
        return out


def parse_interaction_trace(
    path: Union[str, Path],
    *,
    default_cwd: str = "",
    keep_raw_items: bool = True,
) -> ParsedTrace:
    """Parse a Pythia JSONL interaction log (public or `._private/context.jsonl`) into paired `ToolTurn`s."""
    p = Path(path)
    raw_items: List[Tuple[int, Dict[str, Any]]] = []
    compaction_lines: List[int] = []
    pending_calls: Dict[str, ToolTurn] = {}
    tool_turns: List[ToolTurn] = []
    comp_epoch = 0
    detected_cwd = default_cwd
    last_ts: Optional[str] = None

    with open(p, "r", encoding="utf-8", errors="replace") as f:
        total_lines = 0
        for line_no, raw_line in enumerate(f, 1):
            total_lines = line_no
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                it = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if not isinstance(it, dict):
                continue
            if keep_raw_items:
                raw_items.append((line_no, it))
            t = it.get("type")
            if "timestamp" in it and isinstance(it["timestamp"], str):
                last_ts = it["timestamp"]
            elif "created_at" in it and isinstance(it["created_at"], str):
                last_ts = it["created_at"]

            if t == "init":
                if not detected_cwd:
                    detected_cwd = str(it.get("cwd") or it.get("workdir") or "")
            elif t == "context_prefix":
                comp_epoch += 1
                compaction_lines.append(line_no)
            elif t == "tool_call":
                cid = str(it.get("call_id", f"line_{line_no}"))
                try:
                    args = json.loads(it.get("arguments_json") or "{}")
                    if not isinstance(args, dict):
                        args = {"_raw": args}
                except json.JSONDecodeError:
                    args = {"_raw": it.get("arguments_json", "")}
                turn = ToolTurn(
                    turn_idx=len(tool_turns),
                    line_no=line_no,
                    result_line_no=None,
                    call_id=cid,
                    name=str(it.get("name", "")),
                    arguments=args,
                    output=ParsedToolOutput(raw="", body=""),
                    timestamp=last_ts,
                    compaction_epoch=comp_epoch,
                )
                tool_turns.append(turn)
                pending_calls[cid] = turn
            elif t == "tool_result":
                cid = str(it.get("call_id", ""))
                turn = pending_calls.pop(cid, None)
                if turn is not None:
                    out_str = str(it.get("output", ""))
                    succ = bool(it.get("success", True))
                    turn.result_line_no = line_no
                    res_ts = it.get("timestamp")
                    if isinstance(res_ts, str):
                        turn.result_timestamp = res_ts
                    turn.output = parse_tool_output_envelope(out_str, success=succ)
                    if not detected_cwd and turn.name == "exec_command":
                        cmd = str(turn.arguments.get("cmd", ""))
                        if re.match(r"^\s*pwd\b", cmd):
                            first_line = turn.output.body.splitlines()[0].strip() if turn.output.body else ""
                            if first_line.startswith("/"):
                                detected_cwd = first_line

    return ParsedTrace(
        path=p,
        total_lines=total_lines,
        workspace_cwd=detected_cwd or str(Path.cwd()),
        tool_turns=tool_turns,
        compaction_lines=compaction_lines,
        raw_items=raw_items,
    )


def _redact_json_args(raw_json: str, redact: Callable[[str], str]) -> str:
    try:
        obj = json.loads(raw_json)
    except Exception:
        return redact(raw_json)

    def _walk(x: Any) -> Any:
        if isinstance(x, str):
            return redact(x)
        if isinstance(x, list):
            return [_walk(v) for v in x]
        if isinstance(x, dict):
            return {k: _walk(v) for k, v in x.items()}
        return x

    return json.dumps(_walk(obj))


def build_replay_context(
    raw_items: Sequence[Dict[str, Any]],
    *,
    model_name: str,
    tool_specs: Sequence[ToolSpec],
    instructions: Optional[str] = None,
    redact: Optional[Callable[[str], str]] = None,
    allowed_tool_names: Optional[Set[str]] = None,
    continuation_prompt: str = "Please continue and verify your changes.",
) -> Optional[InteractionContext]:
    """Convert a trace's active prompt items into a valid `pythia.interaction.InteractionContext`.

    - Preserves full prefix length (no artificial replay-side context truncation).
    - Pairs every `tool_call` with its `tool_result` and drops orphaned calls cleanly.
    - Applies optional `redact` callback to all message text, tool arguments, and tool outputs.
    - Follows the regular CLI flow for instructions: adds `Instructions(...)` only when
      explicitly supplied by the caller or already present in the trace's active context.
    """
    red: Callable[[str], str] = redact if redact is not None else (lambda s: s)
    allowed = allowed_tool_names or {s.name for s in tool_specs}

    kept: List[Dict[str, Any]] = []
    pending_calls: Dict[str, Dict[str, Any]] = {}
    trace_instructions: Optional[str] = None
    for it in raw_items:
        t = it.get("type")
        if t == "instructions":
            if isinstance(it.get("text"), str):
                trace_instructions = red(it["text"])
        elif t == "message":
            role = it.get("role")
            if role not in ("user", "assistant"):
                continue
            content = it.get("content", "")
            if isinstance(content, list):
                txt = "\n".join(
                    str(p.get("text", "")) for p in content if isinstance(p, dict) and "text" in p
                )
            else:
                txt = str(content)
            if not txt.strip():
                continue
            if role == "user" and pending_calls:
                kept = [x for x in kept if not (x.get("type") == "tool_call" and x.get("call_id") in pending_calls)]
                pending_calls.clear()
            kept.append({"type": "message", "role": role, "content": red(txt)})
        elif t == "tool_call":
            name = str(it.get("name", ""))
            cid = str(it.get("call_id", ""))
            if not cid or name not in allowed:
                continue
            rec = {
                "type": "tool_call",
                "name": name,
                "call_id": cid,
                "arguments_json": _redact_json_args(str(it.get("arguments_json") or "{}"), red),
            }
            kept.append(rec)
            pending_calls[cid] = rec
        elif t == "tool_result":
            cid = str(it.get("call_id", ""))
            if cid not in pending_calls:
                continue
            out = red(str(it.get("output", "")))
            kept.append({"type": "tool_result", "call_id": cid, "output": out, "success": bool(it.get("success", True))})
            pending_calls.pop(cid, None)

    if pending_calls:
        kept = [x for x in kept if not (x.get("type") == "tool_call" and x.get("call_id") in pending_calls)]
        pending_calls.clear()

    user_starts = [i for i, x in enumerate(kept) if x.get("type") == "message" and x.get("role") == "user"]
    if not user_starts:
        return None
    sliced = kept[user_starts[0] :]
    if not sliced or (sliced[-1].get("type") == "message" and sliced[-1].get("role") == "assistant"):
        sliced.append({"type": "message", "role": "user", "content": continuation_prompt})

    effective_instructions = instructions if instructions is not None else trace_instructions
    ctx_items: List[InteractionItem] = [
        Init(prefix_id=f"por-{uuid.uuid4().hex[:12]}", model=model_name),
    ]
    if effective_instructions is not None:
        ctx_items.append(Instructions(effective_instructions))
    ctx_items.append(Tools(specs=tuple(tool_specs)))
    for x in sliced:
        t = x["type"]
        if t == "message":
            ctx_items.append(Message(role=x["role"], content=x["content"]))
            if x["role"] == "user":
                ctx_items.append(UserInteractionBoundary())
        elif t == "tool_call":
            ctx_items.append(ToolCall(name=x["name"], call_id=x["call_id"], arguments_json=x["arguments_json"]))
        elif t == "tool_result":
            ctx_items.append(ToolResult(call_id=x["call_id"], output=x["output"], success=x["success"]))

    return InteractionContext(ctx_items)
