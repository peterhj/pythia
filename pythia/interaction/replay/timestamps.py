"""Timestamp inference & causal-bias evaluation for Partial Observation Replay.

Reconstructs wall-clock timestamps for untimed (or partially timed) Pythia interaction traces
using:
- Heuristic (1): a user message arrives immediately before the first model sample starts
  (`t_user = t_sample0_end - sample0.elapsed_seconds`).
- Heuristic (2): tool calls emitted by a sample arrive at `t_sample_end`, and sequential tool
  execution starts immediately after `t_sample_end` (`t_tool_result_1 = t_sample_end + wall_1`,
  `t_tool_result_m = t_tool_result_{m-1} + wall_m`).
- Active durations (`sample_metadata.elapsed_seconds`, `compaction_metadata.elapsed_seconds`,
  `turn_summary.elapsed_seconds`, and `Wall time: ... seconds` in tool result envelopes).
- Strict live wall-clock anchors (native item `"timestamp"`, local `git commit` committer time
  `%ct`, top-level `date` output, `icron jobs()` current time, live HTTP `Date:` headers, and
  retrospective-only trace file `mtime`).

Supports both strict prefix-only ``mode="causal"`` inference (zero future leakage) and two-sided
``mode="retrospective"`` inference (interval bounds ``[t_lo, t_hi]`` + slack interpolation), plus
``evaluate_timestamp_inference`` to compare inferred timestamps against ground-truth recorded
timestamps and quantify signed causal bias by event class and provenance regime.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from .trace import ParsedTrace, parse_tool_output_envelope

InferenceMode = Literal["retrospective", "causal"]
TimeProvenance = Literal[
    "recorded",
    "anchor",
    "within_turn_propagated",
    "bracketed_interp",
    "forward_causal",
    "backward_only",
    "unanchored",
]

_COMMIT_OUT_RE = re.compile(r"^\[[^\]]+\s+(?:\(root-commit\)\s+)?([0-9a-f]{7,40})\]", re.MULTILINE)
_DATE_CMD_RE = re.compile(r"(?:^|[;&\n]\s*)(?:TZ=\S+\s+)?date(?:\s+[^|;&\n]*)?(?:$|[;&\n])")
_HTTP_DATE_RE = re.compile(
    r"^[Dd]ate:\s*((?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+\d{2}\s+[A-Z][a-z]{2}\s+\d{4}\s+\d{2}:\d{2}:\d{2}\s+(?:GMT|UTC))$",
    re.MULTILINE,
)
_ISO_TS_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2}(?:\.\d+)?)(Z|[+-]\d{2}:?\d{2})?\b"
)
_UNIX_DATE_RE = re.compile(
    r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+"
    r"\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+(?:UTC|GMT|[+-]\d{4})\s+\d{4}\b"
)
_REMOTE_PREFIX_RE = re.compile(r"^\s*(?:set\s+-[a-z]+\s*;?\s*)*(?:timeout\s+\S+\s+)?(?:ssh|scp|rsync)\b", re.MULTILINE)
_ICRON_NOW_RE = re.compile(r"\bnow[=:\s]+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2}))")

_SAMPLE_ITEM_TYPES = frozenset(
    {
        "reasoning",
        "nil",
        "tool_call",
        "model_tool_call",
        "model_tool_result",
        "sample_metadata",
        "model_sample_boundary",
        "opaque_compaction",
    }
)

_ANCHOR_PRIORITY = {
    "recorded": 0,
    "seed": 0,
    "git_commit": 1,
    "icron_jobs": 1,
    "date_cmd": 2,
    "http_date": 2,
    "file_mtime": 5,
}


def format_epoch_utc(epoch: float) -> str:
    """Format a UTC epoch float as canonical ISO 8601 with microseconds and ``Z``."""
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_iso_epoch(text: str) -> Optional[float]:
    """Parse an ISO-8601 / RFC-3339 timestamp string to UTC epoch seconds."""
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _parse_date_output_epoch(text: str) -> Optional[float]:
    if not text:
        return None
    for line in reversed(text.strip().splitlines()):
        s = line.strip()
        if not s:
            continue
        ep = parse_iso_epoch(s)
        if ep is not None:
            return ep
        m_iso = _ISO_TS_RE.search(s)
        if m_iso:
            tz = m_iso.group(3) or "Z"
            ep = parse_iso_epoch(f"{m_iso.group(1)}T{m_iso.group(2)}{tz}")
            if ep is not None:
                return ep
        m_unix = _UNIX_DATE_RE.search(s)
        if m_unix:
            raw = m_unix.group(0)
            for fmt in ("%a %b %d %H:%M:%S UTC %Y", "%a %b %d %H:%M:%S GMT %Y", "%a %b %d %H:%M:%S %z %Y"):
                try:
                    dt = datetime.strptime(raw, fmt)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return dt.timestamp()
                except ValueError:
                    continue
    return None


@dataclass(frozen=True)
class TimeAnchor:
    line_no: int
    epoch: float
    source: str
    lo_slack: float = 0.0
    hi_slack: float = 0.0
    upper_only: bool = False


@dataclass(frozen=True)
class InferredItemTime:
    line_no: int
    item_type: str
    event_kind: str
    turn_idx: int
    t_est: Optional[float]
    t_lo: Optional[float]
    t_hi: Optional[float]
    provenance: TimeProvenance

    @property
    def iso_est(self) -> Optional[str]:
        return format_epoch_utc(self.t_est) if self.t_est is not None else None

    @property
    def interval_width(self) -> Optional[float]:
        if self.t_lo is None or self.t_hi is None:
            return None
        return max(0.0, self.t_hi - self.t_lo)


@dataclass
class TimelineInference:
    mode: InferenceMode
    cutoff_line: Optional[int]
    items: List[InferredItemTime]
    by_line: Dict[int, InferredItemTime]
    anchors: List[TimeAnchor]
    rejected_anchors: List[Tuple[TimeAnchor, str]] = field(default_factory=list)
    anomalies: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def at_line(self, line_no: int) -> Optional[InferredItemTime]:
        if line_no in self.by_line:
            return self.by_line[line_no]
        best: Optional[InferredItemTime] = None
        for rec in self.items:
            if rec.line_no <= line_no:
                best = rec
            else:
                break
        return best

    def at_tool_turn(self, trace: ParsedTrace, branch_at_turn: int) -> Optional[InferredItemTime]:
        if not self.items:
            return None
        if 0 <= branch_at_turn < len(trace.tool_turns):
            target = trace.tool_turns[branch_at_turn].line_no
            return self.at_line(target)
        return self.items[-1]


@dataclass
class BucketErrorStats:
    count: int = 0
    estimated: int = 0
    signed_bias_mean: Optional[float] = None
    signed_bias_median: Optional[float] = None
    mae: Optional[float] = None
    p95_abs_err: Optional[float] = None
    max_abs_err: Optional[float] = None
    interval_checked: int = 0
    interval_coverage: Optional[float] = None
    median_interval_width: Optional[float] = None
    non_overshoot_rate: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "estimated": self.estimated,
            "signed_bias_mean": self.signed_bias_mean,
            "signed_bias_median": self.signed_bias_median,
            "mae": self.mae,
            "p95_abs_err": self.p95_abs_err,
            "max_abs_err": self.max_abs_err,
            "interval_checked": self.interval_checked,
            "interval_coverage": self.interval_coverage,
            "median_interval_width": self.median_interval_width,
            "non_overshoot_rate": self.non_overshoot_rate,
        }


@dataclass
class TimestampEvalReport:
    mode: InferenceMode
    total_recorded: int
    anchors_used: int
    overall: BucketErrorStats
    by_event_kind: Dict[str, BucketErrorStats]
    by_provenance: Dict[str, BucketErrorStats]

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "total_recorded": self.total_recorded,
            "anchors_used": self.anchors_used,
            "overall": self.overall.to_dict(),
            "by_event_kind": {k: v.to_dict() for k, v in self.by_event_kind.items()},
            "by_provenance": {k: v.to_dict() for k, v in self.by_provenance.items()},
        }


def _classify_event_kind(item: Dict[str, Any]) -> str:
    tp = str(item.get("type") or "")
    if tp == "message":
        role = str(item.get("role") or "")
        if role == "user":
            return "user_message"
        if role == "assistant":
            return "sample_end"
        return "other"
    if tp == "user_interaction_boundary":
        return "user_message"
    if tp == "tool_call":
        return "tool_call"
    if tp == "tool_result":
        return "tool_result"
    if tp in ("sample_metadata", "model_sample_boundary", "reasoning", "nil"):
        return "sample_end"
    if tp in ("compaction_metadata", "context_prefix"):
        return "compaction"
    if tp == "turn_summary":
        return "turn_summary"
    return "other"


def _is_sample_item(item: Dict[str, Any]) -> bool:
    tp = str(item.get("type") or "")
    if tp in _SAMPLE_ITEM_TYPES:
        return True
    return tp == "message" and item.get("role") == "assistant"


def _git_committer_epoch(repo_dir: Path, sha: str) -> Optional[float]:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "show", "-s", "--format=%ct", sha],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip().isdigit():
            return float(int(res.stdout.strip()))
    except Exception:
        pass
    return None


def _ordered_repos_for_cmd(repo_list: Sequence[Path], cmd: str) -> List[Path]:
    """Try repos whose directory name appears in `cmd` first to avoid scanning dozens of unrelated repos."""
    matched: List[Path] = []
    rest: List[Path] = []
    for r in repo_list:
        (matched if r.name and r.name in cmd else rest).append(r)
    return matched + rest


def extract_live_anchors(
    raw_items: Sequence[Tuple[int, Dict[str, Any]]],
    *,
    git_repo_roots: Optional[Sequence[Path]] = None,
    use_recorded: bool = True,
    trace_path: Optional[Path] = None,
    use_file_mtime: bool = False,
    extra_anchors: Optional[Sequence[TimeAnchor]] = None,
) -> List[TimeAnchor]:
    """Extract strictly live wall-clock anchors from trace lines (ignoring historical dates in file reads)."""
    anchors: List[TimeAnchor] = []
    if extra_anchors:
        anchors.extend(extra_anchors)

    pending_calls: Dict[str, Tuple[int, str, Dict[str, Any]]] = {}
    repo_list = [Path(p) for p in (git_repo_roots or ()) if Path(p).is_dir()]
    git_ct_cache: Dict[Tuple[Path, str], Optional[float]] = {}

    for line_no, it in raw_items:
        tp = str(it.get("type") or "")
        if use_recorded:
            ts_raw = it.get("timestamp")
            if not isinstance(ts_raw, str):
                ts_raw = it.get("created_at")
            if isinstance(ts_raw, str):
                ep = parse_iso_epoch(ts_raw)
                if ep is not None:
                    anchors.append(TimeAnchor(line_no=line_no, epoch=ep, source="recorded"))

        if tp == "tool_call":
            cid = str(it.get("call_id") or "")
            name = str(it.get("name") or "")
            try:
                args = json.loads(it.get("arguments_json") or "{}")
                if not isinstance(args, dict):
                    args = {}
            except json.JSONDecodeError:
                args = {}
            if cid:
                pending_calls[cid] = (line_no, name, args)
        elif tp == "tool_result":
            cid = str(it.get("call_id") or "")
            call_info = pending_calls.pop(cid, None)
            if call_info is None:
                continue
            _, name, args = call_info
            out_raw = str(it.get("output") or "")
            parsed_out = parse_tool_output_envelope(out_raw, success=bool(it.get("success", True)))
            wall = float(parsed_out.wall_sec) if parsed_out.wall_sec is not None else 0.0
            body = parsed_out.body

            if name == "exec_command":
                cmd = str(args.get("cmd") or "")
                is_remote = bool(_REMOTE_PREFIX_RE.search(cmd))

                # 1. Local `git commit` creation -> exact committer epoch `%ct`.
                if not is_remote and "git" in cmd and "commit" in cmd and repo_list:
                    for m in _COMMIT_OUT_RE.finditer(body):
                        sha = m.group(1)
                        for rdir in _ordered_repos_for_cmd(repo_list, cmd):
                            key = (rdir, sha)
                            if key not in git_ct_cache:
                                git_ct_cache[key] = _git_committer_epoch(rdir, sha)
                            ct = git_ct_cache[key]
                            if ct is not None:
                                anchors.append(
                                    TimeAnchor(
                                        line_no=line_no,
                                        epoch=ct,
                                        source="git_commit",
                                        lo_slack=0.0,
                                        hi_slack=max(1.0, wall),
                                    )
                                )
                                break

                # 2. Direct top-level `date` command output (not `grep date` or `cat`).
                if not is_remote and parsed_out.success and _DATE_CMD_RE.search(cmd):
                    ep = _parse_date_output_epoch(body)
                    if ep is not None:
                        anchors.append(
                            TimeAnchor(
                                line_no=line_no,
                                epoch=ep,
                                source="date_cmd",
                                lo_slack=0.0,
                                hi_slack=max(1.0, wall),
                            )
                        )

                # 3. Live HTTP `Date:` response header from `curl -i/-I/-v`.
                if "curl" in cmd and re.search(r"(?:^|\s)-(?:[A-Za-z]*[iIv]|-include|-head)\b", cmd):
                    m_http = _HTTP_DATE_RE.search(body)
                    if m_http:
                        try:
                            dt = parsedate_to_datetime(m_http.group(1))
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=timezone.utc)
                            anchors.append(
                                TimeAnchor(
                                    line_no=line_no,
                                    epoch=dt.timestamp(),
                                    source="http_date",
                                    lo_slack=0.0,
                                    hi_slack=max(1.0, wall),
                                )
                            )
                        except Exception:
                            pass
            elif name == "icron":
                call_str = str(args.get("call") or "")
                if "jobs" in call_str or "now" in call_str:
                    m_now = _ICRON_NOW_RE.search(body)
                    if m_now:
                        ep = parse_iso_epoch(m_now.group(1))
                        if ep is not None:
                            anchors.append(
                                TimeAnchor(
                                    line_no=line_no,
                                    epoch=ep,
                                    source="icron_jobs",
                                    lo_slack=0.0,
                                    hi_slack=1.0,
                                )
                            )

    if use_file_mtime and raw_items and trace_path is not None:
        try:
            if Path(trace_path).is_file():
                mt = os.path.getmtime(trace_path)
                anchors.append(
                    TimeAnchor(
                        line_no=raw_items[-1][0],
                        epoch=float(mt),
                        source="file_mtime",
                        lo_slack=0.0,
                        hi_slack=1.0,
                        upper_only=True,
                    )
                )
        except OSError:
            pass

    anchors.sort(key=lambda a: (a.line_no, _ANCHOR_PRIORITY.get(a.source, 9)))
    return anchors


def _build_edges(
    raw_items: Sequence[Tuple[int, Dict[str, Any]]],
) -> Tuple[List[int], List[float], List[bool], List[str]]:
    """Build per-item turn indices and sequential timing edges `(d_min[i], tight[i])` from `i-1 -> i`."""
    m = len(raw_items)
    if m == 0:
        return [], [], [], []

    sample_start_elapsed: Dict[int, float] = {}
    in_same_sample: List[bool] = [False] * m
    i = 0
    while i < m:
        _, it = raw_items[i]
        if _is_sample_item(it):
            j = i
            elapsed = 0.0
            while j < m and _is_sample_item(raw_items[j][1]):
                tp_j = str(raw_items[j][1].get("type") or "")
                if tp_j == "sample_metadata":
                    val = raw_items[j][1].get("elapsed_seconds")
                    if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
                        elapsed = float(val)
                if j > i:
                    in_same_sample[j] = True
                j += 1
                if tp_j == "model_sample_boundary":
                    break
            sample_start_elapsed[i] = elapsed
            i = j
        else:
            i += 1

    turn_indices: List[int] = [0] * m
    d_min: List[float] = [0.0] * m
    tight: List[bool] = [False] * m
    anomalies: List[str] = []

    cur_turn = 0
    turn_start_idx = 0

    for idx, (line_no, it) in enumerate(raw_items):
        turn_indices[idx] = cur_turn
        tp = str(it.get("type") or "")
        if idx == 0:
            continue
        prev_tp = str(raw_items[idx - 1][1].get("type") or "")

        if in_same_sample[idx]:
            d_min[idx] = 0.0
            tight[idx] = True
        elif idx in sample_start_elapsed:
            # Heuristic (1): user message right before first sample start;
            # subsequent samples right after preceding tool results / compactions.
            d_min[idx] = sample_start_elapsed[idx]
            tight[idx] = prev_tp not in ("error", "model_failure", "turn_summary", "init", "tools", "instructions")
        elif tp == "user_interaction_boundary" and prev_tp == "message":
            d_min[idx] = 0.0
            tight[idx] = True
        elif tp == "tool_result":
            # Heuristic (2): sequential tool execution starts immediately after sample end / prev tool result.
            parsed_out = parse_tool_output_envelope(str(it.get("output") or ""), success=bool(it.get("success", True)))
            if parsed_out.wall_sec is not None and math.isfinite(parsed_out.wall_sec) and parsed_out.wall_sec >= 0:
                d_min[idx] = float(parsed_out.wall_sec)
                tight[idx] = True
            else:
                d_min[idx] = 0.0
                tight[idx] = True
        elif tp == "compaction_metadata":
            val = it.get("elapsed_seconds")
            d_min[idx] = float(val) if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0 else 0.0
            tight[idx] = True
        elif tp == "context_prefix":
            d_min[idx] = 0.0
            tight[idx] = prev_tp not in ("turn_summary",)
        elif tp in ("error", "model_failure"):
            val = it.get("elapsed_seconds")
            d_min[idx] = float(val) if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0 else 0.0
            tight[idx] = False
        elif tp == "turn_summary":
            d_min[idx] = 0.0
            tight[idx] = True
            t_el = it.get("elapsed_seconds")
            if isinstance(t_el, (int, float)) and math.isfinite(t_el) and t_el >= 0:
                active_start = turn_start_idx
                for k in range(turn_start_idx, idx + 1):
                    ktp = str(raw_items[k][1].get("type") or "")
                    if (ktp == "message" and raw_items[k][1].get("role") == "user") or k in sample_start_elapsed:
                        active_start = k
                        break
                sum_active = sum(d_min[k] for k in range(active_start + 1, idx + 1))
                slack = float(t_el) - sum_active
                if slack < -2.0:
                    anomalies.append(
                        f"turn {cur_turn} (line {line_no}): active durations ({sum_active:.1f}s) exceed "
                        f"turn_summary.elapsed_seconds ({t_el:.1f}s); likely interrupted/resumed turn"
                    )
                    for k in range(active_start + 1, idx + 1):
                        if str(raw_items[k - 1][1].get("type") or "") in ("error", "model_failure", "compaction_metadata"):
                            tight[k] = False
            cur_turn += 1
            turn_start_idx = idx + 1
        elif tp == "message" and it.get("role") == "user":
            d_min[idx] = 0.0
            tight[idx] = False
        else:
            d_min[idx] = 0.0
            tight[idx] = prev_tp not in ("turn_summary", "error", "model_failure")

    return turn_indices, d_min, tight, anomalies


def _filter_consistent_anchors(
    anchors: Sequence[TimeAnchor],
    line_to_idx: Dict[int, int],
    prefix_d: Sequence[float],
    *,
    tol_sec: float = 5.0,
) -> Tuple[List[Tuple[int, TimeAnchor]], List[Tuple[TimeAnchor, str]]]:
    """Keep mutually consistent anchors (prioritizing higher-trust sources) and record rejected outliers."""
    by_idx_point: Dict[int, TimeAnchor] = {}
    by_idx_upper: Dict[int, TimeAnchor] = {}
    for a in anchors:
        idx = line_to_idx.get(a.line_no)
        if idx is None:
            continue
        bucket = by_idx_upper if a.upper_only else by_idx_point
        cur = bucket.get(idx)
        if cur is None or _ANCHOR_PRIORITY.get(a.source, 9) < _ANCHOR_PRIORITY.get(cur.source, 9):
            bucket[idx] = a

    accepted_points: List[Tuple[int, TimeAnchor]] = []
    rejected: List[Tuple[TimeAnchor, str]] = []

    for idx in sorted(by_idx_point):
        a = by_idx_point[idx]
        conflict_reason: Optional[str] = None
        if accepted_points:
            prev_idx, prev_a = accepted_points[-1]
            min_dt = prefix_d[idx] - prefix_d[prev_idx]
            if (a.epoch + a.hi_slack) + tol_sec < (prev_a.epoch - prev_a.lo_slack) + min_dt:
                if _ANCHOR_PRIORITY.get(a.source, 9) < _ANCHOR_PRIORITY.get(prev_a.source, 9):
                    rejected.append((prev_a, f"superseded by higher-priority anchor {a.source} at line {a.line_no}"))
                    accepted_points.pop()
                else:
                    conflict_reason = (
                        f"inconsistent with earlier {prev_a.source}@{prev_a.line_no} "
                        f"(dt={a.epoch - prev_a.epoch:.1f}s < min_active={min_dt:.1f}s)"
                    )
        if conflict_reason is not None:
            rejected.append((a, conflict_reason))
        else:
            accepted_points.append((idx, a))

    accepted: List[Tuple[int, TimeAnchor]] = list(accepted_points)
    for idx, u in sorted(by_idx_upper.items()):
        accepted.append((idx, u))
    accepted.sort(key=lambda pair: (pair[0], 1 if pair[1].upper_only else 0))
    return accepted, rejected


def infer_trace_timestamps(
    trace: ParsedTrace,
    *,
    mode: InferenceMode = "retrospective",
    cutoff_line: Optional[int] = None,
    git_repo_roots: Optional[Sequence[Path]] = None,
    use_recorded: bool = True,
    use_file_mtime: bool = True,
    extra_anchors: Optional[Sequence[TimeAnchor]] = None,
) -> TimelineInference:
    """Infer per-item wall-clock timestamps and `[t_lo, t_hi]` bounds for a Pythia trace.

    - ``mode="causal"``: strictly prefix-only up to ``cutoff_line`` (zero future anchors, no file mtime).
    - ``mode="retrospective"``: two-sided forward/backward propagation with inter-turn slack interpolation.
    """
    raw_items = (
        [(ln, it) for ln, it in trace.raw_items if ln <= cutoff_line]
        if cutoff_line is not None
        else list(trace.raw_items)
    )
    m = len(raw_items)
    if m == 0:
        return TimelineInference(
            mode=mode,
            cutoff_line=cutoff_line,
            items=[],
            by_line={},
            anchors=[],
            stats={"total_items": 0, "anchors": 0},
        )

    line_to_idx = {ln: i for i, (ln, _) in enumerate(raw_items)}
    turn_indices, d_min, tight, anomalies = _build_edges(raw_items)

    prefix_d: List[float] = [0.0] * m
    for i in range(1, m):
        prefix_d[i] = prefix_d[i - 1] + d_min[i]

    eff_mtime = bool(use_file_mtime and mode == "retrospective" and cutoff_line is None)
    raw_anchors = extract_live_anchors(
        raw_items,
        git_repo_roots=git_repo_roots,
        use_recorded=use_recorded,
        trace_path=trace.path,
        use_file_mtime=eff_mtime,
        extra_anchors=extra_anchors,
    )
    accepted_pairs, rejected = _filter_consistent_anchors(raw_anchors, line_to_idx, prefix_d)
    point_pairs = [(idx, a) for idx, a in accepted_pairs if not a.upper_only]
    point_by_idx = {idx: a for idx, a in point_pairs}

    # 1. Hard monotonic bounds from anchors + active durations.
    t_lo: List[Optional[float]] = [None] * m
    t_hi: List[Optional[float]] = [None] * m
    for idx, a in accepted_pairs:
        if not a.upper_only:
            cand_lo = a.epoch - a.lo_slack
            t_lo[idx] = cand_lo if t_lo[idx] is None else max(t_lo[idx], cand_lo)
        cand_hi = a.epoch + a.hi_slack
        t_hi[idx] = cand_hi if t_hi[idx] is None else min(t_hi[idx], cand_hi)

    for i in range(1, m):
        if t_lo[i - 1] is not None:
            cand = t_lo[i - 1] + d_min[i]
            t_lo[i] = cand if t_lo[i] is None else max(t_lo[i], cand)

    if mode == "retrospective":
        for i in range(m - 2, -1, -1):
            if t_hi[i + 1] is not None:
                cand = t_hi[i + 1] - d_min[i + 1]
                t_hi[i] = cand if t_hi[i] is None else min(t_hi[i], cand)

    # 2. Point estimates `t_est` and provenance.
    t_est: List[Optional[float]] = [None] * m
    prov: List[TimeProvenance] = ["unanchored"] * m

    if mode == "causal":
        cur_t: Optional[float] = None
        crossed_loose = False
        for i in range(m):
            a = point_by_idx.get(i)
            if a is not None:
                cur_t = a.epoch if a.source == "recorded" else (a.epoch + 0.5 * a.hi_slack)
                t_est[i] = cur_t
                prov[i] = "recorded" if a.source == "recorded" else "anchor"
                crossed_loose = False
            elif cur_t is not None:
                cur_t = cur_t + d_min[i]
                if not tight[i]:
                    crossed_loose = True
                t_est[i] = cur_t
                prov[i] = "forward_causal" if crossed_loose else "within_turn_propagated"
    else:
        if point_pairs:
            for idx, a in point_pairs:
                t_est[idx] = a.epoch if a.source == "recorded" else (a.epoch + 0.5 * a.hi_slack)
                prov[idx] = "recorded" if a.source == "recorded" else "anchor"

            for k in range(len(point_pairs) - 1):
                idx_a, _ = point_pairs[k]
                idx_b, _ = point_pairs[k + 1]
                ta = t_est[idx_a]
                tb = t_est[idx_b]
                assert ta is not None and tb is not None
                if idx_b <= idx_a + 1:
                    continue
                total_dt = tb - ta
                active_dt = prefix_d[idx_b] - prefix_d[idx_a]
                loose_edges = [j for j in range(idx_a + 1, idx_b + 1) if not tight[j]]
                slack = total_dt - active_dt
                cur = ta
                if slack >= 0.0 and loose_edges:
                    per_loose = slack / len(loose_edges)
                    first_loose = loose_edges[0]
                    last_loose = loose_edges[-1]
                    for j in range(idx_a + 1, idx_b):
                        cur += d_min[j] + (per_loose if not tight[j] else 0.0)
                        t_est[j] = cur
                        tight_to_endpoint = (j < first_loose) or (j >= last_loose)
                        prov[j] = "within_turn_propagated" if tight_to_endpoint else "bracketed_interp"
                elif slack >= 0.0:
                    per_edge = slack / (idx_b - idx_a)
                    for j in range(idx_a + 1, idx_b):
                        cur += d_min[j] + per_edge
                        t_est[j] = cur
                        prov[j] = "within_turn_propagated"
                else:
                    scale = max(0.0, total_dt) / active_dt if active_dt > 0 else 0.0
                    for j in range(idx_a + 1, idx_b):
                        cur += d_min[j] * scale
                        t_est[j] = cur
                        prov[j] = "within_turn_propagated" if not loose_edges else "bracketed_interp"

            first_idx = point_pairs[0][0]
            cur_b = t_est[first_idx]
            assert cur_b is not None
            crossed_loose_b = False
            for j in range(first_idx - 1, -1, -1):
                cur_b -= d_min[j + 1]
                if not tight[j + 1]:
                    crossed_loose_b = True
                t_est[j] = cur_b
                prov[j] = "backward_only" if crossed_loose_b else "within_turn_propagated"

            last_idx = point_pairs[-1][0]
            cur_f = t_est[last_idx]
            assert cur_f is not None
            crossed_loose_f = False
            for j in range(last_idx + 1, m):
                cur_f += d_min[j]
                if not tight[j]:
                    crossed_loose_f = True
                if t_hi[j] is not None and cur_f > t_hi[j]:
                    cur_f = t_hi[j]
                t_est[j] = cur_f
                prov[j] = "forward_causal" if crossed_loose_f else "within_turn_propagated"
        elif t_hi[-1] is not None:
            cur_b = t_hi[-1]
            for j in range(m - 1, -1, -1):
                if j < m - 1:
                    cur_b -= d_min[j + 1]
                t_est[j] = cur_b
                prov[j] = "backward_only"

    items: List[InferredItemTime] = []
    by_line: Dict[int, InferredItemTime] = {}
    prov_counts: Dict[str, int] = {}
    for i, (line_no, it) in enumerate(raw_items):
        lo_v, hi_v = t_lo[i], t_hi[i]
        if lo_v is not None and hi_v is not None and lo_v > hi_v:
            mid = 0.5 * (lo_v + hi_v)
            lo_v = hi_v = mid
        rec = InferredItemTime(
            line_no=line_no,
            item_type=str(it.get("type") or ""),
            event_kind=_classify_event_kind(it),
            turn_idx=turn_indices[i],
            t_est=t_est[i],
            t_lo=lo_v,
            t_hi=hi_v,
            provenance=prov[i],
        )
        items.append(rec)
        by_line[line_no] = rec
        prov_counts[rec.provenance] = prov_counts.get(rec.provenance, 0) + 1

    return TimelineInference(
        mode=mode,
        cutoff_line=cutoff_line,
        items=items,
        by_line=by_line,
        anchors=[a for _, a in accepted_pairs],
        rejected_anchors=rejected,
        anomalies=anomalies,
        stats={
            "total_items": m,
            "anchors_accepted": len(accepted_pairs),
            "anchors_rejected": len(rejected),
            "anomalies": len(anomalies),
            "provenance_counts": prov_counts,
        },
    )


def _compute_bucket_stats(
    rows: Sequence[Tuple[float, InferredItemTime]],
    *,
    bound_tol_sec: float = 1.0,
) -> BucketErrorStats:
    if not rows:
        return BucketErrorStats()
    signed_errs: List[float] = []
    abs_errs: List[float] = []
    covered = 0
    checked = 0
    widths: List[float] = []
    non_overshoot = 0
    for t_ref, inf in rows:
        if inf.t_est is None:
            continue
        err = inf.t_est - t_ref
        signed_errs.append(err)
        abs_errs.append(abs(err))
        if err <= bound_tol_sec:
            non_overshoot += 1
        if inf.t_lo is not None or inf.t_hi is not None:
            checked += 1
            ok_lo = inf.t_lo is None or (inf.t_lo - bound_tol_sec <= t_ref)
            ok_hi = inf.t_hi is None or (t_ref <= inf.t_hi + bound_tol_sec)
            if ok_lo and ok_hi:
                covered += 1
            if inf.interval_width is not None:
                widths.append(inf.interval_width)
    if not signed_errs:
        return BucketErrorStats(count=len(rows), estimated=0)
    abs_sorted = sorted(abs_errs)
    p95_idx = min(len(abs_sorted) - 1, int(math.ceil(0.95 * len(abs_sorted))) - 1)
    return BucketErrorStats(
        count=len(rows),
        estimated=len(signed_errs),
        signed_bias_mean=round(sum(signed_errs) / len(signed_errs), 4),
        signed_bias_median=round(statistics.median(signed_errs), 4),
        mae=round(sum(abs_errs) / len(abs_errs), 4),
        p95_abs_err=round(abs_sorted[p95_idx], 4),
        max_abs_err=round(abs_sorted[-1], 4),
        interval_checked=checked,
        interval_coverage=(round(covered / checked, 4) if checked else None),
        median_interval_width=(round(statistics.median(widths), 4) if widths else None),
        non_overshoot_rate=round(non_overshoot / len(signed_errs), 4),
    )


def evaluate_timestamp_inference(
    trace: ParsedTrace,
    *,
    mode: InferenceMode = "causal",
    git_repo_roots: Optional[Sequence[Path]] = None,
    use_file_mtime: bool = False,
    seed_anchor_lines: Optional[Iterable[int]] = None,
    bound_tol_sec: float = 1.0,
) -> TimestampEvalReport:
    """Mask recorded `"timestamp"` fields, infer timestamps, and measure signed bias vs reference.

    Compares inferred timestamps (overall, per event kind, and per provenance regime) against
    ground-truth recorded timestamps in ``trace``, identifying any causal (early/negative) or
    anti-causal (late/positive) bias. Optional ``seed_anchor_lines`` injects ground-truth anchors
    at specific lines (excluded from scored items) to evaluate heuristic drift on traces lacking
    natural ``git commit`` / ``date`` anchors.
    """
    ref_by_line: Dict[int, float] = {}
    for line_no, it in trace.raw_items:
        ts_raw = it.get("timestamp")
        if isinstance(ts_raw, str):
            ep = parse_iso_epoch(ts_raw)
            if ep is not None:
                ref_by_line[line_no] = ep

    seed_set = set(seed_anchor_lines or ())
    extra_anchors = [
        TimeAnchor(line_no=ln, epoch=ref_by_line[ln], source="seed")
        for ln in sorted(seed_set)
        if ln in ref_by_line
    ]

    inferred = infer_trace_timestamps(
        trace,
        mode=mode,
        git_repo_roots=git_repo_roots,
        use_recorded=False,
        use_file_mtime=use_file_mtime,
        extra_anchors=extra_anchors,
    )

    all_rows: List[Tuple[float, InferredItemTime]] = []
    by_kind: Dict[str, List[Tuple[float, InferredItemTime]]] = {}
    by_prov: Dict[str, List[Tuple[float, InferredItemTime]]] = {}
    for rec in inferred.items:
        if rec.line_no not in ref_by_line or rec.line_no in seed_set:
            continue
        pair = (ref_by_line[rec.line_no], rec)
        all_rows.append(pair)
        by_kind.setdefault(rec.event_kind, []).append(pair)
        by_prov.setdefault(rec.provenance, []).append(pair)

    return TimestampEvalReport(
        mode=mode,
        total_recorded=len(all_rows),
        anchors_used=len(inferred.anchors),
        overall=_compute_bucket_stats(all_rows, bound_tol_sec=bound_tol_sec),
        by_event_kind={k: _compute_bucket_stats(v, bound_tol_sec=bound_tol_sec) for k, v in sorted(by_kind.items())},
        by_provenance={k: _compute_bucket_stats(v, bound_tol_sec=bound_tol_sec) for k, v in sorted(by_prov.items())},
    )
