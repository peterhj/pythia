"""Partial Observation Virtual Filesystem (`BaseVFS`) & Lazy Copy-on-Write Overlay (`CoWBranch`).

Core state model for **partial observation replay** (using lazy Copy-on-Write as the practical
backing optimization). Reconstructs the maximum known filesystem state at branch point `k` by:
1. Commit-aligned forward replay of observations & mutations across turns `0 .. k-1`,
2. Backward time-travel propagation of observations from turns `k .. T-1` (inverting exact
   `apply_patch` hunks across `(k, t]` and blocking across opaque shell writes),
3. Strictly time-truncated pinning of `.interaction/<name>.jsonl`, `._private/context.jsonl`,
   and header-verified `.summary.md` anti-leakage checks, and
4. Layering a lazy read-only `GitBacking` commit tree (+ optional read-only `HostDiskFallback`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import posixpath
import re
from typing import Dict, List, Literal, Optional, Set, Tuple

from .._cli_save import CONTEXT_NAME, PRIVATE_SUFFIX
from ..compaction import _SUMMARY_SUFFIX
from ._patch import PatchOp, apply_hunks_to_lines, invert_hunk, parse_patch
from .git_backing import GitBacking
from .trace import ParsedTrace, ToolTurn


class MissingFileFault(Exception):
    """Raised when a novel tool call accesses a file or line range unobserved in trace & backing layers."""

    def __init__(self, path: str, reason: str, detail: str = "") -> None:
        self.path = path
        self.reason = reason
        self.detail = detail
        super().__init__(f"MissingFileFault({path!r}, reason={reason!r}{': ' + detail if detail else ''})")


@dataclass
class FileState:
    kind: Literal["complete", "partial", "deleted", "symlink", "binary"]
    lines: List[str] = field(default_factory=list)          # used when kind == "complete"
    line_map: Dict[int, str] = field(default_factory=dict)  # 1-based line -> text when kind == "partial"
    provenance: str = "trace_fwd"                           # "trace_fwd" | "time_travel_bwd" | "git" | "host_disk_ro" | "branch_cow"
    mode: Optional[int] = None                              # POSIX permission bits (e.g. 0o755)
    link_target: Optional[str] = None                       # used when kind == "symlink"
    raw_bytes: Optional[bytes] = None                       # used when kind == "binary"

    def clone(self) -> "FileState":
        return FileState(
            kind=self.kind,
            lines=list(self.lines),
            line_map=dict(self.line_map),
            provenance=self.provenance,
            mode=self.mode,
            link_target=self.link_target,
            raw_bytes=self.raw_bytes,
        )

    def to_text(self) -> str:
        if self.kind != "complete":
            raise ValueError(f"Cannot convert {self.kind} FileState to complete text")
        return "\n".join(self.lines) + ("\n" if self.lines else "")


def normalize_vfs_path(path: str, *, cwd: str = "", workspace_root: str = "") -> str:
    """Normalize a shell/patch path into clean workspace-relative POSIX form."""
    p = os.path.expanduser(path.strip().strip("'\""))
    ws = workspace_root.rstrip("/")
    if ws and (p == ws or p.startswith(ws + "/")):
        p = p[len(ws) :].lstrip("/")
        return posixpath.normpath(p) if p else ""
    if p.startswith("/"):
        return posixpath.normpath(p)
    if cwd and not p.startswith("/"):
        p = posixpath.join(cwd, p)
    p = posixpath.normpath(p)
    if p == ".":
        return ""
    if p.startswith("./"):
        p = p[2:]
    return p


_CAT_SIMPLE_RE = re.compile(r"^\s*cat\s+([^\s|;&><]+)\s*$")
_NL_SED_RE = re.compile(r"^\s*nl\s+-ba\s+([^\s|;&><]+)\s*\|\s*sed\s+-n\s+['\"](\d+),(\d+)p['\"]\s*$")
_SED_ONLY_RE = re.compile(r"^\s*sed\s+-n\s+['\"](\d+),(\d+)p['\"]\s+([^\s|;&><]+)\s*$")
_HEAD_RE = re.compile(r"^\s*head\s+-n\s+(\d+)\s+([^\s|;&><]+)\s*$")
_LS_RE = re.compile(r"^\s*ls(?:\s+-[a-zA-Z]+)*\s+([^\s|;&><]+)\s*$")
_NL_LINE_RE = re.compile(r"^\s*(\d+)\t(.*)$")
_GREP_N_LINE_RE = re.compile(r"^([^\s:()\[\]]+):(\d+):(.*)$")
_HEREDOC_WRITE_RE = re.compile(
    r"^\s*(?:set\s+-[^\n]+\n\s*)*cat\s+(?:"
    r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?\s*>\s*([^\s|;&><'\"]+)"
    r"|>\s*([^\s|;&><'\"]+)\s*<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?"
    r")\s*\n(.*?)\n(?:\1|\4)\s*$",
    re.DOTALL,
)
_REMOTE_CMD_RE = re.compile(r"(?:^|[;&\n]\s*)(?:timeout\s+\S+\s+)?(?:ssh|scp|rsync)\b")
_REMOTE_WRITE_HINT_RE = re.compile(
    r"\b(?:rsync|scp|apply_patch|git\s+commit|git\s+push|rm\s|mv\s|mkdir\s|pip\s+install|apt(?:-get)?\s+install|"
    r"curl\b.*(?:-X\s*(?:POST|PUT|DELETE|PATCH)|--data|-d\s)|tee\s|>)\b"
)


def is_remote_command(cmd: str) -> bool:
    return bool(_REMOTE_CMD_RE.search(cmd))


def is_likely_mutating_remote(cmd: str) -> bool:
    if re.search(r"\b(?:rsync|scp)\b", cmd):
        return True
    return bool(_REMOTE_WRITE_HINT_RE.search(cmd))


def canonicalize_cmd_for_cache(cmd: str) -> str:
    """Normalize comments, shell boilerplate (`set -euo pipefail`, `timeout N`), and whitespace for relaxed cache hits."""
    lines = []
    for raw in cmd.strip().splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if re.fullmatch(r"set\s+-[a-zA-Z]+(?:\s+pipefail|\s+-o\s+\S+)*", s):
            continue
        s = re.sub(r"^timeout\s+\S+\s+", "", s)
        lines.append(s)
    return re.sub(r"\s+", " ", " ; ".join(lines)).strip()


def _parse_shell_redirection_targets(cmd: str) -> List[str]:
    if is_remote_command(cmd):
        return []
    if re.match(r"^\s*python3?\s+-(?:c\b|\s*<<)", cmd):
        return []
    targets: List[str] = []
    for m in re.finditer(r"(?:>>?|\btee\s+(?:-a\s+)?)\s*([^\s|;&><'\"]+|'[^']+'|\"[^\"]+\")", cmd):
        t = m.group(1).strip("'\"")
        if t != "/dev/null" and not t.startswith("&") and not t.startswith("$"):
            targets.append(t)
    return targets


def _apply_patch_op_to_map(
    files: Dict[str, FileState],
    op: PatchOp,
    *,
    workspace_root: str,
    git_backing: Optional[GitBacking],
    active_repo_commits: Optional[Dict[str, Optional[str]]] = None,
    provenance: str,
) -> bool:
    p = normalize_vfs_path(op.path, workspace_root=workspace_root)
    if op.kind == "add":
        files[p] = FileState(kind="complete", lines=list(op.content_lines), provenance=provenance)
        return True
    if op.kind == "delete":
        files[p] = FileState(kind="deleted", provenance=provenance)
        return True
    st = files.get(p)
    if st is None and git_backing is not None:
        g_txt: Optional[str] = None
        if active_repo_commits is not None:
            resolved = git_backing.resolve_repo(p)
            if resolved is not None:
                pin, sub = resolved
                cur_sha = active_repo_commits.get(pin.rel_root)
                if cur_sha and sub:
                    g_txt = git_backing.read_file_at_commit(pin.rel_root, cur_sha, sub)
        else:
            g_txt = git_backing.read_file(p)
        if g_txt is not None:
            mode = 0o755 if git_backing.blob_is_executable(p) else None
            st = FileState(kind="complete", lines=g_txt.splitlines(), provenance="git", mode=mode)
    if st is not None and st.kind == "complete":
        try:
            new_lines = apply_hunks_to_lines(st.lines, op.hunks, path=p)
            dst = normalize_vfs_path(op.move_to, workspace_root=workspace_root) if op.move_to else p
            if op.move_to and dst != p:
                files[p] = FileState(kind="deleted", provenance=provenance)
            files[dst] = FileState(kind="complete", lines=new_lines, provenance=provenance, mode=st.mode)
            return True
        except ValueError:
            return False
    return False


def _record_partial_lines(files: Dict[str, FileState], p: str, pairs: List[Tuple[int, str]], provenance: str) -> None:
    if not pairs:
        return
    st = files.get(p)
    if st is not None and st.kind == "complete":
        return
    if st is None or st.kind == "deleted":
        st = FileState(kind="partial", line_map={}, provenance=provenance)
        files[p] = st
    for lno, txt in pairs:
        if lno not in st.line_map:
            st.line_map[lno] = txt


@dataclass
class BaseVFS:
    branch_at_turn: int
    workspace_root: str
    files: Dict[str, FileState] = field(default_factory=dict)
    known_dirs: Dict[str, Set[str]] = field(default_factory=dict)
    git_backing: Optional[GitBacking] = None
    enable_host_disk_fallback: bool = True
    enable_partial_completion: bool = True
    blocked_host_paths: Set[str] = field(default_factory=set)
    cmd_cache: Dict[str, Tuple[str, int, str]] = field(default_factory=dict)
    fuzzy_cmd_cache: Dict[str, Tuple[str, int, str]] = field(default_factory=dict)
    stats: Dict[str, int] = field(default_factory=dict)

    def is_host_path_blocked(self, norm_path: str) -> bool:
        """True if `norm_path` must not fall back to host disk (anti-leakage for git pins or post-branch logs)."""
        p = norm_path.strip("/")
        if p in self.blocked_host_paths:
            return True
        for bp in self.blocked_host_paths:
            if p.startswith(bp + "/"):
                return True
        if self.git_backing is not None and self.git_backing.blocks_host_disk_fallback(norm_path):
            return True
        return False

    def _resolve_host_path(self, norm_path: str) -> Optional[Path]:
        if not norm_path:
            return Path(self.workspace_root) if self.workspace_root else None
        if norm_path.startswith("/"):
            return Path(norm_path)
        if not self.workspace_root:
            return None
        return Path(self.workspace_root) / norm_path

    def _read_host_disk_symlink(self, norm_path: str) -> Optional[str]:
        """Optimistic read-only host disk fallback for symlinks (respects anti-leakage pins)."""
        if not self.enable_host_disk_fallback or not norm_path:
            return None
        if self.is_host_path_blocked(norm_path):
            return None
        hp = self._resolve_host_path(norm_path)
        if hp is None:
            return None
        try:
            if hp.is_symlink():
                return os.readlink(hp)
        except OSError:
            return None
        return None

    def _read_host_disk_lines(self, norm_path: str) -> Optional[Tuple[List[str], Optional[int]]]:
        """Optimistic read-only host disk fallback for non-git / untracked files (respects anti-leakage pins)."""
        if not self.enable_host_disk_fallback:
            return None
        if self.is_host_path_blocked(norm_path):
            return None
        hp = self._resolve_host_path(norm_path)
        if hp is None:
            return None
        try:
            if not hp.is_file():
                return None
            st_os = hp.stat()
            return hp.read_text(encoding="utf-8").splitlines(), (st_os.st_mode & 0o777)
        except (OSError, UnicodeDecodeError):
            return None

    def _complete_partial_from_backing(self, norm_path: str, partial_st: FileState) -> FileState:
        """Optimistically complete a `partial` file from GitBacking or HostDiskFallback while enforcing
        observed `line_map` constraints (never contradicting lines already seen in the trace!)."""
        if not self.enable_partial_completion:
            return partial_st
        backing_lines: Optional[List[str]] = None
        backing_mode: Optional[int] = partial_st.mode
        prov = ""
        if self.git_backing is not None:
            gtxt = self.git_backing.read_file(norm_path)
            if gtxt is not None:
                backing_lines = gtxt.splitlines()
                if backing_mode is None and self.git_backing.blob_is_executable(norm_path):
                    backing_mode = 0o755
                prov = "partial_completed_git"
        if backing_lines is None:
            hres = self._read_host_disk_lines(norm_path)
            if hres is not None:
                backing_lines, hmode = hres
                if backing_mode is None:
                    backing_mode = hmode
                prov = "partial_completed_host"
        if backing_lines is None:
            return partial_st
        if not partial_st.line_map:
            return FileState(kind="complete", lines=backing_lines, provenance=prov, mode=backing_mode)

        matched = 0
        total = len(partial_st.line_map)
        for lno, obs_txt in partial_st.line_map.items():
            if 1 <= lno <= len(backing_lines) and backing_lines[lno - 1].rstrip() == obs_txt.rstrip():
                matched += 1
        if matched * 2 < total:
            return partial_st
        merged = list(backing_lines)
        for lno, obs_txt in partial_st.line_map.items():
            if 1 <= lno <= len(merged):
                merged[lno - 1] = obs_txt
        return FileState(kind="complete", lines=merged, provenance=prov, mode=backing_mode)

    def get_file(self, norm_path: str) -> Optional[FileState]:
        st = self.files.get(norm_path)
        if st is not None:
            if st.kind == "partial":
                return self._complete_partial_from_backing(norm_path, st)
            return st
        if self.git_backing is not None:
            txt = self.git_backing.read_file(norm_path)
            if txt is not None:
                mode = 0o755 if self.git_backing.blob_is_executable(norm_path) else None
                return FileState(kind="complete", lines=txt.splitlines(), provenance="git", mode=mode)
        target = self._read_host_disk_symlink(norm_path)
        if target is not None:
            return FileState(kind="symlink", link_target=target, provenance="host_disk_ro")
        hres = self._read_host_disk_lines(norm_path)
        if hres is not None:
            hlines, hmode = hres
            return FileState(kind="complete", lines=hlines, provenance="host_disk_ro", mode=hmode)
        return None

    def list_dir(self, norm_dir: str) -> Optional[List[str]]:
        d = norm_dir.strip("/")
        entries: Set[str] = set()
        if self.git_backing is not None:
            g_ents = self.git_backing.list_dir(d)
            if g_ents:
                entries.update(g_ents)
        if d in self.known_dirs:
            entries.update(self.known_dirs[d])
        if self.enable_host_disk_fallback and not self.is_host_path_blocked(d):
            hp = self._resolve_host_path(d)
            if hp is not None and hp.is_dir():
                try:
                    for child in hp.iterdir():
                        if child.name in (".git", "__pycache__"):
                            continue
                        child_norm = posixpath.join(d, child.name) if d else child.name
                        if self.is_host_path_blocked(child_norm):
                            continue
                        entries.add(child.name)
                except OSError:
                    pass
        pref = (d + "/") if d else ""
        for fp, st in self.files.items():
            if fp.startswith(pref):
                rest = fp[len(pref) :]
                if not rest:
                    continue
                child = rest.split("/", 1)[0]
                if "/" not in rest and st.kind == "deleted":
                    entries.discard(child)
                elif st.kind != "deleted":
                    entries.add(child)
        return sorted(entries) if entries else None


def build_base_vfs(
    trace: ParsedTrace,
    branch_at_turn: int,
    *,
    workspace_root: str = "",
    git_backing: Optional[GitBacking] = None,
    enable_time_travel_bwd: bool = True,
    enable_host_disk_fallback: bool = True,
    enable_partial_completion: bool = True,
) -> BaseVFS:
    """Build immutable `BaseVFS` at `branch_at_turn` via commit-aligned forward replay + backward time-travel."""
    ws_root = str(workspace_root or trace.workspace_cwd or "").rstrip("/")
    vfs = BaseVFS(
        branch_at_turn=branch_at_turn,
        workspace_root=ws_root,
        git_backing=git_backing,
        enable_host_disk_fallback=enable_host_disk_fallback,
        enable_partial_completion=enable_partial_completion,
    )
    n_fwd_obs = 0
    n_fwd_patches = 0
    n_bwd_obs = 0
    n_bwd_inverted = 0
    n_commit_syncs = 0

    def _store_cmd_cache(cmd_str: str, raw_out: str, exit_code: int, prov: str) -> None:
        vfs.cmd_cache[cmd_str] = (raw_out, exit_code, prov)
        ckey = canonicalize_cmd_for_cache(cmd_str)
        if ckey and ckey not in vfs.fuzzy_cmd_cache:
            vfs.fuzzy_cmd_cache[ckey] = (raw_out, exit_code, prov)

    def _register_dir_chain(fp: str) -> None:
        parts = fp.split("/")
        for idx in range(len(parts) - 1):
            parent = "/".join(parts[:idx])
            vfs.known_dirs.setdefault(parent, set()).add(parts[idx])
        if len(parts) >= 1 and parts[-1]:
            vfs.known_dirs.setdefault("/".join(parts[:-1]), set()).add(parts[-1])

    def _ingest_observation(turn: ToolTurn, target_map: Dict[str, FileState], prov: str) -> int:
        if turn.name != "exec_command" or not turn.output.success:
            return 0
        cmd = str(turn.arguments.get("cmd", "")).strip()
        if is_remote_command(cmd):
            return 0
        wd = normalize_vfs_path(str(turn.arguments.get("workdir") or ""), workspace_root=ws_root)
        body = turn.output.body or ""
        added = 0

        m_cat = _CAT_SIMPLE_RE.match(cmd)
        if m_cat and "... [truncated" not in body and not body.endswith("... output truncated ..."):
            p = normalize_vfs_path(m_cat.group(1), cwd=wd, workspace_root=ws_root)
            if p not in target_map or target_map[p].kind != "complete":
                target_map[p] = FileState(kind="complete", lines=body.splitlines(), provenance=prov)
                _register_dir_chain(p)
                added += 1
            return added

        m_nl = _NL_SED_RE.match(cmd)
        if m_nl:
            p = normalize_vfs_path(m_nl.group(1), cwd=wd, workspace_root=ws_root)
            pairs = []
            for ln in body.splitlines():
                ml = _NL_LINE_RE.match(ln)
                if ml:
                    pairs.append((int(ml.group(1)), ml.group(2)))
            if pairs:
                _record_partial_lines(target_map, p, pairs, prov)
                _register_dir_chain(p)
                added += 1
            return added

        m_sed = _SED_ONLY_RE.match(cmd)
        if m_sed and "... [truncated" not in body and not body.endswith("... output truncated ..."):
            lo = int(m_sed.group(1))
            p = normalize_vfs_path(m_sed.group(3), cwd=wd, workspace_root=ws_root)
            lines = body.splitlines()
            if lines:
                _record_partial_lines(target_map, p, [(lo + i, s) for i, s in enumerate(lines)], prov)
                _register_dir_chain(p)
                added += 1
            return added

        m_hd = _HEAD_RE.match(cmd)
        if m_hd:
            p = normalize_vfs_path(m_hd.group(2), cwd=wd, workspace_root=ws_root)
            lines = body.splitlines()
            if lines:
                _record_partial_lines(target_map, p, [(i + 1, s) for i, s in enumerate(lines)], prov)
                _register_dir_chain(p)
                added += 1
            return added

        m_ls = _LS_RE.match(cmd)
        if m_ls:
            d = normalize_vfs_path(m_ls.group(1), cwd=wd, workspace_root=ws_root).strip("/")
            for ln in body.splitlines():
                parts = ln.split()
                if len(parts) >= 9 and parts[0][0] in "-dl":
                    nm = parts[-1]
                    if nm not in (".", ".."):
                        vfs.known_dirs.setdefault(d, set()).add(nm)
                        added += 1
            return added

        if re.match(r"^\s*(?:grep|rg)\b", cmd) and "-n" in cmd:
            by_file: Dict[str, List[Tuple[int, str]]] = {}
            for ln in body.splitlines():
                mg = _GREP_N_LINE_RE.match(ln)
                if mg:
                    raw_fp = mg.group(1)
                    if "/" not in raw_fp and "." not in raw_fp:
                        continue
                    if raw_fp.startswith("http") or raw_fp.isdigit():
                        continue
                    fp = normalize_vfs_path(raw_fp, cwd=wd, workspace_root=ws_root)
                    by_file.setdefault(fp, []).append((int(mg.group(2)), mg.group(3)))
            for fp, pairs in by_file.items():
                _record_partial_lines(target_map, fp, pairs, prov)
                _register_dir_chain(fp)
                added += 1
        return added

    active_repo_commits: Dict[str, Optional[str]] = {}
    commits_by_turn: Dict[int, List[Tuple[str, str]]] = {}
    if git_backing is not None:
        for rel_root, pin in git_backing.pins.items():
            if pin.commit_events:
                active_repo_commits[rel_root] = git_backing.parent_commit(rel_root, pin.commit_events[0][1])
                for t_c, sha_c in pin.commit_events:
                    commits_by_turn.setdefault(t_c, []).append((rel_root, sha_c))
            elif pin.commit_sha is not None:
                active_repo_commits[rel_root] = pin.commit_sha
            else:
                active_repo_commits[rel_root] = None

    # --- Phase 1: Commit-aligned forward pass over turns [0 .. branch_at_turn - 1] ---
    for turn in trace.tool_turns[:branch_at_turn]:
        if turn.name == "apply_patch" and turn.output.success:
            try:
                ops = parse_patch(str(turn.arguments.get("patch", "")))
                for op in ops:
                    if _apply_patch_op_to_map(
                        vfs.files,
                        op,
                        workspace_root=ws_root,
                        git_backing=git_backing,
                        active_repo_commits=active_repo_commits if git_backing is not None else None,
                        provenance="trace_fwd",
                    ):
                        n_fwd_patches += 1
                        _register_dir_chain(normalize_vfs_path(op.move_to or op.path, workspace_root=ws_root))
            except ValueError:
                pass
        elif turn.name == "exec_command":
            cmd = str(turn.arguments.get("cmd", "")).strip()
            wd = normalize_vfs_path(str(turn.arguments.get("workdir") or ""), workspace_root=ws_root)
            n_fwd_obs += _ingest_observation(turn, vfs.files, "trace_fwd")
            if turn.output.success:
                if is_remote_command(cmd):
                    if not is_likely_mutating_remote(cmd):
                        _store_cmd_cache(cmd, turn.output.raw, turn.output.exit_code or 0, "pre_branch")
                elif not _parse_shell_redirection_targets(cmd):
                    _store_cmd_cache(cmd, turn.output.raw, turn.output.exit_code or 0, "pre_branch")
            if not is_remote_command(cmd) and turn.output.success:
                m_hdw = _HEREDOC_WRITE_RE.match(cmd)
                if m_hdw:
                    raw_path = m_hdw.group(2) or m_hdw.group(3)
                    body_txt = m_hdw.group(5)
                    hp = normalize_vfs_path(raw_path, cwd=wd, workspace_root=ws_root)
                    vfs.files[hp] = FileState(kind="complete", lines=body_txt.splitlines(), provenance="trace_fwd")
                    _register_dir_chain(hp)
                    n_fwd_obs += 1
                for m_mk in re.finditer(r"\bmkdir(?:\s+-[a-zA-Z]+)*\s+([^\n;|&><]+)", cmd):
                    for raw_d in m_mk.group(1).split():
                        if raw_d.startswith("-") or "$" in raw_d:
                            continue
                        nd = normalize_vfs_path(raw_d, cwd=wd, workspace_root=ws_root)
                        if nd:
                            vfs.known_dirs.setdefault(nd, set())
                            _register_dir_chain(nd)
                for m_mv in re.finditer(r"\bgit\s+(?:-C\s+(\S+)\s+)?mv\s+(\S+)\s+(\S+)", cmd):
                    base_r = m_mv.group(1) or wd
                    src = normalize_vfs_path(posixpath.join(base_r, m_mv.group(2)), workspace_root=ws_root)
                    dst = normalize_vfs_path(posixpath.join(base_r, m_mv.group(3)), workspace_root=ws_root)
                    if src in vfs.files:
                        vfs.files[dst] = vfs.files[src].clone()
                        vfs.files[src] = FileState(kind="deleted", provenance="trace_fwd")
                if not re.match(r"^\s*python3?\s+-(?:c\b|\s*<<)", cmd):
                    for m_rm in re.finditer(r"(?:^|[;&\n]\s*)rm\s+(?:-[rfiv]+\s+)*([^\s|;&'\"]+)", cmd):
                        rp = normalize_vfs_path(m_rm.group(1), cwd=wd, workspace_root=ws_root)
                        if rp and not rp.startswith("/tmp") and not rp.startswith("-"):
                            vfs.files[rp] = FileState(kind="deleted", provenance="trace_fwd")

        if git_backing is not None and turn.turn_idx in commits_by_turn:
            for rel_root, sha_c in commits_by_turn[turn.turn_idx]:
                active_repo_commits[rel_root] = sha_c
                pin = git_backing.pins.get(rel_root)
                committed_paths = git_backing.committed_files_in(rel_root, sha_c)
                for cpath in committed_paths:
                    if pin is not None and sha_c == pin.commit_sha:
                        vfs.files.pop(cpath, None)
                    else:
                        sub = cpath[len(rel_root) + 1 :] if (rel_root != "." and cpath.startswith(rel_root + "/")) else cpath
                        txt = git_backing.read_file_at_commit(rel_root, sha_c, sub)
                        if txt is not None:
                            vfs.files[cpath] = FileState(kind="complete", lines=txt.splitlines(), provenance="git")
                        else:
                            vfs.files[cpath] = FileState(kind="deleted", provenance="git")
                    n_commit_syncs += 1

    # --- Phase 2: Backward time-travel propagation over turns [branch_at_turn .. T - 1] ---
    if enable_time_travel_bwd and branch_at_turn < len(trace.tool_turns):
        opaque_dirty: Set[str] = set()
        future_patches: Dict[str, List[PatchOp]] = {}
        remote_mutated_after_branch = False
        for turn in trace.tool_turns[branch_at_turn:]:
            if turn.name == "apply_patch" and turn.output.success:
                try:
                    for op in parse_patch(str(turn.arguments.get("patch", ""))):
                        p = normalize_vfs_path(op.path, workspace_root=ws_root)
                        if op.kind == "add":
                            opaque_dirty.add(p)
                        else:
                            future_patches.setdefault(p, []).append(op)
                            if op.move_to:
                                dst = normalize_vfs_path(op.move_to, workspace_root=ws_root)
                                opaque_dirty.add(dst)
                except ValueError:
                    pass
                continue

            if turn.name == "exec_command":
                cmd = str(turn.arguments.get("cmd", "")).strip()
                wd = normalize_vfs_path(str(turn.arguments.get("workdir") or ""), workspace_root=ws_root)
                if is_remote_command(cmd):
                    if is_likely_mutating_remote(cmd):
                        remote_mutated_after_branch = True
                    elif not remote_mutated_after_branch and turn.output.success and cmd not in vfs.cmd_cache:
                        _store_cmd_cache(cmd, turn.output.raw, turn.output.exit_code or 0, "post_branch_readonly")
                    continue
                for wt in _parse_shell_redirection_targets(cmd):
                    opaque_dirty.add(normalize_vfs_path(wt, cwd=wd, workspace_root=ws_root))
                tmp_obs: Dict[str, FileState] = {}
                if _ingest_observation(turn, tmp_obs, "time_travel_bwd") > 0:
                    for fp, st in tmp_obs.items():
                        if fp in opaque_dirty:
                            continue
                        existing = vfs.files.get(fp)
                        if existing is not None and existing.kind == "complete":
                            continue
                        if git_backing is not None and git_backing.file_exists(fp) and fp not in vfs.files:
                            continue
                        patches_between = future_patches.get(fp, [])
                        if not patches_between:
                            if st.kind == "complete":
                                vfs.files[fp] = st
                                n_bwd_obs += 1
                            elif st.kind == "partial":
                                _record_partial_lines(vfs.files, fp, list(st.line_map.items()), "time_travel_bwd")
                                n_bwd_obs += 1
                        elif st.kind == "complete":
                            cur_lines = list(st.lines)
                            ok = True
                            for pop in reversed(patches_between):
                                if pop.kind != "update":
                                    ok = False
                                    break
                                inv_hunks = tuple(invert_hunk(h) for h in reversed(pop.hunks))
                                try:
                                    cur_lines = apply_hunks_to_lines(cur_lines, inv_hunks, path=fp)
                                except ValueError:
                                    ok = False
                                    break
                            if ok:
                                vfs.files[fp] = FileState(kind="complete", lines=cur_lines, provenance="time_travel_bwd")
                                n_bwd_obs += 1
                                n_bwd_inverted += len(patches_between)

    # --- Phase 3: Coldstart compaction log pinning & anti-leakage ---
    if trace.path and trace.path.is_file():
        if 0 <= branch_at_turn < len(trace.tool_turns):
            cutoff_line = max(0, trace.tool_turns[branch_at_turn].line_no - 1)
        else:
            cutoff_line = trace.total_lines
        trace_norm = normalize_vfs_path(str(trace.path.resolve()), workspace_root=ws_root)
        if trace_norm:
            def _pin_truncated_jsonl(src_file: Path, norm_p: str) -> None:
                raw_lines: List[str] = []
                with src_file.open("r", encoding="utf-8", errors="replace") as tf:
                    for idx_l, raw_l in enumerate(tf, start=1):
                        if idx_l > cutoff_line:
                            break
                        raw_lines.append(raw_l.rstrip("\r\n"))
                vfs.files[norm_p] = FileState(kind="complete", lines=raw_lines, provenance="trace_log_pin")
                _register_dir_chain(norm_p)
                vfs.blocked_host_paths.add(norm_p)

            try:
                _pin_truncated_jsonl(trace.path, trace_norm)
                if trace_norm.endswith(".jsonl"):
                    stem = trace_norm[: -len(".jsonl")]
                    priv_host = trace.path.with_suffix("")
                    priv_ctx = Path(str(priv_host) + PRIVATE_SUFFIX) / CONTEXT_NAME
                    if priv_ctx.is_file():
                        priv_norm = f"{stem}{PRIVATE_SUFFIX}/{CONTEXT_NAME}"
                        _pin_truncated_jsonl(priv_ctx, priv_norm)
                    summary_norm = stem + _SUMMARY_SUFFIX
                    if branch_at_turn < len(trace.tool_turns):
                        sum_host = trace.path.with_suffix(_SUMMARY_SUFFIX)
                        safe_summary = False
                        if sum_host.is_file():
                            try:
                                with sum_host.open("r", encoding="utf-8", errors="replace") as sf:
                                    first_ln = sf.readline()
                                m_cov = re.search(r"Covers\s+lines\s+\d+\s*[–-]\s*(\d+)", first_ln)
                                if m_cov and int(m_cov.group(1)) <= cutoff_line:
                                    safe_summary = True
                            except OSError:
                                pass
                        if not safe_summary:
                            vfs.blocked_host_paths.add(summary_norm)
            except OSError:
                pass

    vfs.stats = {
        "fwd_obs": n_fwd_obs,
        "fwd_patches": n_fwd_patches,
        "commit_syncs": n_commit_syncs,
        "bwd_time_travel_obs": n_bwd_obs,
        "bwd_inverted_patches": n_bwd_inverted,
        "base_files_total": len(vfs.files),
        "base_complete_files": sum(1 for s in vfs.files.values() if s.kind == "complete"),
        "base_partial_files": sum(1 for s in vfs.files.values() if s.kind == "partial"),
        "cached_cmds": len(vfs.cmd_cache),
    }
    return vfs


class CoWBranch:
    """O(1)-forkable Copy-on-Write filesystem & shell overlay on top of immutable `BaseVFS`."""

    def __init__(
        self,
        base: BaseVFS,
        *,
        overlay: Optional[Dict[str, FileState]] = None,
        created_dirs: Optional[Set[str]] = None,
        cwd: str = "",
        plan: Optional[List[dict]] = None,
        git_staged: Optional[Set[str]] = None,
        git_virtual_commits: Optional[Dict[str, List[Tuple[str, str, Dict[str, FileState]]]]] = None,
    ) -> None:
        self.base = base
        self.overlay: Dict[str, FileState] = overlay if overlay is not None else {}
        self.created_dirs: Set[str] = created_dirs if created_dirs is not None else set()
        self.cwd = cwd
        self.plan: List[dict] = list(plan) if plan is not None else []
        self.git_staged: Set[str] = set(git_staged) if git_staged is not None else set()
        self.git_virtual_commits: Dict[str, List[Tuple[str, str, Dict[str, FileState]]]] = (
            {
                r: [(sha, msg, {k: v.clone() for k, v in snap.items()}) for sha, msg, snap in lst]
                for r, lst in git_virtual_commits.items()
            }
            if git_virtual_commits is not None
            else {}
        )

    def fork(self) -> "CoWBranch":
        return CoWBranch(
            self.base,
            overlay={k: v.clone() for k, v in self.overlay.items()},
            created_dirs=set(self.created_dirs),
            cwd=self.cwd,
            plan=[dict(item) for item in self.plan],
            git_staged=set(self.git_staged),
            git_virtual_commits=self.git_virtual_commits,
        )

    def norm(self, path: str) -> str:
        return normalize_vfs_path(path, cwd=self.cwd, workspace_root=self.base.workspace_root)

    def get_file_state(self, path: str) -> Optional[FileState]:
        p = self.norm(path)
        if p in self.overlay:
            return self.overlay[p]
        return self.base.get_file(p)

    def read_symlink(self, path: str) -> Optional[str]:
        st = self.get_file_state(path)
        if st is not None and st.kind == "symlink":
            return st.link_target
        return None

    def resolve_symlink(self, path: str, *, max_hops: int = 16) -> str:
        """Resolve workspace-internal symlinks along path components with cycle protection."""
        cur = self.norm(path)
        for _ in range(max_hops):
            if not cur or cur.startswith("/"):
                return cur
            parts = cur.split("/")
            resolved_prefix: Optional[str] = None
            remainder: List[str] = []
            for idx in range(len(parts)):
                prefix = "/".join(parts[: idx + 1])
                st = self.get_file_state(prefix)
                if st is not None and st.kind == "symlink" and st.link_target:
                    target = st.link_target
                    if target.startswith("/"):
                        resolved_prefix = normalize_vfs_path(target, workspace_root=self.base.workspace_root)
                    else:
                        parent = posixpath.dirname(prefix)
                        joined = posixpath.join(parent, target) if parent else target
                        resolved_prefix = posixpath.normpath(joined)
                        if resolved_prefix == ".":
                            resolved_prefix = ""
                    remainder = parts[idx + 1 :]
                    break
            if resolved_prefix is None:
                return cur
            cur = posixpath.join(resolved_prefix, *remainder) if remainder else resolved_prefix
            if cur and not cur.startswith("/"):
                cur = posixpath.normpath(cur)
                if cur == ".":
                    cur = ""
        return cur

    def read_complete_lines(self, path: str) -> Tuple[List[str], str]:
        p = self.resolve_symlink(path)
        st = self.get_file_state(p)
        if st is None:
            raise MissingFileFault(p, "unseen_path", "not observed in trace or pinned git commit")
        if st.kind == "deleted":
            raise FileNotFoundError(f"No such file or directory: {p}")
        if st.kind == "partial":
            raise MissingFileFault(
                p, "partial_only", f"only {len(st.line_map)} sparse lines observed; full file not known"
            )
        if st.kind == "symlink":
            raise FileNotFoundError(f"Too many levels of symbolic links or dangling link: {p}")
        if st.kind == "binary":
            return (st.raw_bytes or b"").decode("utf-8", errors="replace").splitlines(), st.provenance
        return st.lines, st.provenance

    def read_line_range(self, path: str, start_1: int, end_1: int) -> Tuple[List[Tuple[int, str]], str]:
        p = self.resolve_symlink(path)
        st = self.get_file_state(p)
        if st is None:
            raise MissingFileFault(p, "unseen_path")
        if st.kind == "deleted":
            raise FileNotFoundError(f"No such file or directory: {p}")
        if st.kind == "symlink":
            raise FileNotFoundError(f"Too many levels of symbolic links or dangling link: {p}")
        if st.kind == "binary":
            lines = (st.raw_bytes or b"").decode("utf-8", errors="replace").splitlines()
            hi = min(end_1, len(lines))
            return [(i, lines[i - 1]) for i in range(max(1, start_1), hi + 1)], st.provenance
        if st.kind == "complete":
            hi = min(end_1, len(st.lines))
            return [(i, st.lines[i - 1]) for i in range(max(1, start_1), hi + 1)], st.provenance
        missing = [i for i in range(max(1, start_1), end_1 + 1) if i not in st.line_map]
        if missing:
            raise MissingFileFault(
                p, "partial_hole", f"requested lines {start_1}..{end_1}, missing {len(missing)} lines (first={missing[0]})"
            )
        return [(i, st.line_map[i]) for i in range(max(1, start_1), end_1 + 1)], st.provenance

    def write_complete_lines(self, path: str, lines: List[str], *, mode: Optional[int] = None) -> None:
        p = self.norm(path)
        eff_mode = mode
        if eff_mode is None:
            prev = self.get_file_state(p)
            if prev is not None and prev.mode is not None:
                eff_mode = prev.mode
        self.overlay[p] = FileState(kind="complete", lines=list(lines), provenance="branch_cow", mode=eff_mode)

    def write_symlink(self, path: str, target: str) -> None:
        p = self.norm(path)
        self.overlay[p] = FileState(kind="symlink", link_target=str(target), provenance="branch_cow")

    def write_binary(self, path: str, data: bytes, *, mode: Optional[int] = None) -> None:
        p = self.norm(path)
        eff_mode = mode
        if eff_mode is None:
            prev = self.get_file_state(p)
            if prev is not None and prev.mode is not None:
                eff_mode = prev.mode
        self.overlay[p] = FileState(kind="binary", raw_bytes=bytes(data), provenance="branch_cow", mode=eff_mode)

    def delete_file(self, path: str) -> None:
        p = self.norm(path)
        self.overlay[p] = FileState(kind="deleted", provenance="branch_cow")

    def list_dir(self, path: str = "") -> List[str]:
        d = self.resolve_symlink(path).strip("/")
        base_ents = self.base.list_dir(d)
        ents: Set[str] = set(base_ents) if base_ents is not None else set()
        pref = (d + "/") if d else ""
        for cd in self.created_dirs:
            if cd.startswith(pref):
                rest = cd[len(pref) :]
                if rest:
                    ents.add(rest.split("/", 1)[0])
        for fp, st in self.overlay.items():
            if fp.startswith(pref):
                rest = fp[len(pref) :]
                if not rest:
                    continue
                child = rest.split("/", 1)[0]
                if "/" not in rest and st.kind == "deleted":
                    ents.discard(child)
                elif st.kind != "deleted":
                    ents.add(child)
        if not ents and base_ents is None and d not in self.created_dirs and d != "":
            raise MissingFileFault(d, "unseen_dir", "directory listing not observed in trace or pinned git commit")
        return sorted(ents)

    def iter_known_files_under(self, path: str = "") -> List[str]:
        d = self.resolve_symlink(path).strip("/")
        pref = (d + "/") if d else ""
        found: Set[str] = set()
        if self.base.git_backing is not None:
            found.update(self.base.git_backing.list_files_under(d))
        if self.base.enable_host_disk_fallback and d:
            if not self.base.is_host_path_blocked(d):
                hp = self.base._resolve_host_path(d)
                if hp is not None and hp.is_dir():
                    for cur_p in hp.rglob("*"):
                        if not cur_p.is_file():
                            continue
                        rel_parts = cur_p.relative_to(hp).parts
                        if any(pt in (".git", "__pycache__", "node_modules", ".venv") for pt in rel_parts):
                            continue
                        fp = posixpath.join(d, *rel_parts)
                        if self.base.is_host_path_blocked(fp):
                            continue
                        found.add(fp)
        for fp, st in self.base.files.items():
            if fp.startswith(pref) and st.kind != "deleted":
                found.add(fp)
        for fp, st in self.overlay.items():
            if fp.startswith(pref):
                if st.kind == "deleted":
                    found.discard(fp)
                else:
                    found.add(fp)
        return sorted(found)
