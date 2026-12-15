"""Git Backing & Commit Reverse-Engineering Layer for Partial Observation Replay.

Discovers local git repositories under `workspace_root`, reverse-engineers each repo's exact
historical commit SHA at trace turn `branch_at_turn` (preventing post-turn future leakage!),
and serves lazy read-only `git show <sha>:<path>` / `git ls-tree` views with zero disk checkout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import posixpath
import re
import subprocess
from typing import Dict, List, Optional, Set, Tuple, Union

from .trace import ParsedTrace


@dataclass
class GitRepoPin:
    rel_root: str               # workspace-relative repo path (e.g. "app", "lib/core", ".")
    abs_root: Path
    commit_sha: Optional[str]   # None if repo did not yet exist (git init happened after branch_at_turn!)
    provenance: str             # "explicit_commit" | "explicit_log" | "parent_of_future_commit" | "snippet_match" | "timestamp_bound" | "head_fallback" | "head_fallback_lazy" | "pre_init"
    commit_turn: Optional[int] = None  # turn index when commit_sha was observed/created (0 if pre-trace)
    matched_snippets: int = 0
    # All verified (turn_idx, commit_sha) checkpoints created/observed during turns [0, branch_at_turn)
    commit_events: List[Tuple[int, str]] = field(default_factory=list)


def _run_git(repo_dir: Path, args: List[str], *, text: bool = True) -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=text,
            timeout=5.0,
            check=False,
        )
        if res.returncode != 0:
            return None
        return res.stdout
    except Exception:
        return None


def discover_local_git_repos(workspace_root: Union[str, Path], *, max_depth: int = 2) -> List[Tuple[str, Path]]:
    """Find local git repositories up to `max_depth` below `workspace_root`."""
    root = Path(workspace_root).resolve()
    found: List[Tuple[str, Path]] = []
    seen_abs: Set[Path] = set()
    skip = {".interaction", ".git", "__pycache__", "node_modules", ".venv"}

    def _scan(cur: Path, depth: int) -> None:
        if (cur / ".git").exists():
            rcur = cur.resolve()
            if rcur not in seen_abs:
                seen_abs.add(rcur)
                rel = "." if cur == root else cur.relative_to(root).as_posix()
                found.append((rel, cur))
            if cur != root:
                return
        if depth >= max_depth:
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for child in entries:
            if child.name in skip or child.name.startswith(".") or not child.is_dir() or child.is_symlink():
                continue
            _scan(child, depth + 1)

    _scan(root, 0)
    return found


def _discover_trace_referenced_repos(
    trace: ParsedTrace,
    workspace_root: Path,
    existing: List[Tuple[str, Path]],
) -> List[Tuple[str, Path]]:
    """Augment discovered local git repos with any explicitly referenced `git -C <dir>` / `cd <dir>` repos."""
    out = list(existing)
    seen_abs = {p.resolve() for _, p in out}
    candidates: Set[str] = set()
    for turn in trace.tool_turns:
        if turn.name != "exec_command":
            continue
        cmd = str(turn.arguments.get("cmd", ""))
        wd = str(turn.arguments.get("workdir") or "")
        if wd:
            candidates.add(wd)
        for m in re.finditer(r"(?:git\s+-C|cd)\s+([^\s;|&'\"$]+)", cmd):
            candidates.add(m.group(1).rstrip("/"))
    for cand in sorted(candidates):
        if not cand or cand.startswith("-"):
            continue
        expanded = os.path.expanduser(cand)
        try:
            p = (workspace_root / expanded).resolve() if not expanded.startswith("/") else Path(expanded).resolve()
            if p in seen_abs or not (p / ".git").exists():
                continue
        except OSError:
            continue
        try:
            rel = "." if p == workspace_root else p.relative_to(workspace_root).as_posix()
        except ValueError:
            rel = posixpath.normpath(expanded)
        seen_abs.add(p)
        out.append((rel, p))
    return out


_COMMIT_OUT_RE = re.compile(r"^\[[^\]]+\s+(?:\(root-commit\)\s+)?([0-9a-f]{7,40})\]", re.MULTILINE)
_ONELINE_RE = re.compile(r"^([0-9a-f]{7,40})\s+\S", re.MULTILINE)
_GIT_INIT_C_RE = re.compile(r"\bgit\s+-C\s+([^\s;|&'\"]+)\s+init\b")
_GIT_INIT_ARG_RE = re.compile(
    r"\bgit\s+init(?:\s+(?:-b\s+\S+|--initial-branch(?:=|\s+)\S+|-q|--quiet|--bare))*\s+([^\s;|&'\"-]+)"
)
_GIT_INIT_BARE_RE = re.compile(
    r"\bgit\s+init(?:\s+(?:-b\s+\S+|--initial-branch(?:=|\s+)\S+|-q|--quiet|--bare))*\s*(?:$|[;&|\n])"
)
_REMOTE_SSH_PREFIX_RE = re.compile(r"^\s*(?:set\s+-[a-z]+\s*;?\s*)*(?:timeout\s+\S+\s+)?ssh\b", re.MULTILINE)


def _verify_commit(repo_dir: Path, sha: str) -> Optional[str]:
    out = _run_git(repo_dir, ["rev-parse", "--verify", f"{sha}^{{commit}}"])
    return out.strip() if out else None


def _token_boundary_path_match(cmd: str, rel_root: str) -> bool:
    """Match `rel_root` as an exact path token (never matching `fin` inside `find` or `foo` inside `foo-bar`)."""
    esc = re.escape(rel_root)
    return bool(re.search(rf"(?:^|[\s'\"=;])(?:\./)?{esc}(?:$|[\s'\"/;&|])", cmd))


def _cmd_mentions_repo(cmd: str, rel_root: str, workdir: str = "") -> bool:
    if "git" not in cmd:
        return False
    wd = workdir.strip().strip("/")
    if wd and (wd == rel_root or wd.startswith(rel_root + "/")):
        return True
    if rel_root == ".":
        return True
    esc = re.escape(rel_root)
    if re.search(rf"(?:git\s+-C|cd)\s+['\"]?(?:\./)?{esc}/?['\"]?(?:$|[\s;&|])", cmd):
        return True
    return _token_boundary_path_match(cmd, rel_root)


def _cmd_inits_repo(cmd: str, rel_root: str, workdir: str = "") -> bool:
    """Return True only if `cmd` actually runs `git init` targeting `rel_root`."""
    wd = workdir.strip().strip("/")
    for m in _GIT_INIT_C_RE.finditer(cmd):
        t = posixpath.normpath(m.group(1).strip("'\"")).lstrip("./") or "."
        if t == rel_root:
            return True
    for m in _GIT_INIT_ARG_RE.finditer(cmd):
        t = posixpath.normpath(m.group(1).strip("'\"")).lstrip("./") or "."
        if t == rel_root:
            return True
    if _GIT_INIT_BARE_RE.search(cmd):
        if wd == rel_root or (rel_root == "." and not wd):
            return True
        esc = re.escape(rel_root)
        if re.search(rf"\bcd\s+['\"]?(?:\./)?{esc}/?['\"]?(?:$|[\s;&|])", cmd):
            return True
    return False


_READ_SNIPPET_CAT_RE = re.compile(r"^\s*(?:cat|head(?:\s+-n\s+\d+)?|tail(?:\s+-n\s+\d+)?)\s+([^\s|;&><'\"]+)")
_READ_SNIPPET_NL_RE = re.compile(r"^\s*nl\s+-ba\s+([^\s|;&><'\"]+)")
_READ_SNIPPET_SED_RE = re.compile(r"^\s*sed\s+-n\s+['\"][^'\"]+['\"]\s+([^\s|;&><'\"]+)")


def _infer_trace_upper_timestamp(
    trace: ParsedTrace,
    branch_at_turn: int,
    *,
    repo_roots: Optional[Sequence[Path]] = None,
) -> Optional[str]:
    """Infer a safe UTC ISO-8601 upper-bound timestamp for `branch_at_turn` (recorded/inferred ts or file mtime)."""
    from .timestamps import format_epoch_utc, infer_trace_timestamps

    for t in reversed(trace.tool_turns[: max(branch_at_turn, 1)]):
        ts = t.result_timestamp or t.timestamp
        if ts:
            return ts
    try:
        timeline = infer_trace_timestamps(
            trace,
            mode="retrospective",
            git_repo_roots=repo_roots,
            use_file_mtime=False,
        )
        rec = timeline.at_tool_turn(trace, branch_at_turn)
        if rec is not None and rec.t_est is not None:
            return format_epoch_utc(rec.t_est + 2.0)
    except Exception:
        pass
    try:
        if trace.path and Path(trace.path).is_file():
            mt = os.path.getmtime(trace.path) + 120.0
            return datetime.fromtimestamp(mt, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except OSError:
        pass
    return None


def _extract_observed_file_snippets(trace: ParsedTrace, rel_root: str, limit_turn: int) -> List[Tuple[str, str]]:
    """Collect `(repo_rel_path, snippet_line)` observations up to `limit_turn` from patches and file reads."""
    snippets: List[Tuple[str, str]] = []
    prefix = "" if rel_root == "." else (rel_root + "/")

    def _to_repo_rel(raw_path: str) -> Optional[str]:
        p = os.path.expanduser(raw_path.strip().strip("'\"")).lstrip("./")
        if not p or p.startswith("/"):
            return None
        if prefix:
            return p[len(prefix) :] if p.startswith(prefix) else None
        return p

    for turn in trace.tool_turns[:limit_turn]:
        if turn.name == "apply_patch":
            patch = str(turn.arguments.get("patch", ""))
            cur_p: Optional[str] = None
            for ln in patch.splitlines():
                if ln.startswith("*** Update File: "):
                    cur_p = _to_repo_rel(ln[len("*** Update File: ") :])
                elif ln.startswith("*** "):
                    cur_p = None
                elif cur_p and ln.startswith(" ") and len(ln.strip()) >= 16:
                    snippets.append((cur_p, ln[1:]))
                    if len(snippets) >= 24:
                        return snippets
        elif turn.name == "exec_command" and turn.output.exit_code in (None, 0):
            cmd = str(turn.arguments.get("cmd", "")).strip()
            body = turn.output.body or ""
            if not body:
                continue
            m_nl = _READ_SNIPPET_NL_RE.match(cmd)
            m_sed = _READ_SNIPPET_SED_RE.match(cmd)
            m_cat = _READ_SNIPPET_CAT_RE.match(cmd)
            rp = None
            if m_nl:
                rp = _to_repo_rel(m_nl.group(1))
            elif m_sed:
                rp = _to_repo_rel(m_sed.group(1))
            elif m_cat:
                rp = _to_repo_rel(m_cat.group(1))
            if rp:
                for ln in body.splitlines()[:60]:
                    txt = ln.split("\t", 1)[1] if (m_nl and "\t" in ln) else ln
                    if len(txt.strip()) >= 20 and not txt.strip().startswith("#"):
                        snippets.append((rp, txt))
                        if len(snippets) >= 24:
                            return snippets
                        break
    return snippets


def reverse_engineer_git_pins(
    trace: ParsedTrace,
    branch_at_turn: int,
    workspace_root: Union[str, Path],
    *,
    repos: Optional[List[Tuple[str, Path]]] = None,
    eager_unreferenced: bool = False,
) -> Dict[str, GitRepoPin]:
    """Reverse-engineer the exact commit SHA of each local git repo at `branch_at_turn`.

    Anti-leakage rules:
    1. If a repo's `git init` or verified `(root-commit)` occurred at `t_init >= branch_at_turn`,
       pin with `commit_sha=None, provenance="pre_init"`.
    2. If verified `git commit` / `git log` / `git rev-parse` SHAs appeared at turns `< branch_at_turn`,
       pin to the latest verified SHA and record all `commit_events`.
    3. If NO explicit SHA appeared before `branch_at_turn`, but a verified `git commit` occurred at
       `t_future >= branch_at_turn`, cap strictly at `first_future_commit^` (or `pre_init` if root).
    4. Otherwise bound upper SHA by trace timestamp (`--before=<ts>`) and snippet-match over up to 120 commits.
    """
    ws = Path(workspace_root).resolve()
    if repos is not None:
        repo_list = repos
    else:
        repo_list = _discover_trace_referenced_repos(trace, ws, discover_local_git_repos(ws))
    pins: Dict[str, GitRepoPin] = {}
    all_repo_roots = [abs_r for _, abs_r in repo_list]
    cached_ts_bound: Optional[Tuple[Optional[str]]] = None

    mentioned_blobs: List[str] = []
    for turn in trace.tool_turns:
        if turn.name == "exec_command":
            mentioned_blobs.append(str(turn.arguments.get("cmd", "")))
            wd = str(turn.arguments.get("workdir") or "")
            if wd:
                mentioned_blobs.append(wd)
        elif turn.name == "apply_patch":
            mentioned_blobs.append(str(turn.arguments.get("patch", "")))
    trace_text = "\n".join(mentioned_blobs)

    for rel_root, abs_root in repo_list:
        if not eager_unreferenced and rel_root != "." and rel_root not in trace_text:
            pins[rel_root] = GitRepoPin(rel_root, abs_root, None, "head_fallback_lazy", commit_turn=0)
            continue

        init_turn: Optional[int] = None
        latest_explicit_sha: Optional[str] = None
        latest_explicit_prov = ""
        latest_explicit_turn: Optional[int] = None
        commit_events: List[Tuple[int, str]] = []
        first_future_commit_sha: Optional[str] = None

        for turn in trace.tool_turns:
            if turn.name != "exec_command":
                continue
            cmd = str(turn.arguments.get("cmd", ""))
            wd = str(turn.arguments.get("workdir") or "")
            if not _cmd_mentions_repo(cmd, rel_root, wd):
                continue
            if _REMOTE_SSH_PREFIX_RE.search(cmd) and f"-C {rel_root}" not in cmd:
                continue
            body = turn.output.body or ""

            is_root_commit_here = False
            if "(root-commit)" in body:
                for m in _COMMIT_OUT_RE.finditer(body):
                    if _verify_commit(abs_root, m.group(1)):
                        is_root_commit_here = True
                        break
            if _cmd_inits_repo(cmd, rel_root, wd) or is_root_commit_here:
                if init_turn is None:
                    init_turn = turn.turn_idx

            turn_commit_sha: Optional[str] = None
            for m in _COMMIT_OUT_RE.finditer(body):
                full = _verify_commit(abs_root, m.group(1))
                if full:
                    turn_commit_sha = full

            turn_log_sha: Optional[str] = None
            if re.search(r"\bgit\b.*\b(log|rev-parse)\b", cmd) and "--reverse" not in cmd:
                for m in _ONELINE_RE.finditer(body):
                    full = _verify_commit(abs_root, m.group(1))
                    if full:
                        turn_log_sha = full
                        break
                if turn_log_sha is None:
                    for ln in body.splitlines()[:3]:
                        tok = ln.strip()
                        if re.fullmatch(r"[0-9a-f]{7,40}", tok):
                            full = _verify_commit(abs_root, tok)
                            if full:
                                turn_log_sha = full
                                break

            if turn.turn_idx >= branch_at_turn:
                if first_future_commit_sha is None:
                    if turn_commit_sha is not None:
                        first_future_commit_sha = turn_commit_sha
                    elif re.search(r"\bgit\b.*\bcommit\b", cmd) and turn_log_sha is not None:
                        first_future_commit_sha = turn_log_sha
                continue

            if turn_commit_sha is not None:
                latest_explicit_sha = turn_commit_sha
                latest_explicit_prov = "explicit_commit"
                latest_explicit_turn = turn.turn_idx
                commit_events.append((turn.turn_idx, turn_commit_sha))
            elif turn_log_sha is not None:
                latest_explicit_sha = turn_log_sha
                latest_explicit_prov = "explicit_commit" if re.search(r"\bgit\b.*\bcommit\b", cmd) else "explicit_log"
                latest_explicit_turn = turn.turn_idx
                if re.search(r"\bgit\b.*\bcommit\b", cmd):
                    commit_events.append((turn.turn_idx, turn_log_sha))

        if init_turn is not None and init_turn >= branch_at_turn:
            pins[rel_root] = GitRepoPin(rel_root, abs_root, None, "pre_init")
            continue
        if init_turn is not None and init_turn < branch_at_turn and latest_explicit_sha is None:
            pins[rel_root] = GitRepoPin(rel_root, abs_root, None, "pre_init")
            continue

        if latest_explicit_sha is not None:
            pins[rel_root] = GitRepoPin(
                rel_root,
                abs_root,
                latest_explicit_sha,
                latest_explicit_prov,
                commit_turn=latest_explicit_turn,
                commit_events=commit_events,
            )
            continue

        upper_sha: Optional[str] = None
        upper_prov = "head_fallback"
        if first_future_commit_sha is not None:
            parent_sha = _verify_commit(abs_root, f"{first_future_commit_sha}^")
            if parent_sha is None:
                pins[rel_root] = GitRepoPin(rel_root, abs_root, None, "pre_init")
                continue
            upper_sha = parent_sha
            upper_prov = "parent_of_future_commit"
        else:
            if cached_ts_bound is None:
                cached_ts_bound = (_infer_trace_upper_timestamp(trace, branch_at_turn, repo_roots=all_repo_roots),)
            ts_bound = cached_ts_bound[0]
            ts_sha: Optional[str] = None
            if ts_bound:
                out_ts = _run_git(abs_root, ["rev-list", "-n", "1", f"--before={ts_bound}", "HEAD"])
                if out_ts and out_ts.strip():
                    ts_sha = _verify_commit(abs_root, out_ts.strip().splitlines()[0])
            if ts_sha is not None:
                upper_sha = ts_sha
                upper_prov = "timestamp_bound"
            else:
                upper_sha = _verify_commit(abs_root, "HEAD")

        snippets = _extract_observed_file_snippets(trace, rel_root, branch_at_turn)
        if snippets and upper_sha:
            log_out = _run_git(abs_root, ["log", "--format=%H", "-n", "120", upper_sha]) or ""
            cand_shas = [s.strip() for s in log_out.splitlines() if s.strip()]
            best_sha = upper_sha
            best_hits = -1
            for sha in cand_shas:
                hits = 0
                cache_f: Dict[str, str] = {}
                for rp, line_txt in snippets[:12]:
                    if rp not in cache_f:
                        cache_f[rp] = _run_git(abs_root, ["show", f"{sha}:{rp}"]) or ""
                    if line_txt in cache_f[rp]:
                        hits += 1
                if hits > best_hits:
                    best_hits = hits
                    best_sha = sha
                    if hits == min(len(snippets), 12):
                        break
            if best_hits > 0:
                pins[rel_root] = GitRepoPin(
                    rel_root,
                    abs_root,
                    best_sha,
                    "snippet_match",
                    commit_turn=0,
                    matched_snippets=best_hits,
                )
                continue

        pins[rel_root] = GitRepoPin(rel_root, abs_root, upper_sha, upper_prov, commit_turn=0)
    return pins


class GitBacking:
    """Lazy read-only multi-repo git backing store (`git show <sha>:<subpath>` with LRU caching)."""

    def __init__(self, workspace_root: Union[str, Path], pins: Dict[str, GitRepoPin]) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.pins = pins
        self._ordered_roots = sorted(
            [r for r, p in pins.items() if p.commit_sha is not None or p.provenance == "head_fallback_lazy"],
            key=lambda s: (0 if s == "." else len(s)),
            reverse=True,
        )
        self._file_cache: Dict[Tuple[str, str], Optional[str]] = {}
        self._commit_file_cache: Dict[Tuple[str, str, str], Optional[str]] = {}
        self._committed_paths_cache: Dict[Tuple[str, str], Set[str]] = {}
        self._tree_cache: Dict[str, Set[str]] = {}
        self._head_tree_cache: Dict[str, Set[str]] = {}

    def _ensure_pin_resolved(self, pin: GitRepoPin) -> Optional[str]:
        if pin.commit_sha is None and pin.provenance == "head_fallback_lazy":
            pin.commit_sha = _verify_commit(pin.abs_root, "HEAD")
            pin.provenance = "head_fallback"
        return pin.commit_sha

    def read_file_at_commit(self, rel_root: str, commit_sha: str, subpath: str) -> Optional[str]:
        pin = self.pins.get(rel_root)
        if pin is None:
            return None
        key = (rel_root, commit_sha, subpath)
        if key not in self._commit_file_cache:
            self._commit_file_cache[key] = _run_git(pin.abs_root, ["show", f"{commit_sha}:{subpath}"])
        return self._commit_file_cache[key]

    def committed_files_in(self, rel_root: str, commit_sha: str) -> Set[str]:
        pin = self.pins.get(rel_root)
        if pin is None:
            return set()
        key = (rel_root, commit_sha)
        if key not in self._committed_paths_cache:
            out = _run_git(
                pin.abs_root,
                ["diff-tree", "--no-commit-id", "--name-only", "-r", "--root", commit_sha],
            ) or ""
            pref = "" if rel_root == "." else (rel_root + "/")
            self._committed_paths_cache[key] = {
                pref + ln.strip() for ln in out.splitlines() if ln.strip()
            }
        return self._committed_paths_cache[key]

    def parent_commit(self, rel_root: str, commit_sha: str) -> Optional[str]:
        pin = self.pins.get(rel_root)
        if pin is None:
            return None
        return _verify_commit(pin.abs_root, f"{commit_sha}^")

    def resolve_repo(self, norm_path: str) -> Optional[Tuple[GitRepoPin, str]]:
        p = norm_path.strip("/")
        for r in self._ordered_roots:
            if r == ".":
                pin = self.pins[r]
                return (pin, p) if self._ensure_pin_resolved(pin) is not None else None
            if p == r:
                pin = self.pins[r]
                return (pin, "") if self._ensure_pin_resolved(pin) is not None else None
            if p.startswith(r + "/"):
                pin = self.pins[r]
                return (pin, p[len(r) + 1 :]) if self._ensure_pin_resolved(pin) is not None else None
        return None

    def _get_tree_files(self, pin: GitRepoPin) -> Set[str]:
        sha = self._ensure_pin_resolved(pin)
        assert sha is not None
        if pin.rel_root not in self._tree_cache:
            out = _run_git(pin.abs_root, ["ls-tree", "-r", "--name-only", sha]) or ""
            self._tree_cache[pin.rel_root] = {ln.strip() for ln in out.splitlines() if ln.strip()}
        return self._tree_cache[pin.rel_root]

    def _get_head_tree_files(self, pin: GitRepoPin) -> Set[str]:
        if pin.rel_root not in self._head_tree_cache:
            out = _run_git(pin.abs_root, ["ls-tree", "-r", "--name-only", "HEAD"]) or ""
            self._head_tree_cache[pin.rel_root] = {ln.strip() for ln in out.splitlines() if ln.strip()}
        return self._head_tree_cache[pin.rel_root]

    def blocks_host_disk_fallback(self, norm_path: str) -> bool:
        """True if reading `norm_path` from host disk would violate a historical commit pin."""
        p = norm_path.strip("/")
        if not p or p.startswith("/"):
            return False
        all_roots = sorted(self.pins.keys(), key=lambda s: (0 if s == "." else len(s)), reverse=True)
        for r in all_roots:
            if r == ".":
                sub = p
            elif p == r:
                sub = ""
            elif p.startswith(r + "/"):
                sub = p[len(r) + 1 :]
            else:
                continue
            pin = self.pins[r]
            if pin.provenance == "pre_init":
                return True
            if pin.provenance == "head_fallback_lazy":
                return False
            if pin.commit_sha is not None and sub:
                if sub in self._get_tree_files(pin):
                    return True
                if sub in self._get_head_tree_files(pin):
                    return True
            return False
        return False

    def file_exists(self, norm_path: str) -> bool:
        res = self.resolve_repo(norm_path)
        if res is None:
            return False
        pin, sub = res
        return bool(sub) and (sub in self._get_tree_files(pin))

    def read_file(self, norm_path: str) -> Optional[str]:
        res = self.resolve_repo(norm_path)
        if res is None:
            return None
        pin, sub = res
        if not sub or sub not in self._get_tree_files(pin):
            return None
        key = (pin.rel_root, sub)
        if key not in self._file_cache:
            self._file_cache[key] = _run_git(pin.abs_root, ["show", f"{pin.commit_sha}:{sub}"])
        return self._file_cache[key]

    def blob_is_executable(self, norm_path: str) -> bool:
        res = self.resolve_repo(norm_path)
        if res is None:
            return False
        pin, sub = res
        if not sub or pin.commit_sha is None:
            return False
        out = _run_git(pin.abs_root, ["ls-tree", pin.commit_sha, "--", sub]) or ""
        return out.startswith("100755 ")

    def list_dir(self, norm_dir: str) -> Optional[List[str]]:
        res = self.resolve_repo(norm_dir)
        if res is None:
            return None
        pin, sub = res
        all_files = self._get_tree_files(pin)
        prefix = (sub + "/") if sub else ""
        children: Set[str] = set()
        for f in all_files:
            if f.startswith(prefix):
                rest = f[len(prefix) :]
                if rest:
                    children.add(rest.split("/", 1)[0])
        return sorted(children) if children else None

    def list_files_under(self, norm_dir: str) -> List[str]:
        res = self.resolve_repo(norm_dir)
        if res is None:
            return []
        pin, sub = res
        all_files = self._get_tree_files(pin)
        prefix = (sub + "/") if sub else ""
        repo_pref = "" if pin.rel_root == "." else (pin.rel_root + "/")
        return sorted(repo_pref + f for f in all_files if f.startswith(prefix))

    def log_oneline(self, rel_root: str, n: int = 10) -> Optional[str]:
        pin = self.pins.get(rel_root)
        if pin is None:
            return None
        sha = self._ensure_pin_resolved(pin)
        if sha is None:
            return None
        return _run_git(pin.abs_root, ["log", "--oneline", f"-n{n}", sha])
