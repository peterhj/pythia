"""Ephemeral sandbox hydration, cached pin-safe `.git` archives, and isolated subprocess execution."""
from __future__ import annotations

import atexit
import os
from pathlib import Path
import posixpath
import re
import shutil
import signal
import subprocess
import tempfile
from typing import Callable, Dict, List, Optional, Set, Tuple

from .repro import (
    ResolvedRepro,
    apply_deterministic_mtimes,
    build_bwrap_argv,
    write_date_shim,
    write_sleep_shim,
)
from .vfs import CoWBranch, FileState

# Thresholds at which clean, unmutated host dirs/files auto-escalate from copying
# into tmp_root to O(1) read-only bwrap bind mounts (no silent truncation or skipping).
_RO_BIND_ESCALATE_FILES = 500
_RO_BIND_ESCALATE_BYTES = 32 * 1024 * 1024
_RO_BIND_ESCALATE_FILE_BYTES = 4 * 1024 * 1024

# Process-wide read-only template cache for `git archive <sha>` extractions.
_GIT_ARCHIVE_CACHE_ROOT: Optional[Path] = None
_GIT_ARCHIVE_CACHE: Dict[Tuple[str, str, int], Path] = {}


def cleanup_git_archive_cache() -> None:
    global _GIT_ARCHIVE_CACHE_ROOT
    if _GIT_ARCHIVE_CACHE_ROOT is not None:
        shutil.rmtree(_GIT_ARCHIVE_CACHE_ROOT, ignore_errors=True)
        _GIT_ARCHIVE_CACHE_ROOT = None
        _GIT_ARCHIVE_CACHE.clear()


atexit.register(cleanup_git_archive_cache)


def restore_child_signals() -> None:
    """Restore SIGINT/SIGTERM to SIG_DFL in child processes (nohup/background workers set SIG_IGN)."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def init_pinsafe_git_dir(dest: Path, abs_root: Path, commit_sha: str) -> None:
    """Synthesize a lightweight pin-safe `.git` inside `dest` strictly at `commit_sha`.

    Uses `.git/objects/info/alternates` pointing read-only to the host repo's object store (zero extra disk,
    zero host `.git` mutation) and sets detached `HEAD` to `commit_sha` with NO future refs/branches/tags.
    """
    try:
        r = subprocess.run(
            ["git", "-C", str(abs_root), "rev-parse", "--git-common-dir"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
            check=False,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return
        common_raw = r.stdout.strip()
        common_dir = Path(common_raw) if Path(common_raw).is_absolute() else (abs_root / common_raw)
        obj_dir = (common_dir / "objects").resolve()
        if not obj_dir.is_dir():
            return
        subprocess.run(
            ["git", "-C", str(dest), "init", "-q"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
            check=True,
        )
        alt_file = dest / ".git" / "objects" / "info" / "alternates"
        alt_file.parent.mkdir(parents=True, exist_ok=True)
        alt_file.write_text(str(obj_dir) + "\n", encoding="utf-8")
        (dest / ".git" / "HEAD").write_text(commit_sha.strip() + "\n", encoding="utf-8")
        cfg_path = dest / ".git" / "config"
        with open(cfg_path, "a", encoding="utf-8") as cf:
            cf.write("\n[user]\n\tname = Replay Sandbox\n\temail = replay@local\n")
        subprocess.run(
            ["git", "-C", str(dest), "read-tree", "HEAD"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30.0,
            check=False,
        )
        subprocess.run(
            ["git", "-C", str(dest), "update-index", "--refresh", "-q"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30.0,
            check=False,
        )
    except Exception:
        shutil.rmtree(dest / ".git", ignore_errors=True)


def get_cached_git_archive(abs_root: Path, commit_sha: str, *, mtime_epoch: int = 0) -> Path:
    global _GIT_ARCHIVE_CACHE_ROOT
    key = (str(abs_root.resolve()), commit_sha, int(mtime_epoch))
    cached = _GIT_ARCHIVE_CACHE.get(key)
    if cached is not None and cached.is_dir():
        return cached
    if _GIT_ARCHIVE_CACHE_ROOT is None:
        _GIT_ARCHIVE_CACHE_ROOT = Path(tempfile.mkdtemp(prefix="por_gitcache_"))
    dest = _GIT_ARCHIVE_CACHE_ROOT / f"{len(_GIT_ARCHIVE_CACHE):04d}_{commit_sha[:12]}"
    dest.mkdir(parents=True, exist_ok=True)
    p_arch = subprocess.Popen(
        ["git", "-C", str(abs_root), "archive", commit_sha],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    p_tar = subprocess.Popen(
        ["tar", "-x", "-C", str(dest)],
        stdin=p_arch.stdout,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert p_arch.stdout is not None
    p_arch.stdout.close()
    p_tar.wait(timeout=60.0)
    p_arch.wait(timeout=60.0)
    if mtime_epoch > 0:
        apply_deterministic_mtimes(dest, mtime_epoch)
    init_pinsafe_git_dir(dest, abs_root, commit_sha)
    _GIT_ARCHIVE_CACHE[key] = dest
    return dest


def _scan_tree_files_and_symlinks(
    root: Path,
    *,
    skip_parts: Set[str] = frozenset(),
    skip_prefix: str = "",
) -> Tuple[Dict[str, Tuple[int, int, int]], Dict[str, str]]:
    """Walk `root` without following directory symlinks; return regular-file metadata and symlink targets."""
    file_meta: Dict[str, Tuple[int, int, int]] = {}
    symlinks: Dict[str, str] = {}
    if not root.is_dir():
        return file_meta, symlinks
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dir_p = Path(dirpath)
        rel_dir = dir_p.relative_to(root).as_posix()
        if rel_dir == ".":
            rel_dir = ""
        kept_dirs: List[str] = []
        for dname in dirnames:
            if dname in skip_parts:
                continue
            full_d = dir_p / dname
            rel_d = f"{rel_dir}/{dname}" if rel_dir else dname
            if skip_prefix and rel_d.startswith(skip_prefix):
                continue
            if full_d.is_symlink():
                try:
                    symlinks[rel_d] = os.readlink(full_d)
                except OSError:
                    pass
            else:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            if fname in skip_parts:
                continue
            full_f = dir_p / fname
            rel_f = f"{rel_dir}/{fname}" if rel_dir else fname
            if skip_prefix and rel_f.startswith(skip_prefix):
                continue
            try:
                if full_f.is_symlink():
                    symlinks[rel_f] = os.readlink(full_f)
                elif full_f.is_file():
                    st = full_f.stat()
                    file_meta[rel_f] = (st.st_mtime_ns, st.st_size, st.st_mode & 0o777)
            except OSError:
                pass
    return file_meta, symlinks


def hydrate_sandbox_workspace(
    branch: CoWBranch,
    tmp_root: Path,
    cmd: str,
    *,
    hist_epoch: int = 0,
    ext_root: Optional[Path] = None,
    hydrate_hint: str = "",
    allow_ro_bind: bool = False,
    ro_bind_dirs: Optional[List[str]] = None,
    ro_bind_files: Optional[List[str]] = None,
    note_provenance: Optional[Callable[[str], None]] = None,
) -> Tuple[Set[str], List[Tuple[str, str]]]:
    """Materialize pinned git repo(s) + BaseVFS + CoWBranch into `tmp_root` with zero host mutation."""
    gb = branch.base.git_backing
    materialized: Set[str] = set()
    ext_rewrites: List[Tuple[str, str]] = []
    ws_root = Path(branch.base.workspace_root) if branch.base.workspace_root else None
    scan_text = f"{cmd}\n{hydrate_hint}" if hydrate_hint else cmd

    raw_tokens: Set[str] = set(re.findall(r"[A-Za-z0-9_./-]+", scan_text))
    if branch.cwd:
        raw_tokens.add(branch.cwd)
    extra_scan_targets: Set[str] = set()
    host_symlinks_to_create: Dict[str, str] = {}

    _ROOT_LIST_RE = re.compile(
        r"(?:\blistdir\b|\biterdir\b|\bscandir\b|\bglob\b|\bwalk\b|\bls\b|\bfind\b|\brg\b|\bgrep\b)"
        r"|['\"]\.['\"]"
    )
    wants_root_entries = bool(branch.cwd == "" and _ROOT_LIST_RE.search(scan_text))

    def _resolve_ws_symlink_target(rel_link: str, target: str) -> Optional[str]:
        if ws_root is None:
            return None
        if target.startswith("/"):
            ws_abs = str(ws_root.resolve()).rstrip("/")
            t_norm = posixpath.normpath(target)
            if t_norm == ws_abs:
                return ""
            if t_norm.startswith(ws_abs + "/"):
                return t_norm[len(ws_abs) + 1 :]
            return None
        parent = posixpath.dirname(rel_link)
        joined = posixpath.join(parent, target) if parent else target
        norm = posixpath.normpath(joined)
        if norm == "." or norm.startswith(".."):
            return None
        return norm

    if branch.base.enable_host_disk_fallback and ws_root is not None:
        # Discover mentioned symlinks first so symlinked git repos (e.g. vllm-0.32 -> vllm)
        # also hydrate their targets at the pinned revision.
        pending = list(sorted(raw_tokens))
        seen_links: Set[str] = set()
        while pending:
            tok = pending.pop(0)
            if tok.startswith("/") or tok.startswith("-") or ".." in tok.split("/"):
                continue
            cand = tok.strip("./")
            if not cand or cand in seen_links or branch.base.is_host_path_blocked(cand):
                continue
            if any(len(part) > 255 for part in cand.split("/")):
                continue
            seen_links.add(cand)
            hp = ws_root / cand
            try:
                if hp.is_symlink():
                    target = os.readlink(hp)
                    host_symlinks_to_create[cand] = target
                    resolved = _resolve_ws_symlink_target(cand, target)
                    if resolved and not branch.base.is_host_path_blocked(resolved):
                        extra_scan_targets.add(resolved)
                        raw_tokens.add(resolved)
                        pending.append(resolved)
            except OSError:
                continue

    if gb is not None:
        repos_to_hydrate: Set[str] = set()
        effective_scan = scan_text + ("\n" + "\n".join(sorted(extra_scan_targets)) if extra_scan_targets else "")
        for rel_root, pin in gb.pins.items():
            if pin.commit_sha is None:
                continue
            if rel_root == ".":
                repos_to_hydrate.add(rel_root)
            elif (
                rel_root in effective_scan
                or str(pin.abs_root) in effective_scan
                or branch.cwd == rel_root
                or branch.cwd.startswith(rel_root + "/")
                or any(fp.startswith(rel_root + "/") for fp in branch.overlay)
            ):
                repos_to_hydrate.add(rel_root)
        for idx_r, rel_root in enumerate(sorted(repos_to_hydrate)):
            pin = gb.pins[rel_root]
            assert pin.commit_sha is not None
            tracked = gb.list_files_under(rel_root)
            is_external = rel_root.startswith("/") or rel_root.startswith("..")
            if is_external and ext_root is not None:
                ext_dest = ext_root / f"ext_{idx_r}"
                ext_dest.mkdir(parents=True, exist_ok=True)
                src_cache = get_cached_git_archive(pin.abs_root, pin.commit_sha, mtime_epoch=hist_epoch)
                shutil.copytree(src_cache, ext_dest, dirs_exist_ok=True, symlinks=True)
                ext_rewrites.append((rel_root.rstrip("/"), str(ext_dest)))
                abs_s = str(pin.abs_root).rstrip("/")
                if abs_s != rel_root.rstrip("/"):
                    ext_rewrites.append((abs_s, str(ext_dest)))
            elif not is_external:
                dest = tmp_root if rel_root == "." else (tmp_root / rel_root)
                dest.mkdir(parents=True, exist_ok=True)
                src_cache = get_cached_git_archive(pin.abs_root, pin.commit_sha, mtime_epoch=hist_epoch)
                shutil.copytree(src_cache, dest, dirs_exist_ok=True, symlinks=True)
                materialized.update(tracked)

    def _place_symlink(dst: Path, target: str) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        os.symlink(target, dst)

    def _can_ro_bind_dir(rel_dir: str) -> bool:
        if not allow_ro_bind or ro_bind_dirs is None or ws_root is None:
            return False
        pref = rel_dir.rstrip("/") + "/"
        if branch.base.is_host_path_blocked(rel_dir):
            return False
        for bp in branch.base.blocked_host_paths:
            if bp == rel_dir or bp.startswith(pref):
                return False
        if gb is not None:
            for pin_root, pin in gb.pins.items():
                if pin.commit_sha is None and pin.provenance != "pre_init":
                    continue
                p_clean = pin_root.strip("/")
                if p_clean == "." or p_clean == rel_dir or p_clean.startswith(pref) or rel_dir.startswith(p_clean + "/"):
                    return False
        for fp, st in branch.base.files.items():
            if (fp == rel_dir or fp.startswith(pref)) and (
                st.kind in ("deleted", "symlink")
                or st.provenance not in ("trace_fwd", "host_disk_ro")
            ):
                return False
        for fp in branch.overlay:
            if fp == rel_dir or fp.startswith(pref):
                return False
        return True

    def _can_ro_bind_file(rel_file: str) -> bool:
        if not allow_ro_bind or ro_bind_files is None or ws_root is None:
            return False
        if branch.base.is_host_path_blocked(rel_file):
            return False
        if gb is not None:
            for pin_root, pin in gb.pins.items():
                if pin.commit_sha is None and pin.provenance != "pre_init":
                    continue
                p_clean = pin_root.strip("/")
                if p_clean == "." or rel_file == p_clean or rel_file.startswith(p_clean + "/"):
                    return False
        base_st = branch.base.files.get(rel_file)
        if base_st is not None and (
            base_st.kind in ("deleted", "symlink", "binary")
            or base_st.provenance not in ("trace_fwd", "host_disk_ro")
        ):
            return False
        if rel_file in branch.overlay:
            return False
        return True

    def _hydrate_host_file(rel_file: str, src_p: Path) -> None:
        sz = src_p.stat().st_size
        if sz > _RO_BIND_ESCALATE_FILE_BYTES and _can_ro_bind_file(rel_file):
            assert ro_bind_files is not None
            mp = tmp_root / rel_file
            mp.parent.mkdir(parents=True, exist_ok=True)
            if mp.is_symlink():
                mp.unlink()
            mp.touch()
            ro_bind_files.append(rel_file)
            materialized.add(rel_file)
            if note_provenance is not None:
                note_provenance("host_disk_ro")
            return
        dst = tmp_root / rel_file
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src_p.read_bytes())
        try:
            os.chmod(dst, src_p.stat().st_mode & 0o777)
        except OSError:
            pass
        materialized.add(rel_file)
        if note_provenance is not None:
            note_provenance("host_disk_ro")

    def _exceeds_fast_copy_threshold(hp: Path) -> bool:
        n_files = 0
        n_bytes = 0
        try:
            for dirpath, dirnames, filenames in os.walk(hp, followlinks=False):
                dirnames[:] = [
                    d for d in dirnames
                    if d not in (".git", "__pycache__", "node_modules", ".venv")
                ]
                for fname in filenames:
                    n_files += 1
                    if n_files > _RO_BIND_ESCALATE_FILES:
                        return True
                    try:
                        n_bytes += (Path(dirpath) / fname).lstat().st_size
                    except OSError:
                        pass
                    if n_bytes > _RO_BIND_ESCALATE_BYTES:
                        return True
        except OSError:
            return False
        return False

    if branch.base.enable_host_disk_fallback and ws_root is not None:
        if wants_root_entries:
            try:
                for child in ws_root.iterdir():
                    cname = child.name
                    if cname.startswith(".") or cname.endswith("._private") or cname in ("__pycache__", "node_modules", ".venv"):
                        continue
                    if branch.base.is_host_path_blocked(cname):
                        continue
                    if gb is not None and cname in gb.pins:
                        continue
                    if child.is_symlink():
                        host_symlinks_to_create.setdefault(cname, os.readlink(child))
                    elif child.is_file():
                        if cname not in raw_tokens:
                            try:
                                _hydrate_host_file(cname, child)
                            except OSError:
                                pass
                    elif child.is_dir():
                        # For unmentioned top-level dirs discovered only via root listing,
                        # use O(1) read-only bwrap bind mounts rather than copying gigabytes.
                        if cname not in raw_tokens and _can_ro_bind_dir(cname):
                            assert ro_bind_dirs is not None
                            (tmp_root / cname).mkdir(parents=True, exist_ok=True)
                            ro_bind_dirs.append(cname)
            except OSError:
                pass
        for rel_link, target in host_symlinks_to_create.items():
            try:
                _place_symlink(tmp_root / rel_link, target)
                if note_provenance is not None:
                    note_provenance("host_disk_ro")
            except OSError:
                pass

        dir_cands: List[Tuple[str, Path]] = []
        # Pass 1: hydrate directly-named files first.
        for tok in sorted(raw_tokens):
            if tok.startswith("/") or tok.startswith("-") or ".." in tok.split("/"):
                continue
            cand = tok.strip("./")
            if not cand or branch.base.is_host_path_blocked(cand):
                continue
            if any(len(part) > 255 for part in cand.split("/")):
                continue
            if cand in host_symlinks_to_create:
                continue
            hp = ws_root / cand
            try:
                is_file = hp.is_file()
                is_dir = False if is_file else hp.is_dir()
            except OSError:
                continue
            if is_file and cand not in materialized:
                try:
                    _hydrate_host_file(cand, hp)
                except OSError:
                    pass
            elif is_dir and not (gb is not None and cand in gb.pins and gb.pins[cand].commit_sha is not None):
                dir_cands.append((cand, hp))

        # Pass 2: hydrate directly-named directories completely — auto-escalating large
        # clean directories to O(1) read-only bwrap bind mounts rather than truncating.
        if dir_cands:
            for cand, hp in dir_cands:
                (tmp_root / cand).mkdir(parents=True, exist_ok=True)
                if _can_ro_bind_dir(cand) and _exceeds_fast_copy_threshold(hp):
                    assert ro_bind_dirs is not None
                    ro_bind_dirs.append(cand)
                    if note_provenance is not None:
                        note_provenance("host_disk_ro")
                    continue
                try:
                    for dirpath, dirnames, filenames in os.walk(hp, followlinks=False):
                        dir_p = Path(dirpath)
                        kept_sub: List[str] = []
                        for dname in sorted(dirnames):
                            if dname in (".git", "__pycache__", "node_modules", ".venv"):
                                continue
                            sub_d = dir_p / dname
                            rel_d = sub_d.relative_to(ws_root).as_posix()
                            if branch.base.is_host_path_blocked(rel_d):
                                continue
                            if gb is not None and rel_d in gb.pins:
                                continue
                            if sub_d.is_symlink():
                                try:
                                    _place_symlink(tmp_root / rel_d, os.readlink(sub_d))
                                except OSError:
                                    pass
                            else:
                                kept_sub.append(dname)
                        dirnames[:] = kept_sub
                        for fname in sorted(filenames):
                            sub_p = dir_p / fname
                            rel_sub = sub_p.relative_to(ws_root).as_posix()
                            if rel_sub in materialized or branch.base.is_host_path_blocked(rel_sub):
                                continue
                            try:
                                if sub_p.is_symlink():
                                    _place_symlink(tmp_root / rel_sub, os.readlink(sub_p))
                                    if note_provenance is not None:
                                        note_provenance("host_disk_ro")
                                elif sub_p.is_file():
                                    _hydrate_host_file(rel_sub, sub_p)
                            except OSError:
                                pass
                except OSError:
                    pass

        # Also materialize top-level workspace symlinks whose targets exist in tmp_root.
        try:
            for child in ws_root.iterdir():
                if child.is_symlink() and child.name not in host_symlinks_to_create:
                    if branch.base.is_host_path_blocked(child.name):
                        continue
                    target = os.readlink(child)
                    resolved = _resolve_ws_symlink_target(child.name, target)
                    if resolved and (tmp_root / resolved).exists():
                        _place_symlink(tmp_root / child.name, target)
        except OSError:
            pass

    ro_prefixes = tuple(d.rstrip("/") + "/" for d in (ro_bind_dirs or ()))
    ro_file_set = set(ro_bind_files or ())

    def _apply_map(file_map: Dict[str, FileState]) -> None:
        for fp, st in file_map.items():
            if not fp or fp.startswith("/") or ".." in fp.split("/"):
                continue
            if ro_prefixes and any(fp.startswith(pref) for pref in ro_prefixes):
                continue
            if fp in ro_file_set:
                continue
            dest_p = tmp_root / fp
            if st.kind == "deleted":
                if dest_p.is_symlink() or dest_p.is_file():
                    dest_p.unlink()
                materialized.discard(fp)
            elif st.kind == "symlink" and st.link_target is not None:
                _place_symlink(dest_p, st.link_target)
            elif st.kind == "binary" and st.raw_bytes is not None:
                dest_p.parent.mkdir(parents=True, exist_ok=True)
                if dest_p.is_symlink():
                    dest_p.unlink()
                dest_p.write_bytes(st.raw_bytes)
                if st.mode is not None:
                    try:
                        os.chmod(dest_p, st.mode)
                    except OSError:
                        pass
                materialized.add(fp)
            elif st.kind == "complete":
                dest_p.parent.mkdir(parents=True, exist_ok=True)
                if dest_p.is_symlink():
                    dest_p.unlink()
                dest_p.write_text(st.to_text(), encoding="utf-8")
                if st.mode is not None:
                    try:
                        os.chmod(dest_p, st.mode)
                    except OSError:
                        pass
                materialized.add(fp)

    _apply_map(branch.base.files)
    _apply_map(branch.overlay)
    for cd in branch.created_dirs:
        if cd and not cd.startswith("/") and ".." not in cd.split("/"):
            (tmp_root / cd).mkdir(parents=True, exist_ok=True)
    return materialized, ext_rewrites


def hydrate_virtual_tmp(branch: CoWBranch, vtmp_root: Path) -> Set[str]:
    """Hydrate `/tmp/...` files from BaseVFS + CoWBranch into `vtmp_root` for cross-turn persistence."""
    vtmp_root.mkdir(parents=True, exist_ok=True)
    materialized: Set[str] = set()

    def _apply_tmp(file_map: Dict[str, FileState]) -> None:
        for fp, st in file_map.items():
            if not fp.startswith("/tmp/"):
                continue
            rel = fp[len("/tmp/") :].lstrip("/")
            if not rel or ".." in rel.split("/"):
                continue
            dest_p = vtmp_root / rel
            if st.kind == "deleted":
                if dest_p.is_symlink() or dest_p.is_file():
                    dest_p.unlink()
                materialized.discard(rel)
            elif st.kind == "symlink" and st.link_target is not None:
                dest_p.parent.mkdir(parents=True, exist_ok=True)
                if dest_p.is_symlink() or dest_p.is_file():
                    dest_p.unlink()
                elif dest_p.is_dir():
                    shutil.rmtree(dest_p)
                os.symlink(st.link_target, dest_p)
            elif st.kind == "binary" and st.raw_bytes is not None:
                dest_p.parent.mkdir(parents=True, exist_ok=True)
                if dest_p.is_symlink():
                    dest_p.unlink()
                dest_p.write_bytes(st.raw_bytes)
                if st.mode is not None:
                    try:
                        os.chmod(dest_p, st.mode)
                    except OSError:
                        pass
                materialized.add(rel)
            elif st.kind == "complete":
                dest_p.parent.mkdir(parents=True, exist_ok=True)
                if dest_p.is_symlink():
                    dest_p.unlink()
                dest_p.write_text(st.to_text(), encoding="utf-8")
                if st.mode is not None:
                    try:
                        os.chmod(dest_p, st.mode)
                    except OSError:
                        pass
                materialized.add(rel)

    _apply_tmp(branch.base.files)
    _apply_tmp(branch.overlay)
    for cd in (*branch.base.known_dirs.keys(), *branch.created_dirs):
        if cd.startswith("/tmp/"):
            rel = cd[len("/tmp/") :].lstrip("/")
            if rel and ".." not in rel.split("/"):
                (vtmp_root / rel).mkdir(parents=True, exist_ok=True)
    return materialized


def rewrite_non_bwrap_cmd(
    cmd: str,
    *,
    workspace_root: str,
    tmp_root: Path,
    vtmp_root: Path,
    ext_rewrites: Optional[List[Tuple[str, str]]] = None,
) -> str:
    """Single-pass longest-prefix rewrite keeping non-bwrap commands inside `tmp_root` & `vtmp_root`."""
    pairs: List[Tuple[str, str]] = []
    if workspace_root:
        ws_abs = str(Path(workspace_root).resolve()).rstrip("/")
        tmp_s = str(tmp_root).rstrip("/")
        pairs.append((ws_abs, tmp_s))
        home = os.path.expanduser("~").rstrip("/")
        if home and ws_abs.startswith(home + "/"):
            pairs.append(("~/" + ws_abs[len(home) + 1 :], tmp_s))
    pairs.append(("/tmp", str(vtmp_root).rstrip("/")))
    if ext_rewrites:
        for src_p, dst_p in ext_rewrites:
            pairs.append((src_p.rstrip("/"), dst_p.rstrip("/")))
    pairs.sort(key=lambda kv: len(kv[0]), reverse=True)
    mapping = dict(pairs)
    alt = "|".join(re.escape(k) for k, _ in pairs)
    pat = re.compile(rf"(?<![A-Za-z0-9_./-])({alt})(?=/|(?![A-Za-z0-9_./-]))")
    return pat.sub(lambda m: mapping[m.group(1)], cmd)


def scrub_sandbox_output(
    out: str,
    *,
    workspace_root: str,
    tmp_root: Path,
    vtmp_root: Path,
    ext_rewrites: Optional[List[Tuple[str, str]]] = None,
) -> str:
    """Rewrite ephemeral temp paths back to realistic workspace/`/tmp` paths in stdout/stderr."""
    if not out:
        return out
    repls: List[Tuple[str, str]] = []
    if workspace_root:
        ws_abs = str(Path(workspace_root).resolve()).rstrip("/")
        repls.append((str(tmp_root).rstrip("/"), ws_abs))
    repls.append((str(vtmp_root).rstrip("/"), "/tmp"))
    if ext_rewrites:
        seen_dst: Set[str] = set()
        for src_p, dst_p in ext_rewrites:
            d_clean = dst_p.rstrip("/")
            if d_clean not in seen_dst:
                seen_dst.add(d_clean)
                repls.append((d_clean, src_p.rstrip("/")))
    repls.sort(key=lambda kv: len(kv[0]), reverse=True)
    for needle, target in repls:
        if needle in out:
            out = out.replace(needle, target)
    return out


def run_sandbox_subprocess(
    branch: CoWBranch,
    repro: ResolvedRepro,
    cmd: str,
    *,
    exec_policy: str,
    cur_epoch: int,
    timeout_sec: float,
    raw_workdir: str = "",
    hydrate_hint: str = "",
    stdin_text: Optional[str] = None,
    note_provenance: Optional[Callable[[str], None]] = None,
) -> Tuple[str, int, str, List[str], bool]:
    """Run `cmd` in an isolated hydrated temp workspace (with optional `bwrap`) and sync mutations back.

    Returns `(output, exit_code, provenance_name, touched_paths, timed_out)`.
    """
    prov_name = "sandbox_bwrap" if repro.use_bwrap else "sandbox_exec"
    ws_str = branch.base.workspace_root
    hist_epoch = repro.clock_start_epoch if repro.clock_start_epoch > 0 else 0

    with tempfile.TemporaryDirectory(prefix="por_sandbox_") as td:
        tmp_root = Path(td)
        with tempfile.TemporaryDirectory(prefix="por_aux_") as aux_td:
            aux_path = Path(aux_td)
            ext_root = aux_path / "ext"
            use_bwrap_now = bool(
                repro.use_bwrap
                and ws_str
                and not (branch.cwd.startswith("..") or branch.cwd.startswith("/"))
            )
            ro_bind_dirs: List[str] = []
            ro_bind_files: List[str] = []
            _before_files, ext_rewrites = hydrate_sandbox_workspace(
                branch,
                tmp_root,
                cmd,
                hist_epoch=hist_epoch,
                ext_root=ext_root,
                hydrate_hint=hydrate_hint,
                allow_ro_bind=use_bwrap_now,
                ro_bind_dirs=ro_bind_dirs,
                ro_bind_files=ro_bind_files,
                note_provenance=note_provenance,
            )
            if repro.pin_mtimes:
                apply_deterministic_mtimes(tmp_root, cur_epoch)
            before_meta, before_symlinks = _scan_tree_files_and_symlinks(
                tmp_root, skip_parts={".git", "__pycache__"},
            )

            # Resolve working directory safely (supporting sibling read-only workdirs when allowed)
            run_cwd = tmp_root
            if branch.cwd:
                if branch.cwd.startswith("..") or branch.cwd.startswith("/"):
                    cand_host = (
                        Path(branch.cwd)
                        if branch.cwd.startswith("/")
                        else (Path(ws_str) / branch.cwd).resolve() if ws_str else None
                    )
                    if cand_host is not None and cand_host.is_dir():
                        # Check if matched by a pinned external repo rewrite first
                        matched_ext = None
                        for src_p, dst_p in ext_rewrites:
                            if str(cand_host).rstrip("/") == src_p or raw_workdir.rstrip("/") == src_p:
                                matched_ext = Path(dst_p)
                                break
                        run_cwd = matched_ext if matched_ext is not None else cand_host
                else:
                    run_cwd = tmp_root / branch.cwd
                    run_cwd.mkdir(parents=True, exist_ok=True)

            base_path = os.environ.get("PATH", "/usr/bin:/bin")
            env = {
                "PATH": base_path,
                "HOME": (ws_str if repro.use_bwrap and ws_str else td),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "LANG": os.environ.get("LANG", "C.UTF-8"),
            }
            if repro.pin_env:
                env["TZ"] = "UTC"
                env["LC_ALL"] = "C.UTF-8"
                env["LANG"] = "C.UTF-8"
                env["PYTHONHASHSEED"] = "0"
            if repro.pin_clock:
                env["SOURCE_DATE_EPOCH"] = str(cur_epoch)
            if repro.ld_preload_clock:
                env["LD_PRELOAD"] = repro.ld_preload_clock

            vtmp_root = aux_path / "vtmp"
            hydrate_virtual_tmp(branch, vtmp_root)
            before_vtmp_meta, before_vtmp_symlinks = _scan_tree_files_and_symlinks(
                vtmp_root, skip_prefix=".por_",
            )

            shim_dir: Optional[Path] = None
            if repro.pin_clock or exec_policy == "optimistic":
                shim_dir = aux_path / "shims"
                if repro.pin_clock:
                    write_date_shim(shim_dir, cur_epoch)
                write_sleep_shim(shim_dir)

            if use_bwrap_now:
                ws_path = Path(ws_str)
                argv, sb_shim = build_bwrap_argv(
                    repro,
                    tmp_root=tmp_root,
                    workspace_root=ws_path,
                    rel_cwd=branch.cwd,
                    cmd=cmd,
                    shim_dir=shim_dir,
                    vtmp_dir=vtmp_root,
                    ro_bind_dirs=ro_bind_dirs,
                    ro_bind_files=ro_bind_files,
                )
                if sb_shim is not None:
                    env["PATH"] = f"{sb_shim}:{base_path}"
                run_dir: Optional[str] = None
            else:
                rewritten_cmd = rewrite_non_bwrap_cmd(
                    cmd,
                    workspace_root=ws_str,
                    tmp_root=tmp_root,
                    vtmp_root=vtmp_root,
                    ext_rewrites=ext_rewrites,
                )
                argv = ["bash", "-c", rewritten_cmd]
                run_dir = str(run_cwd)
                if shim_dir is not None:
                    env["PATH"] = f"{shim_dir}:{base_path}"
                env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(vtmp_root)

            try:
                proc = subprocess.run(
                    argv,
                    cwd=run_dir,
                    env=env,
                    input=stdin_text,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=timeout_sec,
                    preexec_fn=restore_child_signals,
                    check=False,
                )
                out = scrub_sandbox_output(
                    proc.stdout or "",
                    workspace_root=ws_str,
                    tmp_root=tmp_root,
                    vtmp_root=vtmp_root,
                    ext_rewrites=ext_rewrites,
                )
                ec = proc.returncode
            except subprocess.TimeoutExpired:
                return f"Command timed out after {timeout_sec:.1f}s\n", 124, prov_name, [], True

            # Sync `/tmp/...` writes and symlinks back into CoWBranch overlay before aux_td cleans up
            vtmp_touched: List[str] = []
            after_vtmp_meta, after_vtmp_symlinks = _scan_tree_files_and_symlinks(
                vtmp_root, skip_prefix=".por_",
            )
            for rel, meta in after_vtmp_meta.items():
                if rel not in before_vtmp_meta or before_vtmp_meta[rel] != meta:
                    vp = vtmp_root / rel
                    try:
                        raw = vp.read_bytes()
                    except OSError:
                        continue
                    vpath = "/tmp/" + rel
                    try:
                        txt = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        branch.write_binary(vpath, raw, mode=meta[2])
                    else:
                        branch.write_complete_lines(vpath, txt.splitlines(), mode=meta[2])
                    vtmp_touched.append(vpath)
            for rel, target in after_vtmp_symlinks.items():
                if before_vtmp_symlinks.get(rel) != target:
                    vpath = "/tmp/" + rel
                    branch.write_symlink(vpath, target)
                    vtmp_touched.append(vpath)
            for del_rel in (before_vtmp_meta.keys() | before_vtmp_symlinks.keys()) - (
                after_vtmp_meta.keys() | after_vtmp_symlinks.keys()
            ):
                branch.delete_file("/tmp/" + del_rel)
                vtmp_touched.append("/tmp/" + del_rel)

        # Sync workspace writes and symlinks back into CoWBranch overlay (preserving dotfiles & POSIX modes)
        touched: List[str] = list(vtmp_touched)
        after_meta, after_symlinks = _scan_tree_files_and_symlinks(
            tmp_root, skip_parts={".git", "__pycache__"},
        )
        ro_file_set = set(ro_bind_files)
        for rel, meta in after_meta.items():
            if rel in ro_file_set:
                continue
            if rel not in before_meta or before_meta[rel] != meta:
                p = tmp_root / rel
                try:
                    raw = p.read_bytes()
                except OSError:
                    continue
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    branch.write_binary(rel, raw, mode=meta[2])
                else:
                    branch.write_complete_lines(rel, txt.splitlines(), mode=meta[2])
                touched.append(rel)
        for rel, target in after_symlinks.items():
            if before_symlinks.get(rel) != target:
                branch.write_symlink(rel, target)
                touched.append(rel)
        for deleted_fp in (before_meta.keys() | before_symlinks.keys()) - (
            after_meta.keys() | after_symlinks.keys()
        ):
            if deleted_fp in ro_file_set:
                continue
            branch.delete_file(deleted_fp)
            touched.append(deleted_fp)

        return out, ec, prov_name, touched, False
