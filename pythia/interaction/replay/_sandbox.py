"""Ephemeral sandbox hydration, cached pin-safe `.git` archives, and isolated subprocess execution."""
from __future__ import annotations

import atexit
import os
from pathlib import Path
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

_MAX_NON_GIT_HYDRATE_FILES = 500
_MAX_NON_GIT_HYDRATE_BYTES = 4 * 1024 * 1024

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


def hydrate_sandbox_workspace(
    branch: CoWBranch,
    tmp_root: Path,
    cmd: str,
    *,
    hist_epoch: int = 0,
    ext_root: Optional[Path] = None,
    hydrate_hint: str = "",
    note_provenance: Optional[Callable[[str], None]] = None,
) -> Tuple[Set[str], List[Tuple[str, str]]]:
    """Materialize pinned git repo(s) + BaseVFS + CoWBranch into `tmp_root` with zero host mutation."""
    gb = branch.base.git_backing
    materialized: Set[str] = set()
    ext_rewrites: List[Tuple[str, str]] = []
    ws_root = Path(branch.base.workspace_root) if branch.base.workspace_root else None
    scan_text = f"{cmd}\n{hydrate_hint}" if hydrate_hint else cmd

    if gb is not None:
        repos_to_hydrate: Set[str] = set()
        for rel_root, pin in gb.pins.items():
            if pin.commit_sha is None:
                continue
            if rel_root == ".":
                repos_to_hydrate.add(rel_root)
            elif (
                rel_root in scan_text
                or str(pin.abs_root) in scan_text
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

    if branch.base.enable_host_disk_fallback and ws_root is not None:
        copied_count = 0
        raw_tokens = set(re.findall(r"[A-Za-z0-9_./-]+", scan_text))
        if branch.cwd:
            raw_tokens.add(branch.cwd)
        for tok in sorted(raw_tokens):
            if copied_count >= _MAX_NON_GIT_HYDRATE_FILES:
                break
            if tok.startswith("/") or tok.startswith("-") or ".." in tok.split("/"):
                continue
            cand = tok.strip("./")
            if not cand or branch.base.is_host_path_blocked(cand):
                continue
            if any(len(part) > 255 for part in cand.split("/")):
                continue
            hp = ws_root / cand
            try:
                is_file = hp.is_file()
                is_dir = False if is_file else hp.is_dir()
            except OSError:
                continue
            if is_file and cand not in materialized:
                try:
                    if hp.stat().st_size <= _MAX_NON_GIT_HYDRATE_BYTES:
                        dst = tmp_root / cand
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(hp.read_bytes())
                        try:
                            os.chmod(dst, hp.stat().st_mode & 0o777)
                        except OSError:
                            pass
                        materialized.add(cand)
                        copied_count += 1
                        if note_provenance is not None:
                            note_provenance("host_disk_ro")
                except OSError:
                    pass
            elif is_dir:
                try:
                    for sub_p in hp.rglob("*"):
                        if copied_count >= _MAX_NON_GIT_HYDRATE_FILES:
                            break
                        if not sub_p.is_file():
                            continue
                        rel_sub = sub_p.relative_to(ws_root).as_posix()
                        if any(pt in (".git", "__pycache__", "node_modules", ".venv") for pt in rel_sub.split("/")):
                            continue
                        if rel_sub in materialized or branch.base.is_host_path_blocked(rel_sub):
                            continue
                        if sub_p.stat().st_size <= _MAX_NON_GIT_HYDRATE_BYTES:
                            dst = tmp_root / rel_sub
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(sub_p.read_bytes())
                            try:
                                os.chmod(dst, sub_p.stat().st_mode & 0o777)
                            except OSError:
                                pass
                            materialized.add(rel_sub)
                            copied_count += 1
                            if note_provenance is not None:
                                note_provenance("host_disk_ro")
                except OSError:
                    pass

    def _apply_map(file_map: Dict[str, FileState]) -> None:
        for fp, st in file_map.items():
            if not fp or fp.startswith("/") or ".." in fp.split("/"):
                continue
            dest_p = tmp_root / fp
            if st.kind == "deleted":
                if dest_p.is_file():
                    dest_p.unlink()
                materialized.discard(fp)
            elif st.kind == "complete":
                dest_p.parent.mkdir(parents=True, exist_ok=True)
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
                if dest_p.is_file():
                    dest_p.unlink()
                materialized.discard(rel)
            elif st.kind == "complete":
                dest_p.parent.mkdir(parents=True, exist_ok=True)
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
            before_files, ext_rewrites = hydrate_sandbox_workspace(
                branch,
                tmp_root,
                cmd,
                hist_epoch=hist_epoch,
                ext_root=ext_root,
                hydrate_hint=hydrate_hint,
                note_provenance=note_provenance,
            )
            if repro.pin_mtimes:
                apply_deterministic_mtimes(tmp_root, cur_epoch)
            before_meta: Dict[str, Tuple[int, int, int]] = {}
            for fp in before_files:
                p = tmp_root / fp
                if p.is_file():
                    st = p.stat()
                    before_meta[fp] = (st.st_mtime_ns, st.st_size, st.st_mode & 0o777)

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
            before_vtmp_files = hydrate_virtual_tmp(branch, vtmp_root)
            before_vtmp_meta: Dict[str, Tuple[int, int, int]] = {}
            for rel in before_vtmp_files:
                vp = vtmp_root / rel
                if vp.is_file():
                    vst = vp.stat()
                    before_vtmp_meta[rel] = (vst.st_mtime_ns, vst.st_size, vst.st_mode & 0o777)

            shim_dir: Optional[Path] = None
            if repro.pin_clock or exec_policy == "optimistic":
                shim_dir = aux_path / "shims"
                if repro.pin_clock:
                    write_date_shim(shim_dir, cur_epoch)
                write_sleep_shim(shim_dir)

            if repro.use_bwrap and ws_str and not (branch.cwd.startswith("..") or branch.cwd.startswith("/")):
                ws_path = Path(ws_str)
                argv, sb_shim = build_bwrap_argv(
                    repro,
                    tmp_root=tmp_root,
                    workspace_root=ws_path,
                    rel_cwd=branch.cwd,
                    cmd=cmd,
                    shim_dir=shim_dir,
                    vtmp_dir=vtmp_root,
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

            # Sync `/tmp/...` writes back into CoWBranch overlay before aux_td cleans up
            vtmp_touched: List[str] = []
            after_vtmp_files: Set[str] = set()
            for vp in vtmp_root.rglob("*"):
                if not vp.is_file():
                    continue
                rel = vp.relative_to(vtmp_root).as_posix()
                if rel.startswith(".por_"):
                    continue
                after_vtmp_files.add(rel)
                vst = vp.stat()
                meta = (vst.st_mtime_ns, vst.st_size, vst.st_mode & 0o777)
                if rel not in before_vtmp_meta or before_vtmp_meta[rel] != meta:
                    try:
                        txt = vp.read_text(encoding="utf-8")
                    except UnicodeDecodeError:
                        continue
                    vpath = "/tmp/" + rel
                    branch.write_complete_lines(vpath, txt.splitlines(), mode=(vst.st_mode & 0o777))
                    vtmp_touched.append(vpath)
            for del_rel in before_vtmp_meta.keys() - after_vtmp_files:
                branch.delete_file("/tmp/" + del_rel)
                vtmp_touched.append("/tmp/" + del_rel)

        # Sync workspace writes back into CoWBranch overlay (preserving dotfiles & POSIX modes; skipping .git/__pycache__)
        touched: List[str] = list(vtmp_touched)
        after_files: Set[str] = set()
        for p in tmp_root.rglob("*"):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(tmp_root).as_posix()
            parts = rel.split("/")
            if "__pycache__" in parts or ".git" in parts:
                continue
            after_files.add(rel)
            st = p.stat()
            meta = (st.st_mtime_ns, st.st_size, st.st_mode & 0o777)
            if rel not in before_meta or before_meta[rel] != meta:
                try:
                    txt = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                branch.write_complete_lines(rel, txt.splitlines(), mode=(st.st_mode & 0o777))
                touched.append(rel)
        for deleted_fp in before_meta.keys() - after_files:
            branch.delete_file(deleted_fp)
            touched.append(deleted_fp)

        return out, ec, prov_name, touched, False
