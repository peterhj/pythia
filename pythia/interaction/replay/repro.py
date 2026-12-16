"""Sandboxed Reproducibility Axis (`ReproConfig`) for Partial Observation Replay.

Orthogonal to Axis 1 (`exec_policy`: `"optimistic"` | `"pessimistic"`), which governs how unobserved
filesystem/external state is completed or rejected. Axis 2 (`repro`) governs how tightly ambient
OS/runtime nondeterminism and host isolation are controlled:

- `"ambient"` *(default)*: Real ambient clock/env/PIDs; prioritizes lightweight code & critical-file
  grounding inside an ephemeral working directory with zero extra sandboxing friction.
- `"ambient_sandbox"`: Ambient clock/env + lightweight Linux namespace safety via `bwrap`
  (`--ro-bind / /`, `--bind <tmp_root> <workspace>`, `--bind <vtmp_dir> /tmp`, `--unshare-net`).
- `"deterministic_env"`: Pure-userspace determinism (`TZ=UTC`, `LC_ALL=C.UTF-8`, `PYTHONHASHSEED=0`,
  `SOURCE_DATE_EPOCH`, monotonic virtual `date` builtin + `PATH` shim anchored to trace timestamp,
  deterministic hydrated file `mtime`s, private `TMPDIR`). Works in any container without namespaces.
- `"isolated_ns"`: Full `bwrap` namespace isolation (`ambient_sandbox` + `--unshare-pid`, `--unshare-uts`,
  pinned hostname) combined with `deterministic_env` clock/env/mtime pinning (+ optional `LD_PRELOAD`).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from .git_backing import GitRepoPin
from .trace import ParsedTrace

ReproLevel = Literal["ambient", "ambient_sandbox", "deterministic_env", "isolated_ns"]
_DEFAULT_FALLBACK_EPOCH = 1700000000  # 2023-11-14T22:13:20Z


@dataclass(frozen=True)
class ReproConfig:
    """User-facing reproducibility & sandboxing configuration (Axis 2, orthogonal to `exec_policy`)."""

    level: ReproLevel = "ambient"
    use_bwrap: Optional[bool] = None
    ro_host_bind: Optional[bool] = None
    isolate_tmp: Optional[bool] = None
    isolate_network: Optional[bool] = None
    isolate_pid: Optional[bool] = None
    pin_hostname: Optional[str] = None
    pin_clock: Optional[bool] = None
    clock_start_epoch: Optional[int] = None
    clock_step_sec: int = 1
    pin_env: Optional[bool] = None
    pin_mtimes: Optional[bool] = None
    ld_preload_clock: Optional[str] = None
    fallback_if_no_bwrap: bool = True


@dataclass(frozen=True)
class ResolvedRepro:
    """Concrete resolved reproducibility settings after preset expansion & host capability probing."""

    requested_level: ReproLevel
    use_bwrap: bool
    bwrap_available: bool
    ro_host_bind: bool
    isolate_tmp: bool
    isolate_network: bool
    isolate_pid: bool
    pin_hostname: Optional[str]
    pin_clock: bool
    clock_start_epoch: int
    clock_step_sec: int
    pin_env: bool
    pin_mtimes: bool
    ld_preload_clock: Optional[str]

    def to_meta_dict(self) -> Dict[str, Any]:
        return {
            "requested_level": self.requested_level,
            "effective_bwrap": self.use_bwrap,
            "bwrap_available": self.bwrap_available,
            "ro_host_bind": self.ro_host_bind,
            "isolate_tmp": self.isolate_tmp,
            "isolate_network": self.isolate_network,
            "isolate_pid": self.isolate_pid,
            "pin_hostname": self.pin_hostname,
            "pin_clock": self.pin_clock,
            "clock_start_epoch": self.clock_start_epoch if self.pin_clock else None,
            "pin_env": self.pin_env,
            "pin_mtimes": self.pin_mtimes,
            "ld_preload_clock": bool(self.ld_preload_clock),
        }


@functools.lru_cache(maxsize=1)
def probe_bwrap_capabilities() -> Tuple[bool, bool]:
    """Probe host `bwrap` availability once per process: `(basic_ro_tmp_net, full_pid_uts)`."""
    if shutil.which("bwrap") is None:
        return (False, False)
    try:
        r_full = subprocess.run(
            [
                "bwrap",
                "--ro-bind", "/", "/",
                "--dev", "/dev",
                "--proc", "/proc",
                "--tmpfs", "/tmp",
                "--unshare-net",
                "--unshare-pid",
                "--unshare-uts",
                "--hostname", "replay-probe",
                "/bin/true",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
        if r_full.returncode == 0:
            return (True, True)
        r_basic = subprocess.run(
            [
                "bwrap",
                "--ro-bind", "/", "/",
                "--dev", "/dev",
                "--tmpfs", "/tmp",
                "--unshare-net",
                "/bin/true",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
        return (r_basic.returncode == 0, False)
    except Exception:
        return (False, False)


_ISO_TS_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})(?:Z|[+-]\d{2}:?\d{2})?\b")
_COMPACT_UTC_RE = re.compile(r"\b(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z\b")


def _parse_ts_str(s: str) -> Optional[int]:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        pass
    m = _ISO_TS_RE.search(s)
    if m:
        try:
            dt = datetime.fromisoformat(f"{m.group(1)}T{m.group(2)}+00:00")
            return int(dt.timestamp())
        except ValueError:
            pass
    m2 = _COMPACT_UTC_RE.search(s)
    if m2:
        try:
            dt = datetime(
                int(m2.group(1)), int(m2.group(2)), int(m2.group(3)),
                int(m2.group(4)), int(m2.group(5)), int(m2.group(6)),
                tzinfo=timezone.utc,
            )
            return int(dt.timestamp())
        except ValueError:
            pass
    return None


def infer_trace_clock_epoch(
    trace: ParsedTrace,
    branch_at_turn: int,
    git_pins: Optional[Dict[str, GitRepoPin]] = None,
) -> int:
    """Infer a plausible UTC epoch anchor right before `branch_at_turn` from trace metadata or git commits."""
    from .timestamps import infer_trace_timestamps

    hi = min(branch_at_turn, len(trace.tool_turns))
    for turn in reversed(trace.tool_turns[:hi]):
        ts = turn.result_timestamp or turn.timestamp
        if ts:
            ep = _parse_ts_str(ts)
            if ep is not None:
                return ep

    try:
        repo_roots = [pin.abs_root for pin in git_pins.values()] if git_pins else None
        timeline = infer_trace_timestamps(
            trace,
            mode="retrospective",
            git_repo_roots=repo_roots,
            use_file_mtime=False,
        )
        if hi > 0:
            prev_turn = trace.tool_turns[hi - 1]
            rec = timeline.at_line(prev_turn.result_line_no or prev_turn.line_no)
        else:
            rec = timeline.at_tool_turn(trace, 0)
        if rec is not None and rec.t_est is not None:
            return int(rec.t_est)
    except Exception:
        pass

    for turn in reversed(trace.tool_turns[:hi]):
        if turn.name == "exec_command":
            cmd = str(turn.arguments.get("cmd", ""))
            if re.search(r"\bdate\b", cmd) and turn.output.success:
                ep = _parse_ts_str(turn.output.body)
                if ep is not None:
                    return ep

    if git_pins:
        best_ct: Optional[int] = None
        for pin in git_pins.values():
            if pin.commit_sha and pin.provenance in ("explicit_commit", "explicit_log"):
                try:
                    res = subprocess.run(
                        ["git", "-C", str(pin.abs_root), "show", "-s", "--format=%ct", pin.commit_sha],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        text=True,
                        timeout=2.0,
                        check=False,
                    )
                    if res.returncode == 0 and res.stdout.strip().isdigit():
                        ct = int(res.stdout.strip())
                        if best_ct is None or ct > best_ct:
                            best_ct = ct
                except Exception:
                    pass
        if best_ct is not None:
            return best_ct

    return _DEFAULT_FALLBACK_EPOCH


def resolve_repro_config(
    repro: Union[ReproLevel, ReproConfig, None],
    *,
    trace: Optional[ParsedTrace] = None,
    branch_at_turn: int = 0,
    git_pins: Optional[Dict[str, GitRepoPin]] = None,
) -> ResolvedRepro:
    """Expand a preset name or `ReproConfig` into a concrete `ResolvedRepro`."""
    if repro is None:
        cfg = ReproConfig(level="ambient")
    elif isinstance(repro, str):
        cfg = ReproConfig(level=repro)
    else:
        cfg = repro

    lvl = cfg.level
    presets: Dict[ReproLevel, Dict[str, Any]] = {
        "ambient": dict(
            use_bwrap=False,
            ro_host_bind=False,
            isolate_tmp=False,
            isolate_network=False,
            isolate_pid=False,
            pin_hostname=None,
            pin_clock=False,
            pin_env=False,
            pin_mtimes=False,
        ),
        "ambient_sandbox": dict(
            use_bwrap=True,
            ro_host_bind=True,
            isolate_tmp=True,
            isolate_network=True,
            isolate_pid=False,
            pin_hostname=None,
            pin_clock=False,
            pin_env=False,
            pin_mtimes=False,
        ),
        "deterministic_env": dict(
            use_bwrap=False,
            ro_host_bind=False,
            isolate_tmp=True,
            isolate_network=False,
            isolate_pid=False,
            pin_hostname=None,
            pin_clock=True,
            pin_env=True,
            pin_mtimes=True,
        ),
        "isolated_ns": dict(
            use_bwrap=True,
            ro_host_bind=True,
            isolate_tmp=True,
            isolate_network=True,
            isolate_pid=True,
            pin_hostname="replay-sandbox",
            pin_clock=True,
            pin_env=True,
            pin_mtimes=True,
        ),
    }
    base = presets[lvl]
    want_bwrap = base["use_bwrap"] if cfg.use_bwrap is None else cfg.use_bwrap
    ro_host_bind = base["ro_host_bind"] if cfg.ro_host_bind is None else cfg.ro_host_bind
    isolate_tmp = base["isolate_tmp"] if cfg.isolate_tmp is None else cfg.isolate_tmp
    isolate_network = base["isolate_network"] if cfg.isolate_network is None else cfg.isolate_network
    isolate_pid = base["isolate_pid"] if cfg.isolate_pid is None else cfg.isolate_pid
    pin_hostname = base["pin_hostname"] if cfg.pin_hostname is None else cfg.pin_hostname
    pin_clock = base["pin_clock"] if cfg.pin_clock is None else cfg.pin_clock
    pin_env = base["pin_env"] if cfg.pin_env is None else cfg.pin_env
    pin_mtimes = base["pin_mtimes"] if cfg.pin_mtimes is None else cfg.pin_mtimes

    bwrap_basic, bwrap_full = probe_bwrap_capabilities() if want_bwrap else (False, False)
    effective_bwrap = False
    if want_bwrap:
        if bwrap_basic:
            effective_bwrap = True
            if not bwrap_full:
                isolate_pid = False
                pin_hostname = None
        elif not cfg.fallback_if_no_bwrap:
            raise RuntimeError(
                "ReproConfig requested bwrap isolation with fallback_if_no_bwrap=False, but bwrap is unavailable"
            )
        else:
            effective_bwrap = False
            ro_host_bind = False
            isolate_network = False
            isolate_pid = False
            pin_hostname = None

    if cfg.clock_start_epoch is not None:
        start_ep = int(cfg.clock_start_epoch)
    elif trace is not None:
        start_ep = infer_trace_clock_epoch(trace, branch_at_turn, git_pins)
    else:
        start_ep = _DEFAULT_FALLBACK_EPOCH

    return ResolvedRepro(
        requested_level=lvl,
        use_bwrap=effective_bwrap,
        bwrap_available=bwrap_basic,
        ro_host_bind=ro_host_bind if effective_bwrap else False,
        isolate_tmp=isolate_tmp,
        isolate_network=isolate_network if effective_bwrap else False,
        isolate_pid=isolate_pid if effective_bwrap else False,
        pin_hostname=pin_hostname if effective_bwrap else None,
        pin_clock=pin_clock,
        clock_start_epoch=start_ep,
        clock_step_sec=max(0, int(cfg.clock_step_sec)),
        pin_env=pin_env,
        pin_mtimes=pin_mtimes,
        ld_preload_clock=cfg.ld_preload_clock,
    )


def format_virtual_date(epoch_sec: int, args: List[str]) -> str:
    """Format a virtual monotonic `date` output supporting standard GNU `date` flags (`-u`, `-I`, `+%...`)."""
    dt = datetime.fromtimestamp(epoch_sec, tz=timezone.utc)
    fmt: Optional[str] = None
    iso_mode: Optional[str] = None
    for a in args:
        if a.startswith("+"):
            fmt = a[1:]
        elif a == "-I" or a == "--iso-8601":
            iso_mode = "date"
        elif a.startswith("-I") or a.startswith("--iso-8601="):
            iso_mode = a.split("=", 1)[1] if "=" in a else a[2:]
    if fmt is not None:
        fmt_sub = fmt.replace("%s", str(int(epoch_sec)))
        return dt.strftime(fmt_sub) + "\n"
    if iso_mode == "date":
        return dt.strftime("%Y-%m-%d") + "\n"
    if iso_mode in ("seconds", "s"):
        return dt.strftime("%Y-%m-%dT%H:%M:%S+00:00") + "\n"
    return dt.strftime("%a %b %e %H:%M:%S UTC %Y") + "\n"


def write_date_shim(shim_dir: Path, epoch_sec: int) -> None:
    """Create a small executable `date` wrapper inside `shim_dir` honoring the pinned epoch."""
    shim_dir.mkdir(parents=True, exist_ok=True)
    script = shim_dir / "date"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "from datetime import datetime, timezone\n"
        f"ep = int(os.environ.get('SOURCE_DATE_EPOCH', '{int(epoch_sec)}'))\n"
        "dt = datetime.fromtimestamp(ep, tz=timezone.utc)\n"
        "args = sys.argv[1:]\n"
        "fmt = None\n"
        "iso = None\n"
        "for a in args:\n"
        "    if a.startswith('+'): fmt = a[1:]\n"
        "    elif a in ('-I', '--iso-8601'): iso = 'date'\n"
        "    elif a.startswith('-I'): iso = a[2:]\n"
        "    elif a.startswith('--iso-8601='): iso = a.split('=', 1)[1]\n"
        "if fmt is not None:\n"
        "    print(dt.strftime(fmt.replace('%s', str(ep))))\n"
        "elif iso == 'date':\n"
        "    print(dt.strftime('%Y-%m-%d'))\n"
        "elif iso in ('seconds', 's'):\n"
        "    print(dt.strftime('%Y-%m-%dT%H:%M:%S+00:00'))\n"
        "else:\n"
        "    print(dt.strftime('%a %b %e %H:%M:%S UTC %Y'))\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def write_sleep_shim(shim_dir: Path, max_sleep_sec: float = 0.05) -> None:
    """Create a fast `sleep` shim capping long sleeps (e.g. `sleep 50`) during trace replay."""
    shim_dir.mkdir(parents=True, exist_ok=True)
    script = shim_dir / "sleep"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, time\n"
        "try:\n"
        "    raw = sys.argv[1] if len(sys.argv) > 1 else '0'\n"
        "    mult = 60.0 if raw.endswith('m') else (3600.0 if raw.endswith('h') else 1.0)\n"
        "    val = float(raw.rstrip('smhd')) * mult\n"
        f"    if val > 0: time.sleep(min(val, {float(max_sleep_sec)!r}))\n"
        "except Exception:\n"
        "    pass\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def build_bwrap_argv(
    repro: ResolvedRepro,
    *,
    tmp_root: Path,
    workspace_root: Path,
    rel_cwd: str,
    cmd: str,
    shim_dir: Optional[Path] = None,
    vtmp_dir: Optional[Path] = None,
    ro_bind_dirs: Sequence[str] = (),
    ro_bind_files: Sequence[str] = (),
) -> Tuple[List[str], Optional[str]]:
    """Build `bwrap` command argv mounting `tmp_root` onto `workspace_root` with RO host + private `/tmp`."""
    argv: List[str] = ["bwrap", "--die-with-parent"]
    if repro.ro_host_bind:
        argv.extend(["--ro-bind", "/", "/"])
    else:
        argv.extend(["--bind", "/", "/"])
    argv.extend(["--dev", "/dev", "--proc", "/proc"])
    if vtmp_dir is not None:
        vtmp_dir.mkdir(parents=True, exist_ok=True)
        argv.extend(["--bind", str(vtmp_dir), "/tmp"])
    elif repro.isolate_tmp:
        argv.extend(["--tmpfs", "/tmp"])

    sandbox_shim_path: Optional[str] = None
    if shim_dir is not None:
        sandbox_shim_path = "/tmp/.por_shims"
        argv.extend(["--ro-bind", str(shim_dir), sandbox_shim_path])

    argv.extend(["--bind", str(tmp_root), str(workspace_root)])
    for rel_ro in sorted(ro_bind_dirs):
        host_dir = workspace_root / rel_ro
        if host_dir.is_dir():
            (tmp_root / rel_ro).mkdir(parents=True, exist_ok=True)
            argv.extend(["--ro-bind", str(host_dir), str(workspace_root / rel_ro)])
    for rel_ro in sorted(ro_bind_files):
        host_f = workspace_root / rel_ro
        if host_f.is_file():
            mp = tmp_root / rel_ro
            mp.parent.mkdir(parents=True, exist_ok=True)
            if mp.is_symlink():
                mp.unlink()
            if not mp.exists():
                mp.touch()
            argv.extend(["--ro-bind", str(host_f), str(workspace_root / rel_ro)])
    chdir_target = (workspace_root / rel_cwd) if rel_cwd else workspace_root
    argv.extend(["--chdir", str(chdir_target)])

    if repro.isolate_network:
        argv.append("--unshare-net")
    if repro.isolate_pid:
        argv.append("--unshare-pid")
    if repro.pin_hostname:
        argv.extend(["--unshare-uts", "--hostname", repro.pin_hostname])

    argv.extend(["bash", "-c", cmd])
    return argv, sandbox_shim_path


def apply_deterministic_mtimes(root: Path, epoch_sec: int) -> None:
    """Pin all file mtimes under `root` to `epoch_sec` for deterministic `ls -lt` / `stat` ordering."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dir_p = Path(dirpath)
        kept: List[str] = []
        for dname in dirnames:
            full_d = dir_p / dname
            if not full_d.is_symlink():
                kept.append(dname)
                try:
                    os.utime(full_d, (epoch_sec, epoch_sec))
                except OSError:
                    pass
        dirnames[:] = kept
        for fname in filenames:
            full_f = dir_p / fname
            if not full_f.is_symlink():
                try:
                    os.utime(full_f, (epoch_sec, epoch_sec))
                except OSError:
                    pass
