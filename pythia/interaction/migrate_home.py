"""Explicit, idempotent migration from ``~/.pythia/{root,wiki,mail}`` to
``~/.pythia/interaction/{,wiki,mail}`` with relative compatibility symlinks.

Dry-run by default: pass ``--apply`` to perform the moves and symlink updates
once active CLIs and node servers are stopped. Never runs automatically on
CLI startup.
"""

from __future__ import annotations

import argparse
import os
import fcntl
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple

from ._cli_save import PRIVATE_SUFFIX
from ._save_lock import describe as describe_save_holder
from ._save_lock import holder as save_lock_holder

MIGRATE_LOCK_NAME = ".migrate.lock"


@dataclass(frozen=True)
class MigrationPlan:
    """Planned or applied filesystem actions under ``pythia_dir``."""

    pythia_dir: Path
    moves: Tuple[Tuple[Path, Path, str], ...]  # (src, dst, relative_symlink_target)
    rewrites: Tuple[Tuple[Path, str, str], ...]  # (link, old_target, new_target)
    holders: Tuple[str, ...]
    conflicts: Tuple[str, ...]

    @property
    def has_changes(self) -> bool:
        return bool(self.moves or self.rewrites)


def _is_empty_dir(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink() and not any(path.iterdir())


def _rewrite_target(target: str, old_prefixes: Sequence[str], new_prefix: str) -> Optional[str]:
    for prefix in old_prefixes:
        norm = prefix.rstrip(os.sep) + os.sep
        if target.startswith(norm):
            return new_prefix.rstrip(os.sep) + os.sep + target[len(norm):]
    return None


def _active_holders(registry_dir: Path) -> List[str]:
    found: List[str] = []
    if not registry_dir.is_dir():
        return found
    for entry in sorted(registry_dir.iterdir()):
        if not entry.name.endswith(PRIVATE_SUFFIX):
            continue
        if entry.is_symlink() and not entry.exists():
            continue
        try:
            owner = save_lock_holder(entry)
        except OSError:
            continue
        if owner is not None:
            found.append(f"{entry.name}: {describe_save_holder(owner)}")
    return found


def plan_migration(pythia_dir: Optional[Path] = None) -> MigrationPlan:
    """Inspect ``pythia_dir`` (default ``~/.pythia``) and return actions without mutating disk."""
    base = (Path.home() / ".pythia") if pythia_dir is None else Path(pythia_dir).expanduser().absolute()
    interaction = base / "interaction"
    specs = (
        (base / "root", interaction, "interaction"),
        (base / "wiki", interaction / "wiki", "interaction/wiki"),
        (base / "mail", interaction / "mail", "interaction/mail"),
    )
    moves: List[Tuple[Path, Path, str]] = []
    conflicts: List[str] = []
    for src, dst, rel_target in specs:
        if not os.path.lexists(src) or src.is_symlink():
            continue
        if not src.is_dir():
            conflicts.append(f"{src} exists and is not a directory or symlink")
            continue
        if os.path.lexists(dst):
            if dst.is_symlink():
                conflicts.append(f"{dst} exists and is a symlink")
            elif _is_empty_dir(dst):
                moves.append((src, dst, rel_target))
            else:
                conflicts.append(f"both {src} and non-empty {dst} exist")
        else:
            moves.append((src, dst, rel_target))
    old_root = base / "root"
    old_prefixes = [str(old_root)]
    real_old = os.path.realpath(old_root)
    if real_old != str(old_root) and real_old != os.path.realpath(interaction):
        old_prefixes.append(real_old)
    scan_dir = old_root if (old_root.is_dir() and not old_root.is_symlink()) else interaction
    new_root = str(interaction)
    rewrites: List[Tuple[Path, str, str]] = []
    if scan_dir.is_dir():
        for entry in sorted(scan_dir.iterdir()):
            if not entry.is_symlink():
                continue
            target = os.readlink(entry)
            updated = _rewrite_target(target, old_prefixes, new_root)
            if updated is not None and updated != target:
                link_after = interaction / entry.name
                rewrites.append((link_after, target, updated))
    holders = _active_holders(scan_dir) if (moves or rewrites) else []
    return MigrationPlan(
        pythia_dir=base,
        moves=tuple(moves),
        rewrites=tuple(rewrites),
        holders=tuple(holders),
        conflicts=tuple(conflicts),
    )


def _replace_symlink(link: Path, target: str) -> None:
    tmp = link.with_name(f".{link.name}.migrate.{os.getpid()}")
    if os.path.lexists(tmp):
        os.unlink(tmp)
    os.symlink(target, tmp)
    os.replace(tmp, link)


def _execute_plan(plan: MigrationPlan) -> None:
    interaction = plan.pythia_dir / "interaction"
    for src, dst, rel_target in plan.moves:
        if dst != interaction and not interaction.exists():
            interaction.mkdir(parents=True, mode=0o700)
        if os.path.lexists(dst) and _is_empty_dir(dst):
            dst.rmdir()
        os.rename(src, dst)
        os.symlink(rel_target, src)
    for link, _old_target, new_target in plan.rewrites:
        if link.is_symlink():
            _replace_symlink(link, new_target)


def apply_migration(pythia_dir: Optional[Path] = None, *, force: bool = False) -> MigrationPlan:
    """Apply the planned migration idempotently. Raises ``RuntimeError`` on conflicts or locks."""
    plan = plan_migration(pythia_dir)
    if plan.conflicts:
        raise RuntimeError("migration conflicts:\n  " + "\n  ".join(plan.conflicts))
    if plan.holders and not force:
        raise RuntimeError(
            "active session locks found (stop CLIs first or pass --force):\n  "
            + "\n  ".join(plan.holders)
        )
    _execute_plan(plan)
    return plan


def maybe_migrate(mode: str, pythia_dir: Optional[Path] = None) -> Optional[str]:
    """Idempotent startup hook for ``--migrate-aci-v1[=auto|force|off]``.

    Returns a short notice string when migration runs, is deferred due to active
    locks, or is skipped due to conflicts; returns ``None`` when off or already
    migrated. Serializes concurrent launches with ``~/.pythia/.migrate.lock``.
    """
    if mode == "off":
        return None
    if mode not in ("auto", "force"):
        raise ValueError(f"invalid migration mode: {mode!r}")
    base = (Path.home() / ".pythia") if pythia_dir is None else Path(pythia_dir).expanduser().absolute()
    quick = plan_migration(base)
    if not quick.conflicts and not quick.has_changes:
        return None
    if not base.is_dir():
        return None
    lock_file = base / MIGRATE_LOCK_NAME
    fd = os.open(lock_file, os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        plan = plan_migration(base)
        if plan.conflicts:
            return (
                "ACI v1 home migration skipped due to conflicts: "
                + "; ".join(plan.conflicts)
                + ". Keeping legacy paths."
            )
        if not plan.has_changes:
            return None
        if plan.holders and mode != "force":
            return (
                f"ACI v1 home migration pending: {len(plan.holders)} locked entry/entries "
                f"remain under {base / 'root'}. Keeping legacy paths until sessions stop "
                "(or pass --migrate-aci-v1=force)."
            )
        _execute_plan(plan)
        moved = ", ".join(dst.name if dst != base / "interaction" else "interaction"
                          for _src, dst, _rel in plan.moves)
        detail = f"moved {moved}" if moved else "repointed links"
        if moved and plan.rewrites:
            detail += f" and repointed {len(plan.rewrites)} link(s)"
        return f"ACI v1 home migration complete: {detail} under {base / 'interaction'}/."
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def format_plan(plan: MigrationPlan, *, applied: bool = False) -> str:
    """Human-readable summary of a migration plan or completed run."""
    if plan.conflicts:
        lines = ["Conflicts (no changes made):"]
        lines += [f"  - {item}" for item in plan.conflicts]
        return "\n".join(lines)
    if not plan.has_changes:
        return f"{plan.pythia_dir}: already migrated; nothing to do."
    header = "Applied migration:" if applied else "Planned migration (dry run; pass --apply):"
    lines = [header]
    for src, dst, rel_target in plan.moves:
        lines.append(f"  move {src} -> {dst} (symlink {src} -> {rel_target})")
    for link, old_target, new_target in plan.rewrites:
        lines.append(f"  repoint {link}: {old_target} -> {new_target}")
    if plan.holders and not applied:
        lines.append("Active session locks (stop CLIs before --apply):")
        lines += [f"  - {item}" for item in plan.holders]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m pythia.interaction.migrate_home",
        description="Migrate ~/.pythia/{root,wiki,mail} to ~/.pythia/interaction/ with compat symlinks.",
    )
    parser.add_argument("--pythia-dir", type=Path, default=None, help="Override ~/.pythia directory.")
    parser.add_argument("--apply", action="store_true", help="Perform the migration (default: dry run).")
    parser.add_argument("--force", action="store_true", help="Proceed even if session locks are held.")
    args = parser.parse_args(argv)
    try:
        if args.apply:
            plan = apply_migration(args.pythia_dir, force=args.force)
            print(format_plan(plan, applied=True))
            return 0
        plan = plan_migration(args.pythia_dir)
        print(format_plan(plan, applied=False))
        return 1 if plan.conflicts else 0
    except (OSError, RuntimeError) as exc:
        print(f"migrate_home failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
