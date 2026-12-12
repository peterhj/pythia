"""In-memory V4A & unified-diff bridge reusing `pythia.interaction.local_tools.patch`.

Delegates parsing and hunk application directly to Pythia's canonical `_parse_patch` and
`_apply_hunks` (ensuring 100% behavioral & error-diagnostic parity with live `apply_patch`),
adding hunk inversion (`invert_hunk`) for backward time-travel VFS reconstruction.
"""
from __future__ import annotations

from typing import List, Tuple

from ..local_tools._patch_report import compose
from ..local_tools.patch import _Hunk, _PatchOperation, _apply_hunks, _parse_patch

PatchHunk = _Hunk
PatchOp = _PatchOperation


def parse_patch(patch_text: str) -> List[PatchOp]:
    """Parse a V4A (`*** Begin Patch`) or unified-diff patch via Pythia's canonical parser."""
    return list(_parse_patch(patch_text))


def invert_hunk(hunk: PatchHunk) -> PatchHunk:
    """Swap `-` and `+` rows to invert a hunk backward in time."""
    inv_rows = tuple(
        ("+" if op == "-" else ("-" if op == "+" else op), txt)
        for op, txt in hunk.rows
    )
    return _Hunk(
        rows=inv_rows,
        end_of_file=hunk.end_of_file,
        anchor=hunk.anchor,
        old_start_hint=None,
        is_unified=False,
    )


def apply_hunks_to_lines(
    lines: List[str],
    hunks: Tuple[PatchHunk, ...],
    *,
    path: str = "",
) -> List[str]:
    """Apply a sequence of `_Hunk`s to an in-memory list of lines using Pythia's canonical matcher."""
    raw = "\n".join(lines) + ("\n" if lines else "")
    rendered, problems = _apply_hunks(raw, hunks, path or "<memory>")
    if problems or rendered is None:
        raise ValueError(compose(problems))
    return rendered.splitlines()
