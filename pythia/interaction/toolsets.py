"""Named model toolsets for the interaction CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Mapping, Tuple


TOOLSET_DEFAULT = "default"
TOOLSET_CODEX_CLASSIC = "codex-classic"
TOOLSET_ICRON = "icron"
TOOLSET_NONE = "none"


@dataclass(frozen=True)
class Toolset:
    """Resolved model toolset."""

    name: str
    local_tools: bool
    icron: bool


TOOLSETS: Mapping[str, Toolset] = {
    TOOLSET_DEFAULT: Toolset(
        name=TOOLSET_DEFAULT,
        local_tools=True,
        icron=True,
    ),
    TOOLSET_CODEX_CLASSIC: Toolset(
        name=TOOLSET_CODEX_CLASSIC,
        local_tools=True,
        icron=False,
    ),
    TOOLSET_ICRON: Toolset(
        name=TOOLSET_ICRON,
        local_tools=False,
        icron=True,
    ),
    TOOLSET_NONE: Toolset(
        name=TOOLSET_NONE,
        local_tools=False,
        icron=False,
    ),
}

TOOLSET_ALIASES: Mapping[str, str] = {
    "codex": TOOLSET_CODEX_CLASSIC,
}

TOOLSET_NAMES: Tuple[str, ...] = (
    TOOLSET_DEFAULT,
    TOOLSET_CODEX_CLASSIC,
    *TOOLSET_ALIASES.keys(),
    TOOLSET_ICRON,
    TOOLSET_NONE,
)


def parse_toolset(value: str) -> str:
    """Validate a toolset name or alias and return its canonical name."""
    if not isinstance(value, str):
        raise ValueError(f"expected one of {', '.join(TOOLSET_NAMES)}")
    canonical = TOOLSET_ALIASES.get(value, value)
    if canonical not in TOOLSETS:
        raise ValueError(
            f"unknown toolset {value!r}; expected one of {', '.join(TOOLSET_NAMES)}"
        )
    return canonical


def toolset_argument(value: str) -> str:
    """argparse type for ``--toolset``."""
    try:
        return parse_toolset(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def resolve_toolset(args: object) -> Toolset:
    """Resolve the active :class:`Toolset` from parsed CLI arguments."""
    explicit = getattr(args, "toolset", None)
    if explicit is not None:
        return TOOLSETS[parse_toolset(explicit)]
    legacy = getattr(args, "enable_default_tools", None)
    if legacy is False:
        return TOOLSETS[TOOLSET_NONE]
    return TOOLSETS[TOOLSET_DEFAULT]


__all__ = [
    "TOOLSET_ALIASES",
    "TOOLSET_CODEX_CLASSIC",
    "TOOLSET_DEFAULT",
    "TOOLSET_ICRON",
    "TOOLSET_NAMES",
    "TOOLSET_NONE",
    "TOOLSETS",
    "Toolset",
    "parse_toolset",
    "resolve_toolset",
    "toolset_argument",
]
