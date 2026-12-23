"""Agent context interface (ACI) version and tool-surface digest.

``ACI_VERSION`` tracks intentional changes to the framework-controlled context
observed by model samples (tool order, descriptions, parameter schemas, and
built-in framing). Legacy saves without ``aci_version`` (or with ``0``) predate
ACI tracking.

``tools_digest()`` hashes the ordered ``ToolSpec`` tuple canonically so tests
can catch unbumped tool-surface drift while dynamic runtime state (active
services, ``MOTD.md``, mail, wiki pages) changes without altering the digest.
"""

from __future__ import annotations

import hashlib
import json
from typing import Sequence

from .environment import ToolSpec


ACI_VERSION = 1


def tools_digest(specs: Sequence[ToolSpec]) -> str:
    """SHA-256 hex digest of ordered ``ToolSpec`` definitions."""
    payload = [
        {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        }
        for spec in specs
    ]
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = ["ACI_VERSION", "tools_digest"]
