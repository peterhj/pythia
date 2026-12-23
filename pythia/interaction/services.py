"""Host service registry and session orientation (``motd``) for ``icron``.

Providing one stable ``services`` object in ``icron`` lets optional host
capabilities (such as ``mail``, ``wiki``, and ``hydrogen_google_search``) be
added, removed, or modified without changing ``icron``'s tool description in
model contexts.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Dict
from typing import Iterator
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union


SERVICES_NAME = "services"
SERVICES_SENTENCE = (
    "services: optional host services in this session; services.list() or "
    "help('services') shows what is active and how to use each one."
)
MOTD_ENV = "PYTHIA_MOTD"
MOTD_OFF = "none"
MAX_MOTD_BYTES = 4096

_RESERVED_ATTRS = frozenset((
    "attach",
    "bind_identity",
    "close",
    "get",
    "help",
    "help_for",
    "help_for_object",
    "list",
    "motd_lines",
    "register",
    "startup_notices",
    "unregister",
))


def default_motd_path() -> Path:
    """Default operator MOTD file: ``~/.pythia/interaction/MOTD.md``."""
    return Path.home() / ".pythia" / "interaction" / "MOTD.md"


def motd_path(option: Optional[str] = None) -> Optional[Path]:
    """Resolve the optional MOTD file path, or ``None`` when disabled (``none``)."""
    value = option if option is not None else os.environ.get(MOTD_ENV)
    if value is None or not value.strip():
        return default_motd_path()
    if value.strip() == MOTD_OFF:
        return None
    return Path(value).expanduser().absolute()


def _shown_path(path: Path) -> str:
    text = str(path)
    home = str(Path.home())
    if text == home:
        return "~"
    prefix = home.rstrip(os.sep) + os.sep
    if text.startswith(prefix):
        return "~" + os.sep + text[len(prefix):]
    return text


@dataclass
class ServiceContext:
    """Host resources passed to services when attached to a CLI session."""

    private_dir: Optional[Path] = None
    post_notice: Optional[Callable[[str], None]] = None
    headless: bool = False
    identity: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ServiceInfo:
    """Public summary row returned by ``services.list()``."""

    name: str
    summary: str

    def __repr__(self) -> str:
        return f"{self.name}: {self.summary}"


@dataclass(frozen=True)
class Service:
    """One runtime service exposed as ``services.<name>`` in ``icron`` code."""

    name: str
    value: object
    summary: str
    reference: Optional[Union[str, Callable[[], str]]] = None
    attach: Optional[Callable[[ServiceContext], None]] = None
    bind_identity: Optional[Callable[[Mapping[str, object]], None]] = None
    startup_notices: Optional[Callable[..., Sequence[str]]] = None
    motd_line: Optional[Callable[[], Optional[str]]] = None
    close: Optional[Callable[[], Optional[str]]] = None

    def __post_init__(self) -> None:
        if (not isinstance(self.name, str) or not self.name.isidentifier()
                or self.name.startswith("_") or self.name in _RESERVED_ATTRS):
            raise ValueError(f"invalid service name: {self.name!r}")
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise ValueError("service summary must be nonblank text")
        if self.reference is not None and not isinstance(self.reference, str) \
                and not callable(self.reference):
            raise TypeError("service reference must be str, callable, or None")

    def render_reference(self) -> str:
        if callable(self.reference):
            return self.reference()
        if isinstance(self.reference, str):
            return self.reference
        return f"{self.name}: {self.summary.strip()}"


class Services:
    """Thread-safe container of optional host services exposed as ``services``."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._services: Dict[str, Service] = {}
        self._context: Optional[ServiceContext] = None

    def register(self, service: Service) -> None:
        """Register or replace ``service``; attaches immediately if already attached."""
        if not isinstance(service, Service):
            raise TypeError("service must be Service")
        with self._lock:
            self._services[service.name] = service
            context = self._context
        if context is not None:
            if service.attach is not None:
                service.attach(context)
            if context.identity and service.bind_identity is not None:
                service.bind_identity(dict(context.identity))

    def unregister(self, name: str) -> Optional[Service]:
        """Remove and return the named service, or ``None`` if absent."""
        with self._lock:
            return self._services.pop(name, None)

    def get(self, name: str, default: object = None) -> object:
        """Return the live value for ``name``, or ``default``."""
        with self._lock:
            found = self._services.get(name)
        return default if found is None else found.value

    def list(self) -> Tuple[ServiceInfo, ...]:
        """Return active services as ``ServiceInfo(name, summary)`` entries."""
        with self._lock:
            return tuple(
                ServiceInfo(service.name, service.summary.strip())
                for service in self._services.values()
            )

    @property
    def identity(self) -> Dict[str, object]:
        """Current session identity mapping (name, number, key, context)."""
        with self._lock:
            return {} if self._context is None else dict(self._context.identity)

    def help(self, name: Optional[str] = None) -> str:
        """List active services, or return the named service's reference."""
        if name is None:
            entries = self.list()
            if not entries:
                return (
                    "services: no optional host services are active in this session.\n"
                    "services.list() returns active entries; help('motd') describes shared "
                    "resources and peer conventions."
                )
            lines = [
                "services: active host services in this session (access as services.<name>):",
                *(f"  {entry.name}: {entry.summary}" for entry in entries),
                "Use help('services.<name>') or help(services.<name>) for details.",
            ]
            return "\n".join(lines)
        if not isinstance(name, str):
            raise TypeError("service name must be a string")
        found = self.help_for(name)
        if found is None:
            names = ", ".join(entry.name for entry in self.list()) or "none"
            raise KeyError(f"no active service named {name!r} (active: {names})")
        return found

    def help_for(self, subname: str) -> Optional[str]:
        """Resolve dotted sub-names such as ``'mail'`` or ``'mail.read'``."""
        key = subname.strip()
        key = key[:-2] if key.endswith("()") else key
        head = key.split(".", 1)[0]
        with self._lock:
            service = self._services.get(head)
        return None if service is None else service.render_reference()

    def help_for_object(self, thing: object) -> Optional[str]:
        """Resolve a service's live value or bound method for code's ``help(obj)``."""
        with self._lock:
            services = tuple(self._services.values())
        for service in services:
            if thing is service.value or getattr(thing, "__self__", None) is service.value:
                return service.render_reference()
        return None

    def attach(self, context: ServiceContext) -> None:
        """Attach host runtime resources to all registered and future services."""
        with self._lock:
            self._context = context
            services = tuple(self._services.values())
        for service in services:
            if service.attach is not None:
                service.attach(context)

    def bind_identity(self, identity: Mapping[str, object]) -> None:
        """Record session identity (name, root number, key) and notify services."""
        snapshot = dict(identity)
        with self._lock:
            if self._context is None:
                self._context = ServiceContext(identity=snapshot)
            else:
                self._context.identity = snapshot
            services = tuple(self._services.values())
        for service in services:
            if service.bind_identity is not None:
                service.bind_identity(dict(snapshot))

    def startup_notices(self, *, local_tools: bool) -> Tuple[str, ...]:
        """Collect display-only startup notices from active services."""
        with self._lock:
            services = tuple(self._services.values())
        notices: List[str] = []
        for service in services:
            if service.startup_notices is not None:
                notices.extend(service.startup_notices(local_tools=local_tools))
        return tuple(notices)

    def motd_lines(self) -> Tuple[str, ...]:
        """Collect concise per-service lines for ``help('motd')``."""
        with self._lock:
            services = tuple(self._services.values())
        lines: List[str] = []
        for service in services:
            if service.motd_line is not None:
                line = service.motd_line()
                if line:
                    lines.append(line.strip())
            else:
                lines.append(f"{service.name}: {service.summary.strip()}")
        return tuple(lines)

    def close(self) -> Tuple[str, ...]:
        """Close all registered services, returning any trailing warning lines."""
        with self._lock:
            services = tuple(reversed(self._services.values()))
        warnings: List[str] = []
        for service in services:
            if service.close is None:
                continue
            warning = service.close()
            if warning:
                warnings.append(warning)
        return tuple(warnings)

    def __getattr__(self, name: str) -> object:
        with self._lock:
            service = self._services.get(name)
        if service is None:
            raise AttributeError(name)
        return service.value

    def __getitem__(self, name: str) -> object:
        with self._lock:
            service = self._services.get(name)
        if service is None:
            raise KeyError(name)
        return service.value

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return isinstance(name, str) and name in self._services

    def __iter__(self) -> Iterator[str]:
        with self._lock:
            return iter(tuple(self._services))

    def __len__(self) -> int:
        with self._lock:
            return len(self._services)

    def __repr__(self) -> str:
        names = ", ".join(self)
        return f"<services: {names or 'none'}>"


def _read_motd_file(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    truncated = len(raw) > MAX_MOTD_BYTES
    text = raw[:MAX_MOTD_BYTES].decode("utf-8", errors="replace").strip()
    if not text:
        return None
    if truncated:
        text += f"\n...(truncated at {MAX_MOTD_BYTES} bytes; see {_shown_path(path)})"
    return text


def build_motd(
    *,
    services: Services,
    identity: Mapping[str, object],
    registry_dir: Optional[Path] = None,
    mail_dir: Optional[Path] = None,
    mail_summary: Optional[str] = None,
    wiki_dir: Optional[Path] = None,
    motd_file: Optional[Path] = None,
) -> str:
    """Render concise dynamic orientation text for ``help('motd')``."""
    name = identity.get("name")
    number = identity.get("number")
    key = identity.get("key")
    parts = []
    if isinstance(name, str) and name:
        parts.append(name)
    meta = []
    if isinstance(number, int):
        meta.append(f"root #{number}")
    if isinstance(key, str) and key:
        meta.append(key)
    if meta:
        label = f"{parts[0]} ({', '.join(meta)})" if parts else ", ".join(meta)
    else:
        label = parts[0] if parts else "unnamed"
    lines = [f"Session: {label}", "Shared resources:"]
    if mail_summary:
        lines.append(f"  mail: {mail_summary}")
    elif mail_dir is not None:
        lines.append(
            f"  mail: {_shown_path(mail_dir)}/ "
            "(YYYYMMDDTHHMMSSZ-<from>-to-<to>[-<topic>]-<4hex>.md)"
        )
    if registry_dir is not None:
        lines.append(
            f"  roots: {_shown_path(registry_dir)}/ "
            "(list peers: python3 -m pythia.interaction.cli --list-roots)"
        )
    if wiki_dir is not None:
        lines.append(f"  wiki: {_shown_path(wiki_dir)}/ (start page: Index; services.wiki)")
    if len(lines) == 2 and not any(line.startswith(("mail:", "wiki:")) for line in services.motd_lines()):
        lines.append("  none configured")
    service_lines = services.motd_lines()
    if service_lines:
        lines.append("Active services:")
        lines.extend(f"  {line}" for line in service_lines)
    else:
        lines.append("Active services: none")
    lines.append("Use services.list() or help('services.<name>') for details.")
    extra = _read_motd_file(motd_file)
    if extra:
        lines.extend(["", f"Local notes ({_shown_path(motd_file)}):", extra])
    return "\n".join(lines)


__all__ = [
    "MAX_MOTD_BYTES",
    "MOTD_ENV",
    "MOTD_OFF",
    "SERVICES_NAME",
    "SERVICES_SENTENCE",
    "Service",
    "ServiceContext",
    "ServiceInfo",
    "Services",
    "build_motd",
    "default_motd_path",
    "motd_path",
]
