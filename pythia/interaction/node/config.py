"""The node server's settings: ``~/.pythia/node.ini``, read as the server starts, if
it's there, whose ``[node]`` gives the defaults of its options, and whose ``[remote
NAME]`` sections its remote nodes; and whose ``[gateway]`` and ``[acme]`` say what the
gateway's certificate is, and how ``python3 -m pythia.interaction.node.gateway.acme``
gets it from an ACME CA (``gateway/acme/``). ``--config FILE`` reads FILE in its place,
and ``--config none`` reads none; so does ``$PYTHIA_NODE_CONFIG``, without the option.

A remote node is another machine with pythia, as pythia's ``install.py -e`` installs
it, which ssh reaches from this one, logging in by a key or an agent, never by a
password. The server shows its root contexts too, after this node's, at
``/TOKEN/n/NAME/``, by a node server that ssh starts there, on its standard streams,
at the first request (``remote.py``), which reads the remote's own node.ini, but for
its remotes. NAME is a host's name: letters, digits, '.', '_' and '-', from a letter or
a digit. For example::

    [node]
    port = 8766

    [remote cloud-0]
    host = cloud-0.example.org
    user = me

Every key is optional. A path is absolute, or from the home directory, as ``~/`` may
say: this node's for its own, the remote's for a remote's. ``[node]``'s keys, which the
options override, each as its option says:

- ``registry = DIR``: the registry whose root contexts to show, or ``none``; else
  ``$PYTHIA_REGISTRY``, else ``~/.pythia/interaction``.
- ``store = DIR``: where the glui view keeps what it keeps, or ``none``, to keep
  nothing; else ``~/.pythia/node``.
- ``port = N``: the port to serve on, on 127.0.0.1 only, or 0 for a free one; else
  8765.
- ``style = NAME``: the style that plain pages show in; else log-dark.

``[remote NAME]``'s, for the remote named NAME, which ``--remote NAME`` takes the place
of:

- ``host = HOST``: what ssh reaches: a host's name or address, or a ``Host`` of
  ``~/.ssh/config``, maybe as ``USER@HOST``; else NAME.
- ``user = USER``, ``port = N``, ``identity = FILE``: ssh's ``-l USER``, ``-p N`` and
  ``-i FILE``, FILE being a private key's, on this node.
- ``options = ...``: more of ssh's options, split into words as a shell splits them,
  such as ``-o ProxyJump=gateway``.
- ``pythia = DIR``: where pythia is there, the directory that holds its package, which
  goes on its Python's PYTHONPATH; else ``.pythia/lib/pythia-dev``, which pythia's
  installer links to its checkout; empty, for a Python that finds pythia alone.
- ``python = COMMAND``: the Python there, 3.9 or later; else ``python3``.
- ``registry = DIR``: the registry there; else the remote's own, as its node.ini, or
  its default, says.
- ``timeout = SECONDS``: how long a request waits for it, 3600 at most, before its
  process is ended, to start again at the next request; else 30.
- ``command = ...``: the command that reaches it, in the place of those keys but
  ``timeout``, split into words as a shell splits them: for a node that ssh doesn't
  reach so, or one tried on this node, such as ``python3 -m pythia.interaction.node
  --stdio --registry DIR``.

``[gateway]``'s key, for the node gateway's certificate (and later its listener);
``[https]`` is accepted as its old spelling, but not alongside it:

- ``names = NAME ...``: the certificate's names, 1 to 10, separated by spaces or lines.
  Each is in lowercase, of two labels or more and 253 characters at most, each label 1 to
  63 of letters, digits and '-', from a letter or a digit to one; an IDN by its ``xn--``
  form; not a wildcard, an address, or a name with a final dot; none twice. None may have
  a label that holds this machine's hostname, which stays out of DNS, as its addresses
  do. Required.

``[acme]``'s, for the CA that gives it, by DNS-01 challenges written through
Cloudflare's DNS API:

- ``directory = letsencrypt``, ``letsencrypt-staging``, or the URL of a CA's ACME
  directory, by ``https://`` (by ``http://`` only on 127.0.0.1, for tests). Required.
- ``agree = yes``: agrees to the CA's terms, those that its directory names when the
  account is made, which needs it.
- ``cloudflare = FILE``: the file of a Cloudflare API token that can read each name's
  zone and edit its DNS records, on one line; a file that only you can read. Required.
- ``contact = mailto:ADDRESS ...``: the account's contacts; else none.
- ``profile = NAME``: a profile that the directory lists, such as Let's Encrypt's
  ``classic``, ``tlsserver`` or ``shortlived``; else the CA's own.
- ``ca_file = FILE``: the roots that HTTPS to the CA and to Cloudflare trusts, as PEM;
  else the system's.
- ``state = DIR``: where the account, the certificate and their keys are kept; else
  ``~/.pythia/node/acme``.

The gateway schema and its validation live in ``gateway/config.py``. Neither section
is required to run a local node; the ACME command requires both.

A value may go on over lines that start with a space. A file that isn't as this says
stops the server, which says where.
"""

from __future__ import annotations

import configparser
import ipaddress
import os
import re
import shlex
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from .._config_file import read_config_bytes
from .contexts import shown_path
from .gateway import config as gateway_config
from ._settings import OFF, Invalid, here as _here, known as _known, listed as _listed
from .http_client import validate_upstream_url
from .remote import NAME, PYTHIA, PYTHON, TIMEOUT, Way, ssh_command

# What names the settings' file in place of ~/.pythia/node.ini, or none.
ENV = "PYTHIA_NODE_CONFIG"
MAX_BYTES = 64 * 1024
NODE_KEYS = ("registry", "store", "port", "style", "token_file")
REMOTE_KEYS = ("host", "user", "port", "identity", "options", "pythia", "python",
               "registry", "timeout", "command", "url", "token_file", "ca_file",
               "allow_insecure_http")
_HTTP_REMOTE_KEYS = ("url", "token_file", "ca_file", "allow_insecure_http")
EDGE_KEYS = ("bind", "port", "upstream", "upstream_token_file", "secret_file", "static_dir",
             "public_hosts", "behind_tls", "cert", "key", "acme_state", "acme_name",
             "allow_cidrs", "allow_cidrs_file", "ca_file", "allow_insecure_http", "timeout",
             "max_requests")
MAX_TIMEOUT = 3600.0
MAX_EDGE_REQUESTS = 1024
_DIGITS = re.compile(r"[0-9]+\Z")
_SECONDS = re.compile(r"[0-9]+(?:\.[0-9]+)?\Z")
# A host or a user, as ssh takes one: a word, which doesn't start as an option does.
_SSH_WORD = re.compile(r"[^\s-]\S*\Z")
_HOST_PORT = re.compile(r"(?:\[[0-9A-Fa-f:]+\]|[A-Za-z0-9._-]+)(?::[0-9]{1,5})?\Z")


class EdgeSettings(NamedTuple):
    """``[edge]``: settings for the proxy variant of the node server (``edge.py``)."""

    bind: Optional[str] = None
    port: Optional[int] = None
    upstream: Optional[str] = None
    upstream_token_file: Optional[str] = None
    secret_file: Optional[str] = None
    static_dir: Optional[str] = None
    public_hosts: Tuple[str, ...] = ()
    behind_tls: bool = False
    cert: Optional[str] = None
    key: Optional[str] = None
    acme_state: Optional[str] = None
    acme_name: Optional[str] = None
    allow_cidrs: Tuple[str, ...] = ()
    allow_cidrs_file: Optional[str] = None
    ca_file: Optional[str] = None
    allow_insecure_http: bool = False
    timeout: Optional[float] = None
    max_requests: Optional[int] = None


class Settings(NamedTuple):
    """What the settings say, None for what they don't, and the file they're from."""

    path: Optional[Path] = None
    registry: Optional[str] = None
    store: Optional[str] = None
    port: Optional[int] = None
    style: Optional[str] = None
    remotes: Tuple[Way, ...] = ()
    gateway: Optional[gateway_config.Gateway] = None
    acme: Optional[gateway_config.Acme] = None
    token_file: Optional[str] = None
    edge: Optional[EdgeSettings] = None


def default_path() -> Path:
    return Path.home() / ".pythia" / "node.ini"


def read(option: Optional[str] = None) -> Settings:
    """The settings: from ``option`` (``--config``), else ``$PYTHIA_NODE_CONFIG``, else
    ``~/.pythia/node.ini``, if it's there; ``none`` reads none. A relative path is from
    the launch directory. Raises Invalid."""
    value = option if option is not None else os.environ.get(ENV)
    if value is not None and value.strip() == OFF:
        return Settings()
    given = value is not None and bool(value.strip())
    path = Path(value).expanduser().absolute() if given else default_path()
    shown = shown_path(path)
    try:
        data = read_config_bytes(path, MAX_BYTES)
    except FileNotFoundError:
        if given:
            raise Invalid(f"{shown}: there's no such file") from None
        return Settings()
    except OSError as exc:
        raise Invalid(f"{shown}: it can't be read: {exc.strerror or exc}") from None
    except ValueError as exc:  # not a file, or too long
        raise Invalid(f"{shown}: it can't be read: {str(exc).rstrip('.')}") from None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise Invalid(f"{shown}: it isn't UTF-8 text") from None
    return parse(text, shown)._replace(path=path)


def parse(text: str, source: str = "node.ini", home: Optional[Path] = None,
          hostname: Optional[str] = None) -> Settings:
    """The settings that ``text`` says, ``source`` being where it's from, as an error
    says, ``home`` the home directory, and ``hostname`` this machine's (by default, as
    the system says it), which no name in ``[gateway]`` may hold. Raises Invalid."""
    home = Path.home() if home is None else home
    parser = configparser.ConfigParser(
        interpolation=None, strict=True, delimiters=("=",), comment_prefixes=("#", ";"),
        inline_comment_prefixes=None, empty_lines_in_values=False, default_section="\0")
    parser.optionxform = str  # keys as written
    try:
        parser.read_string(text, source=source)
    except configparser.Error as exc:
        raise Invalid(f"{source}: {_syntax(exc, text.splitlines())}") from None
    node: Optional[dict] = None
    remotes: Dict[str, Way] = {}
    gateway: Optional[gateway_config.Gateway] = None
    acme: Optional[gateway_config.Acme] = None
    edge: Optional[EdgeSettings] = None
    for section in parser.sections():
        values = {key: parser.get(section, key) for key in parser.options(section)}
        where, words = f"{source}: [{section}]", section.split()
        if words == ["node"]:
            if node is not None:
                raise Invalid(f"{where}: [node] comes twice")
            node = _node(values, where, home)
        elif len(words) == 2 and words[0] == "remote":
            name = words[1]
            if not NAME.match(name):
                raise Invalid(f"{where}: {name!r} isn't a node's name: letters, digits, "
                              "'.', '_' and '-', from a letter or a digit")
            if name in remotes:
                raise Invalid(f"{where}: remote {name} comes twice")
            remotes[name] = _remote(name, values, where, home)
        elif words in (["gateway"], ["https"]):
            if gateway is not None:
                raise Invalid(f"{where}: [gateway] (or its [https] alias) comes twice")
            gateway = gateway_config.gateway(values, where, hostname)
        elif words == ["acme"]:
            if acme is not None:
                raise Invalid(f"{where}: [acme] comes twice")
            acme = gateway_config.acme(values, where, home)
        elif words == ["edge"]:
            if edge is not None:
                raise Invalid(f"{where}: [edge] comes twice")
            edge = _edge(values, where, home)
        else:
            raise Invalid(f"{where} isn't a section of node.ini: give [node], [remote NAME], "
                          "[gateway] ([https] is an alias), [acme] or [edge]")
    return Settings(remotes=tuple(remotes.values()), gateway=gateway, acme=acme, edge=edge,
                    **(node or {}))


def _syntax(exc: configparser.Error, lines: Sequence[str]) -> str:
    """What's wrong with the text as INI, and where."""
    lineno = getattr(exc, "lineno", None)
    if lineno is None and getattr(exc, "errors", None):
        lineno = exc.errors[0][0]
    line = lines[lineno - 1].strip() if lineno and lineno <= len(lines) else ""
    if isinstance(exc, configparser.DuplicateSectionError):
        what = f"[{exc.section}] comes twice"
    elif isinstance(exc, configparser.DuplicateOptionError):
        what = f"[{exc.section}] has {exc.option} twice"
    elif isinstance(exc, configparser.MissingSectionHeaderError):
        what = f"{line!r} comes before any [section]"
    elif isinstance(exc, configparser.ParsingError):
        what = f"{line!r} isn't a [section], or a key = value"
    else:
        what = str(exc).splitlines()[0]
    return f"line {lineno}: {what}" if lineno else what


def _node(values: Dict[str, str], where: str, home: Path) -> dict:
    """[node]'s settings, by name."""
    _known(values, NODE_KEYS, where)
    node: dict = {}
    for key in ("registry", "store", "token_file"):
        if key in values:
            node[key] = _here(values[key], f"{where} {key}", home, off=True)
    if "port" in values:
        node["port"] = _port(values["port"], f"{where} port", lowest=0)
    if "style" in values:
        style = values["style"]
        if not style or any(each.isspace() for each in style):
            raise Invalid(f"{where} style: give a style's name")
        node["style"] = style
    return node


def _remote(name: str, values: Dict[str, str], where: str, home: Path) -> Way:
    """A [remote NAME]'s way to it."""
    _known(values, REMOTE_KEYS, where)
    timeout = (_seconds(values["timeout"], f"{where} timeout") if "timeout" in values
               else TIMEOUT)
    if any(key in values for key in _HTTP_REMOTE_KEYS):
        also = [key for key in REMOTE_KEYS if key in values
                and key not in (*_HTTP_REMOTE_KEYS, "timeout")]
        if also:
            raise Invalid(f"{where}: HTTP url reaches it in the place of {_listed(also)}: "
                          "give one or the other")
        if "url" not in values:
            raise Invalid(f"{where}: give url = http://127.0.0.1:PORT (or https://...)")
        if "token_file" not in values:
            raise Invalid(f"{where}: give token_file = FILE for an HTTP remote")
        allow_insecure = _yes_no(values["allow_insecure_http"],
                                 f"{where} allow_insecure_http") \
            if "allow_insecure_http" in values else False
        try:
            target = validate_upstream_url(values["url"], allow_insecure_http=allow_insecure)
        except ValueError as exc:
            raise Invalid(f"{where} url: {exc}") from None
        token_file = _here(values["token_file"], f"{where} token_file", home)
        ca_file = _here(values["ca_file"], f"{where} ca_file", home) if "ca_file" in values else None
        return Way(name, (), timeout, target.base_url, token_file, ca_file, allow_insecure)
    if "command" in values:
        also = [key for key in REMOTE_KEYS if key in values and key not in
                ("command", "timeout")]
        if also:
            raise Invalid(f"{where}: its command reaches it in the place of {_listed(also)}: "
                          "give one or the other")
        return Way(name, _words(values["command"], f"{where} command"), timeout)
    host = _ssh_word(values.get("host", name), f"{where} host", "host")
    user = _ssh_word(values["user"], f"{where} user", "user") if "user" in values else None
    port = _port(values["port"], f"{where} port", lowest=1) if "port" in values else None
    identity = (_here(values["identity"], f"{where} identity", home)
                if "identity" in values else None)
    options = _words(values.get("options", ""), f"{where} options", empty=True)
    pythia = _there(values.get("pythia", PYTHIA), f"{where} pythia", empty=True)
    python = (_words(values["python"], f"{where} python") if "python" in values
              else list(PYTHON))
    registry = (_there(values["registry"], f"{where} registry") if "registry" in values
                else None)
    return Way(name, ssh_command(host, user=user, port=port, identity=identity,
                                 options=options, pythia=pythia, python=python,
                                 registry=registry), timeout)


def _edge(values: Dict[str, str], where: str, home: Path) -> EdgeSettings:
    """[edge]'s settings for the proxy variant of the node server."""
    _known(values, EDGE_KEYS, where)
    bind = values.get("bind")
    if bind is not None:
        bind = bind.strip()
        if not bind or any(ch.isspace() for ch in bind):
            raise Invalid(f"{where} bind: give a host or IP address")
    port = _port(values["port"], f"{where} port", lowest=0) if "port" in values else None
    allow_insecure = (_yes_no(values["allow_insecure_http"], f"{where} allow_insecure_http")
                      if "allow_insecure_http" in values else False)
    upstream = None
    if "upstream" in values:
        try:
            upstream = validate_upstream_url(values["upstream"],
                                             allow_insecure_http=allow_insecure).base_url
        except ValueError as exc:
            raise Invalid(f"{where} upstream: {exc}") from None
    paths = {}
    for key in ("upstream_token_file", "secret_file", "static_dir", "cert", "key",
                "acme_state", "allow_cidrs_file", "ca_file"):
        paths[key] = _here(values[key], f"{where} {key}", home) if key in values else None
    public_hosts: Tuple[str, ...] = ()
    if "public_hosts" in values:
        hosts = values["public_hosts"].split()
        for host in hosts:
            if not _HOST_PORT.match(host):
                raise Invalid(f"{where} public_hosts: {host!r} isn't a valid host[:port]")
        public_hosts = tuple(hosts)
    behind_tls = (_yes_no(values["behind_tls"], f"{where} behind_tls")
                  if "behind_tls" in values else False)
    acme_name = values.get("acme_name")
    if acme_name is not None:
        acme_name = acme_name.strip()
        if not acme_name or any(ch.isspace() for ch in acme_name):
            raise Invalid(f"{where} acme_name: give a certificate name")
    allow_cidrs: Tuple[str, ...] = ()
    if "allow_cidrs" in values:
        cidrs = values["allow_cidrs"].split()
        for cidr in cidrs:
            try:
                ipaddress.ip_network(cidr, strict=False)
            except ValueError:
                raise Invalid(f"{where} allow_cidrs: {cidr!r} isn't an IP or CIDR") from None
        allow_cidrs = tuple(cidrs)
    timeout = (_seconds(values["timeout"], f"{where} timeout") if "timeout" in values else None)
    max_requests = None
    if "max_requests" in values:
        raw = values["max_requests"]
        num = int(raw) if _DIGITS.match(raw) else 0
        if not 1 <= num <= MAX_EDGE_REQUESTS:
            raise Invalid(f"{where} max_requests: {raw!r} isn't 1 to {MAX_EDGE_REQUESTS}")
        max_requests = num
    return EdgeSettings(
        bind=bind, port=port, upstream=upstream, public_hosts=public_hosts,
        behind_tls=behind_tls, acme_name=acme_name, allow_cidrs=allow_cidrs,
        allow_insecure_http=allow_insecure, timeout=timeout, max_requests=max_requests,
        **paths,
    )


def _yes_no(value: str, where: str) -> bool:
    low = value.strip().lower()
    if low == "yes":
        return True
    if low == "no":
        return False
    raise Invalid(f"{where}: give yes or no")


def _there(value: str, where: str, *, empty: bool = False) -> str:
    """A path on a remote, as its shell takes one there: absolute, or from its home
    directory, where ssh starts; or nothing, if it may be."""
    if not value and empty:
        return ""
    if not value or "\n" in value:
        raise Invalid(f"{where}: give a path, on one line")
    if value == "~" or value.startswith("~/"):
        return value[2:].lstrip("/") or "."
    if value.startswith("~"):
        raise Invalid(f"{where}: {value!r}: give a path from the home directory there, "
                      "or an absolute one")
    return value


def _port(value: str, where: str, *, lowest: int) -> int:
    port = int(value) if _DIGITS.match(value) else -1
    if not lowest <= port <= 65535:
        raise Invalid(f"{where}: {value!r} isn't a port: give {lowest} to 65535")
    return port


def _seconds(value: str, where: str) -> float:
    seconds = float(value) if _SECONDS.match(value) else 0.0
    if not 0 < seconds <= MAX_TIMEOUT:
        raise Invalid(f"{where}: {value!r} isn't a timeout: give seconds, more than 0 and "
                      f"{MAX_TIMEOUT:g} at most")
    return seconds


def _ssh_word(value: str, where: str, what: str) -> str:
    if not _SSH_WORD.match(value):
        raise Invalid(f"{where}: {value!r} isn't a {what} that ssh takes: a word that "
                      "doesn't start with '-'")
    return value


def _words(value: str, where: str, *, empty: bool = False) -> List[str]:
    """``value``, split into words as a shell splits them."""
    try:
        words = shlex.split(value)
    except ValueError as exc:  # No closing quotation
        raise Invalid(f"{where}: {exc}") from None
    if not words and not empty:
        raise Invalid(f"{where}: give a command")
    return words
