"""The node server's HTTP server: on 127.0.0.1 only, behind a token, and reading only,
but for its view's store.

Every URL starts with the token, 32 random bytes made new for each run and
compared in constant time; any other path is a plain 404. The Host header
must name loopback (127.0.0.1, localhost or [::1]) at any port, so that a
DNS-rebinding page can't name it while an SSH forward from another port
still works.

Its pages are the glui view's (``view.py``): the roots at ``/TOKEN/``, a root's log
at ``/TOKEN/c/N``, and a page of the node's wiki at ``/TOKEN/w/PATH``. What they ask
for is under ``/TOKEN/lem/``, where they were themselves before they took the place of
the plain pages (``pages.py``), which are under ``/TOKEN/legacy/`` since; a page's
address under ``/TOKEN/lem/`` leads to its place now (308).

GET and HEAD are answered; and POST, which changes the glui
view's store (``store.py``), alone: at ``/TOKEN/lem/store/NAME``, which
replaces its settings, or the wiki's tabs, ``/TOKEN/lem/stars/N``, which
sets or clears a star in root N's log, and ``/TOKEN/lem/roots/N``, which
sets root N's label and tags; from a page of the server's own origin (its
Origin header), with the header that only the view's scripts send
(``STORE_HEADER``), as JSON of a few KB at most. Every response has
``nosniff``, ``no-store`` and ``no-referrer``, and a CSP: the plain pages'
allows no script; the glui view's pages run the server's own scripts and
styles, and what they ask for, its facts, bodies and files, allows nothing
(``view.py``). At most 8 requests run at once, each socket with a
5 s timeout, as auto's board has them (``pythia/interaction/_auto_board.py``),
and no request is logged.

Every plain page takes ``?style=NAME``, one of the styles that ``css/``
holds (``styles.py``); a name that isn't one is a bad request.

The node's wiki, as the CLI finds it (``$PYTHIA_WIKI``, else
``~/.pythia/interaction/wiki``; ``none`` turns it off), shows in the glui view's tabs, at
``/TOKEN/w/PATH``; its attachments are at ``/TOKEN/lem/wfile/PATH``, an image as
one, under a policy that runs nothing, and any other file as a download; and a
page's plain form is at ``/TOKEN/legacy/w/PATH`` (``wikiview.py``).

Behind ``/TOKEN/n/NAME/`` are the pages of remote node NAME (node.ini's
``[remote NAME]``, or ``--remote``; ``remote.py``), as it answers them, a site
within this server's, with its own store: GET, HEAD and its view's POSTs go to
it, which checks them as this server does. What it answers passes on only as
this server's own pages would: as HTML, plain text or JSON, with none of its
headers but Allow, with redirects within its own pages, and under the content
security policy that this server gives its own of that kind, whatever the
remote's says; but where a remote of an older version has its plain pages and a
newer one its view's, at ``/TOKEN/n/NAME/``, ``c/N`` and ``w/PATH``, a page is
its view's only if its own policy runs scripts. Its view's scripts, styles and
programs are this server's own, so that its pages run nothing that it sent.
"""

from __future__ import annotations

import gzip
import hmac
import json
import re
import secrets
import socket
import socketserver
import ssl
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union
from urllib.parse import parse_qsl, unquote_to_bytes, urlsplit

from .._cli_editor import safe_text
from ..display import _format_byte_count as byte_count
from .activity import GRAY, away, doing
from .contexts import Roots
from .http_client import (BASE_HEADER, FORWARDED_HOST_HEADER, FORWARDED_PROTO_HEADER,
                          PROTOCOL_NAME, validate_base)
from .pages import LEGACY, BadRequest, Pages, Response, cut, when
from .remote import HttpRemote, Remote, Way, listings, make_remote
from .store import FILES, MAX_BYTES, REPLACED, Store
from .styles import DEFAULT_STYLE, FIELD, NAME, Styles
from .view import (DATA_CSP, PAGE_CSP, TITLE_CHARS, WIKI_CSP, View, moved)
from .wikiview import FILE_CSP, SVG_CSP
from ..wiki import Wiki, wiki_path

ADDRESS = "127.0.0.1"
TOKEN_BYTES = 32
MAX_REQUESTS = 8
SOCKET_TIMEOUT = 5.0
# A body at least this long is compressed, when the browser takes gzip.
GZIP_BYTES = 64 * 1024
MAX_TARGET = 4096
MAX_FIELDS = 8
# A context's views, as query fields (pages.Pages.context); other pages take none.
CONTEXT_FIELDS = frozenset(("line", "lines", "turn", "page", "summary"))
# What a remote's answer passes on as: its types, and its headers.
REMOTE_TYPES = frozenset(("text/html", "text/plain", "application/json"))
REMOTE_HEADERS = frozenset(("Allow",))
REMOTE_ATTACHMENT_TYPES = frozenset((
    "image/png", "image/jpeg", "image/gif", "image/webp", "image/svg+xml",
    "application/octet-stream",
))
# The header that the glui view's scripts send with a write to its store, which a page
# elsewhere can't send to this server without its leave (a CORS preflight, which it never
# gives).
STORE_HEADER = "X-Pythia-View"
LOOPBACK_HOST = re.compile(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?\Z",
                           re.IGNORECASE)
_FORWARDED_HOST = re.compile(r"(?:\[[0-9A-Fa-f:]+\]|[A-Za-z0-9._-]+)(?::[0-9]{1,5})?\Z")
# The plain pages' CSP, and the server's own answers': no script. The glui
# view's responses each give theirs (view.py).
CSP = ("default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; "
       "form-action 'self'; frame-ancestors 'none'")
HEADERS: Tuple[Tuple[str, str], ...] = (
    ("Cache-Control", "no-store"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("X-Frame-Options", "DENY"),
)


class HttpRequest(NamedTuple):
    """Parsed HTTP/1.1 request passed from ``Handler`` to ``App`` or ``EdgeApp``."""

    method: str
    target: str
    hosts: Tuple[str, ...]
    headers: Tuple[Tuple[str, str], ...]
    origins: Tuple[str, ...]
    marked: bool
    content_type: Optional[str]
    body: Optional[bytes]
    peer: Optional[str] = None
    scheme: str = "http"

    def header_values(self, name: str) -> List[str]:
        low = name.lower()
        return [value for key, value in self.headers if key.lower() == low]


def bearer_token(authorization: Optional[str]) -> Optional[str]:
    """Extract the Bearer token from an Authorization header, or None."""
    if not authorization:
        return None
    parts = authorization.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1]


def valid_forwarded_host(value: Optional[str]) -> Optional[str]:
    """Validate a safe host[:port] value from X-Forwarded-Host, or None."""
    if not value:
        return None
    cleaned = value.strip()
    return cleaned if _FORWARDED_HOST.match(cleaned) else None


def new_token() -> str:
    return secrets.token_urlsafe(TOKEN_BYTES)


def plain(status: int, text: str, headers: Iterable[Tuple[str, str]] = ()) -> Response:
    return Response(status, text + "\n", content_type="text/plain", headers=tuple(headers))


def accepts_gzip(header: Optional[str]) -> bool:
    """Whether an Accept-Encoding header takes gzip, with a q above 0."""
    for coding in (header or "").split(","):
        name, _, parameters = coding.partition(";")
        if name.strip().lower() not in ("gzip", "x-gzip"):
            continue
        quality = 1.0
        for parameter in parameters.split(";"):
            key, _, value = parameter.partition("=")
            if key.strip().lower() == "q":
                try:
                    quality = float(value)
                except ValueError:
                    quality = 0.0
        return quality > 0
    return False


def _unquoted(text: str) -> str:
    """A path segment as a name: its bytes, percent-decoded, as os.listdir decodes names."""
    return unquote_to_bytes(text.encode("latin-1", "replace")).decode("utf-8", "surrogateescape")


def runs_scripts(csp: Optional[str]) -> bool:
    """Whether a content security policy runs scripts, as the glui view's pages' do
    (``view.PAGE_CSP``), and as no plain page's does: it names their source."""
    for directive in (csp or "").split(";"):
        name, _, sources = directive.strip().partition(" ")
        if name.lower() == "script-src" and sources.strip() not in ("", "'none'"):
            return True
    return False


# An App's wiki when none is given: as $PYTHIA_WIKI says, else ~/.pythia/interaction/wiki.
FROM_ENVIRONMENT = object()


class App:
    """What the node server answers: the routes behind the token, with no sockets involved.

    With ``base``, a path such as ``/TOKEN/n/NAME``, the routes are behind it instead,
    as a node on its standard streams has them, which another server reaches by ssh
    (``stdio.py``): every URL starts with it, so that its pages link back through that
    server. ``wiki`` is the node's wiki, or None for none; by default, as the CLI finds
    it (``wiki.wiki_path``).
    """

    def __init__(self, roots: Roots, token: Optional[str] = None, *,
                 style: str = DEFAULT_STYLE, styles: Optional[Styles] = None,
                 view: Optional[View] = None, store: Optional[Store] = None,
                 base: Optional[str] = None,
                 remotes: Sequence[Sequence] = (), wiki: object = FROM_ENVIRONMENT,
                 api_token: Optional[str] = None,
                 public_origins: Sequence[str] = (),
                 said: Optional[str] = None) -> None:
        self.token = token or new_token()
        self.base = f"/{self.token}" if base is None else base
        self._base = self.base.encode("latin-1", "replace")
        self._depth = self.base.count("/")  # the base's segments
        self._api_token = (api_token.encode("latin-1", "replace")
                           if api_token is not None else None)
        self.public_origins = tuple(o.strip().lower() for o in public_origins if o.strip())
        self.said = said
        self.pages = Pages(roots, self.token, style=style, styles=styles, base=self.base)
        if wiki is FROM_ENVIRONMENT:
            path = wiki_path()
            wiki = None if path is None else Wiki(path)
        if wiki is not None and not isinstance(wiki, Wiki):
            raise TypeError(f"wiki must be a Wiki or None, not {type(wiki).__name__}")
        self.view = View(store=store, wiki=wiki) if view is None else view
        self.store = store
        # The remote nodes, each by its name, as it's reached (a Way, or its fields), whose
        # roots the index shows after this node's.
        ways = [Way(*each) for each in remotes]
        self.remotes: Dict[str, Union[Remote, HttpRemote]] = {
            way.name: make_remote(way, f"{self.base}/n/{way.name}") for way in ways}
        if self.remotes:
            self.pages.listings = lambda: listings(list(self.remotes.values()))

    def close(self) -> None:
        """Ends the remotes' processes."""
        for remote in self.remotes.values():
            remote.close()

    @property
    def path(self) -> str:
        """The contexts page's path: the token, or the base, and a slash."""
        return f"{self.base}/"

    def _single_header(self, req: HttpRequest, name: str) -> Tuple[Optional[str], bool]:
        values = req.header_values(name)
        if not values:
            return None, True
        if len(values) > 1:
            return None, False
        return values[0], True

    def respond_http(self, req: HttpRequest) -> Response:
        """Handle a parsed HTTP/1.1 request from ``Handler``."""
        auth, ok_auth = self._single_header(req, "Authorization")
        base_hdr, ok_base = self._single_header(req, BASE_HEADER)
        fproto, ok_proto = self._single_header(req, FORWARDED_PROTO_HEADER)
        fhost, ok_host = self._single_header(req, FORWARDED_HOST_HEADER)
        if not (ok_auth and ok_base and ok_proto and ok_host):
            return plain(400, "Duplicate internal proxy header.")
        return self.respond(
            req.method, req.target, list(req.hosts), origins=req.origins, marked=req.marked,
            content_type=req.content_type, body=req.body, authorization=auth,
            base_header=base_hdr, forwarded_proto=fproto, forwarded_host=fhost,
        )

    def _is_api_authorized(self, authorization: Optional[str]) -> bool:
        if self._api_token is None:
            return False
        given = bearer_token(authorization)
        return given is not None and hmac.compare_digest(
            given.encode("latin-1", "replace"), self._api_token)

    def respond(self, method: str, target: str, hosts: List[str], *,
                origins: Sequence[str] = (), marked: bool = False,
                content_type: Optional[str] = None, body: Optional[bytes] = None,
                authorization: Optional[str] = None, base_header: Optional[str] = None,
                forwarded_proto: Optional[str] = None,
                forwarded_host: Optional[str] = None) -> Response:
        """The response to ``method`` on ``target``, the request line's path as
        http.server gives it (decoded as Latin-1), with ``hosts``, its Host headers; and,
        for a POST, ``origins``, its Origin headers, whether it has ``STORE_HEADER``, its
        content type, and its body, or None if it was too long to read."""
        if len(hosts) != 1 or not LOOPBACK_HOST.match(hosts[0].strip()):
            return plain(403, "The node server answers requests to 127.0.0.1, localhost or "
                         "[::1] only.")
        if len(target) > MAX_TARGET:
            return plain(414, "The URL is too long.")
        parts = urlsplit(target)
        api_auth = self._is_api_authorized(authorization)
        # Base-path-free /v1/ data API (authenticated via Authorization: Bearer).
        if (self._api_token is not None and not parts.scheme and not parts.netloc
                and (parts.path == "/v1" or parts.path.startswith("/v1/"))):
            if not api_auth:
                return Response(401, "Authentication required.\n", content_type="text/plain",
                                headers=(("WWW-Authenticate", "Bearer"),))
            return self._api_v1(method, parts, content_type, body)
        # Reverse-proxy / HTTP-remote mode via Authorization: Bearer + X-Pythia-Base.
        proxy_base: Optional[str] = None
        if api_auth and base_header is not None:
            proxy_base = validate_base(base_header)
            if proxy_base is None:
                return plain(400, f"Invalid {BASE_HEADER} header.")
            if parts.scheme or parts.netloc or not parts.path.startswith("/"):
                return plain(404, "Not found.")
            req_base = proxy_base
            req_path = f"{proxy_base}/"
            rest = parts.path[1:]
            needs_slash = False
            effective_target = proxy_base + target
            here_path = proxy_base + parts.path
        else:
            depth = self._depth
            segments = parts.path.split("/", depth + 1)
            given = ("/".join(segments[:depth + 1]) if len(segments) > depth and not segments[0]
                     and not parts.scheme and not parts.netloc else "")
            if not hmac.compare_digest(given.encode("latin-1", "replace"), self._base):
                return plain(404, "Not found.")
            req_base = self.base
            req_path = self.path
            rest = segments[depth + 1] if len(segments) > depth + 1 else ""
            needs_slash = len(segments) < depth + 2
            effective_target = target
            here_path = parts.path
        if rest.startswith("n/"):
            return self._remote(method, effective_target, rest[2:], hosts[0].strip(), origins,
                                marked, content_type, body, req_base=req_base,
                                forwarded_proto=forwarded_proto if proxy_base else None,
                                forwarded_host=forwarded_host if proxy_base else None)
        stored = rest[len("lem/store/"):] if rest.startswith("lem/store/") else None
        starred = rest[len("lem/stars/"):] if rest.startswith("lem/stars/") else None
        rooted = rest[len("lem/roots/"):] if rest.startswith("lem/roots/") else None
        refused_kw = {"api_auth": proxy_base is not None,
                      "forwarded_proto": forwarded_proto if proxy_base else None,
                      "forwarded_host": forwarded_host if proxy_base else None}
        own = (hosts[0].strip(), origins, marked, content_type, body)
        if method == "POST" and stored in REPLACED and not parts.query:
            return self._refused(*own, **refused_kw) or self._keep(stored, body or b"")
        if method == "POST" and starred and not parts.query:
            return self._refused(*own, **refused_kw) or self._star(_unquoted(starred), body or b"")
        if method == "POST" and rooted and not parts.query:
            return self._refused(*own, **refused_kw) or self._root(_unquoted(rooted), body or b"")
        if method not in ("GET", "HEAD"):
            return plain(405, "The node server reads, with GET and HEAD; it takes POST for its "
                         "view's store alone.", (("Allow", "GET, HEAD"),))
        if needs_slash:
            return Response(308, location=req_path)
        if stored is not None and not parts.query:
            if stored not in FILES:
                return plain(404, "The view's store has no such file.")
            kept = {} if self.store is None else self.store.read(stored)
            return Response(200, json.dumps(kept, sort_keys=True),
                            content_type="application/json", csp=DATA_CSP)
        route, slash, name = rest.partition("/")
        # The view's pages were under lem/ before they took the plain pages' place: an address
        # there leads to theirs now, with its query, and its mark (#L12), which a browser
        # keeps; what the pages ask for stays there.
        if route == "lem" and (not slash or moved(name)):
            return Response(308, location=req_path + name
                            + (f"?{parts.query}" if parts.query else ""))
        if route == LEGACY and not slash:
            return Response(308, location=f"{req_path}{LEGACY}/")
        pages = self.pages.view(here=(here_path, []), base=req_base)
        if self.remotes and proxy_base is not None:
            pages.listings = lambda: listings(
                list(self.remotes.values()), base_for=lambda r: f"{proxy_base}/n/{r.name}")
        try:
            pairs = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=MAX_FIELDS)
        except ValueError:
            return pages.bad_request("The URL has too many query fields.")
        fields = [(key, value) for key, value in pairs if key != FIELD]
        pages = pages.view(here=(here_path, fields))
        try:
            pages = pages.view(style=self._style([value for key, value in pairs
                                                  if key == FIELD]))
            params = self._params(fields, CONTEXT_FIELDS if route == LEGACY
                                  and name.partition("/")[0] == "c" else ())
        except BadRequest as exc:
            return pages.bad_request(str(exc))
        if route == LEGACY:
            return self._plain(pages, name, params)
        name = _unquoted(name)
        if route == "lem":
            return self.view.respond(pages, name)
        return (self.view.page(pages, route + slash + name)
                or pages.not_found("The node server has no such page."))

    def _api_json(self, value: object, status: int = 200) -> Response:
        return Response(status, json.dumps(value, ensure_ascii=False, separators=(",", ":")),
                        content_type="application/json", csp=DATA_CSP)

    def _api_write_refused(self, content_type: Optional[str],
                           body: Optional[bytes]) -> Optional[Response]:
        if (content_type or "").split(";")[0].strip().lower() != "application/json":
            return plain(415, "The view's store takes JSON.")
        if body is None or len(body) > MAX_BYTES:
            return plain(413, f"The view's store takes {MAX_BYTES:,} bytes at most.")
        if self.store is None:
            return plain(404, "This node server keeps no store.")
        return None

    def _api_contexts_payload(self) -> dict:
        roots = self.pages.roots
        found = roots.contexts()
        problems: Dict[str, str] = {}
        for context in found:
            try:
                context.refresh()
            except OSError as exc:
                problems[context.id] = str(exc)
        ordered = sorted(found, key=lambda each: (-each.index.changed, each.number))
        said = self.store.read("roots") if self.store is not None else {}
        items = []
        for rank, context in enumerate(ordered):
            problem = problems.get(context.id)
            given = said.get(context.key, {"label": "", "tags": []})
            hue, why, owner = (GRAY, f"Unknown: it can't be read: {problem}", None) \
                if problem else doing(context)
            entry: Dict[str, object] = {
                "id": context.id,
                "key": context.key,
                "label": safe_text(given.get("label", "")),
                "tags": list(given.get("tags", [])),
                "title": safe_text(f"can't read it: {problem}" if problem
                                   else cut(context.title(), TITLE_CHARS)),
                "model": safe_text(context.model or ""),
                "turns": 0 if problem else len(context.turns()),
                "lines": 0 if problem else len(context),
                "size": "?" if problem else byte_count(context.index.size),
                "changed": "?" if problem else when(context.index.changed),
                "rank": rank,
                "activity": {"hue": hue, "why": safe_text(why)},
                "away": away(owner),
            }
            if problem is not None:
                entry["problem"] = safe_text(problem)
            items.append(entry)
        return {
            "protocol": PROTOCOL_NAME,
            "host": socket.gethostname(),
            "wiki": self.view.wiki is not None,
            "problem": roots.problem(),
            "roots": items,
        }

    def _api_v1(self, method: str, parts, content_type: Optional[str],
                body: Optional[bytes]) -> Response:
        """Base-path-free HTTP/1.1 data API under ``/v1/`` (Bearer-authenticated)."""
        rest = parts.path[len("/v1/"):] if parts.path.startswith("/v1/") else ""
        api_pages = self.pages.view(base="/v1", here=(parts.path, []))
        if rest == "health" and not parts.query:
            if method not in ("GET", "HEAD"):
                return plain(405, "Method not allowed.", (("Allow", "GET, HEAD"),))
            return self._api_json({
                "protocol": PROTOCOL_NAME,
                "role": "node",
                "host": socket.gethostname(),
                "roots": len(self.pages.roots.entries()),
                "wiki": self.view.wiki is not None,
                "said": self.said or "",
            })
        if rest == "contexts" and not parts.query:
            if method not in ("GET", "HEAD"):
                return plain(405, "Method not allowed.", (("Allow", "GET, HEAD"),))
            return self._api_json(self._api_contexts_payload())
        if rest.startswith("contexts/"):
            sub = rest[len("contexts/"):]
            raw_cid, _, tail = sub.partition("/")
            cid = _unquoted(raw_cid)
            if not cid or not tail or parts.query:
                return plain(404, "No such /v1 endpoint.")
            action, _, arg = tail.partition("/")
            if action == "stars" and not arg:
                if method == "POST":
                    return self._api_write_refused(content_type, body) or self._star(cid, body or b"")
                if method in ("GET", "HEAD"):
                    context = self.pages.roots.get(cid)
                    if context is None:
                        return plain(404, "There's no such root context here.")
                    stars = ([] if self.store is None
                             else self.store.read("stars").get(context.key, []))
                    return self._api_json({"id": context.id, "key": context.key, "stars": stars})
                return plain(405, "Method not allowed.", (("Allow", "GET, HEAD, POST"),))
            if action == "meta" and not arg:
                if method == "POST":
                    return self._api_write_refused(content_type, body) or self._root(cid, body or b"")
                return plain(405, "Method not allowed.", (("Allow", "POST"),))
            if method not in ("GET", "HEAD"):
                return plain(405, "Method not allowed.", (("Allow", "GET, HEAD"),))
            if action == "facts" and not arg:
                facts = self.view.log_facts(api_pages, cid)
                return plain(404, "There's no such root context here.") if facts is None \
                    else self._api_json(facts)
            if action == "rows":
                way, _, line = _unquoted(arg).partition("/")
                return self.view.rows(api_pages, cid, way, line)
            if action == "run":
                return self.view.run(api_pages, cid, _unquoted(arg))
            if action == "pins" and not arg:
                return self.view.pins(api_pages, cid)
            if action == "tab" and not arg:
                return self.view.tab(api_pages, cid)
            if action == "grow":
                generation, _, lines = _unquoted(arg).partition("/")
                return self.view.grow(api_pages, cid, generation, lines)
            if action == "body":
                return self.view.body(api_pages, cid, _unquoted(arg))
            return plain(404, "No such /v1 endpoint.")
        if rest.startswith("wiki/"):
            if method not in ("GET", "HEAD"):
                return plain(405, "Method not allowed.", (("Allow", "GET, HEAD"),))
            wrest = rest[len("wiki/"):]
            wkind, _, warg = wrest.partition("/")
            warg = _unquoted(warg)
            if wkind == "pages" and not parts.query:
                return self.view._wiki(api_pages, "facts", f"w/{warg}" if warg else "w/")
            if wkind == "search":
                query = warg
                if not query and parts.query:
                    pairs = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=4)
                    query = next((v for k, v in pairs if k == "q"), "")
                return self.view._wiki(api_pages, "wfound", f"={query}")
            if wkind == "diff" and warg and not parts.query:
                return self.view._wiki(api_pages, "wdiff", warg)
            if wkind == "files" and warg and not parts.query:
                return self.view._wiki(api_pages, "wfile", warg)
            return plain(404, "No such /v1 endpoint.")
        return plain(404, "No such /v1 endpoint.")

    def _plain(self, pages: Pages, rest: str, params: Dict[str, str]) -> Response:
        """A plain page, ``rest`` being its path past ``/TOKEN/legacy/``: the roots', for
        ""; context ``c/N``, as ``params`` say, its query's fields; the root whose key
        starts so, ``k/KEY``; and a page of the wiki's, an attachment, or the wiki's list,
        ``w/PATH``."""
        route, _, name = rest.partition("/")
        name = _unquoted(name)
        if not rest:
            return pages.contexts()
        if route == "c" and name:
            return pages.context(name, params)
        if route == "k" and name:
            return pages.key(name)
        if route == "w":
            return self.view.wiki_plain(pages, name)
        return pages.not_found("The node server has no such page.")

    def _remote(self, method: str, target: str, rest: str, host: str,
                origins: Sequence[str], marked: bool, content_type: Optional[str],
                body: Optional[bytes], *, req_base: Optional[str] = None,
                forwarded_proto: Optional[str] = None,
                forwarded_host: Optional[str] = None) -> Response:
        """The answer of remote node NAME, ``rest`` being ``NAME/...``; the view's files,
        this server's own."""
        name, _, path = rest.partition("/")
        remote = self.remotes.get(name)
        if remote is None:
            return plain(404, "There's no such remote node here.")
        if path.startswith("lem/files/") and method in ("GET", "HEAD"):
            return self.view.respond(self.pages, _unquoted(path[len("lem/"):]))
        expected_base = (f"{req_base}/n/{name}"
                         if req_base is not None and isinstance(remote, HttpRemote)
                         else remote.base)
        if isinstance(remote, HttpRemote):
            answer = remote.request(method, target, host, origins=origins, marked=marked,
                                    content_type=content_type, body=body, base=expected_base,
                                    forwarded_proto=forwarded_proto,
                                    forwarded_host=forwarded_host)
        else:
            answer = remote.request(method, target, host, origins=origins, marked=marked,
                                    content_type=content_type, body=body)
        within = answer.location is None or (answer.location + "?").startswith(
            (f"{expected_base}/", f"{expected_base}?"))
        if path.startswith("lem/wfile/") and within and answer.raw is not None:
            if answer.content_type not in REMOTE_ATTACHMENT_TYPES:
                return plain(502, f"The remote node {name} answered with what this server "
                             "doesn't pass on.")
            kept = [header for header in answer.headers
                    if header[0].lower() in ("allow", "content-disposition")]
            csp = SVG_CSP if answer.content_type == "image/svg+xml" else FILE_CSP
            return Response(answer.status, content_type=answer.content_type,
                            location=answer.location, headers=kept, csp=csp, raw=answer.raw)
        if answer.content_type not in REMOTE_TYPES or not within:
            return plain(502, f"The remote node {name} answered with what this server "
                         "doesn't pass on.")
        # Its policy is the one that this server gives an answer of its own of that kind,
        # whatever the remote's says, so that the pages of a remote of another version, whose
        # policy differs, show as this server's do: a page of the view runs this server's
        # scripts; the view's other answers run nothing; and the rest, as its plain pages.
        # A page of the view is one under lem/, where a remote from before the view took the
        # plain pages' place has them; or one at a place of theirs since, where such a remote
        # has its plain pages instead, if its own policy runs scripts, as only the view's do.
        if answer.content_type == "text/html":
            viewed = path.startswith("lem/") or (moved(path) and runs_scripts(answer.csp))
            has_wiki_img = (isinstance(remote, HttpRemote)
                            and bool(answer.csp and "img-src 'self'" in answer.csp))
            csp = (WIKI_CSP if has_wiki_img else PAGE_CSP) if answer.status == 200 and viewed else None
        elif path.startswith("lem/"):
            csp = DATA_CSP
        else:
            csp = None
        return Response(answer.status, answer.body, content_type=answer.content_type,
                        location=answer.location,
                        headers=[header for header in answer.headers
                                 if header[0].lower() == "allow"],
                        csp=csp)

    def _refused(self, host: str, origins: Sequence[str], marked: bool,
                 content_type: Optional[str], body: Optional[bytes], *,
                 api_auth: bool = False, forwarded_proto: Optional[str] = None,
                 forwarded_host: Optional[str] = None) -> Optional[Response]:
        """Why a POST to the view's store is refused, or None: it must come from a page of
        the server's own origin, the one that ``host``, the Host header, names, with
        ``STORE_HEADER``, as JSON of ``MAX_BYTES`` at most; and the server must keep a
        store."""
        origin_ok = False
        if len(origins) == 1:
            given_origin = origins[0].strip().lower()
            if api_auth and self.public_origins:
                origin_ok = given_origin in self.public_origins
            elif (api_auth and forwarded_proto in ("http", "https")
                  and valid_forwarded_host(forwarded_host)):
                origin_ok = given_origin == f"{forwarded_proto}://{forwarded_host.strip()}".lower()
            else:
                origin_ok = given_origin == f"http://{host}".lower()
        if not origin_ok:
            return plain(403, "The view's store takes POST from the node server's own pages "
                         "only.")
        if not marked:
            return plain(403, "The view's store takes POST from the view's own scripts only.")
        if (content_type or "").split(";")[0].strip().lower() != "application/json":
            return plain(415, "The view's store takes JSON.")
        if body is None or len(body) > MAX_BYTES:
            return plain(413, f"The view's store takes {MAX_BYTES:,} bytes at most.")
        if self.store is None:
            return plain(404, "This node server keeps no store.")
        return None

    def _keep(self, name: str, body: bytes) -> Response:
        """A POST that replaces file ``name`` of the view's store with its JSON, which the
        store checks."""
        return self._stored(lambda store: store.write(name, json.loads(body.decode("utf-8"))))

    def _star(self, number: str, body: bytes) -> Response:
        """A POST that sets or clears a star in root ``number``'s log: ``{"line": LINE,
        "on": BOOL}``, kept by the root's key."""
        context = self.pages.roots.get(number)
        if context is None:
            return plain(404, "There's no such root context here.")

        def star(store: Store) -> None:
            value = json.loads(body.decode("utf-8"))
            line = value.get("line") if isinstance(value, dict) else None
            on = value.get("on") if isinstance(value, dict) else None
            if type(line) is not int or line < 1 or not isinstance(on, bool):
                raise ValueError('a star is {"line": LINE, "on": BOOL}')
            store.star(context.key, line, on)

        return self._stored(star)

    def _root(self, number: str, body: bytes) -> Response:
        """A POST that sets root ``number``'s label and tags: ``{"label": TEXT, "tags":
        [TAG, ...]}``, kept by the root's key."""
        context = self.pages.roots.get(number)
        if context is None:
            return plain(404, "There's no such root context here.")
        return self._stored(lambda store: store.root(context.key,
                                                     json.loads(body.decode("utf-8"))))

    def _stored(self, change) -> Response:
        """The response to a change of the view's store: 204 once it's made."""
        try:
            change(self.store)
        except ValueError as exc:  # not JSON, not UTF-8, or not what the store keeps
            return plain(400, f"The view's store doesn't keep that: {exc}")
        except OSError as exc:
            print(f"node: the view's store couldn't be written: {exc}", file=sys.stderr)
            return plain(500, "The view's store couldn't be written.")
        return Response(204, content_type="text/plain", csp=DATA_CSP)

    def _style(self, given: List[str]) -> str:
        """The style that a query's style fields name, else the server's."""
        if not given:
            return self.pages.default
        if len(given) > 1:
            raise BadRequest(f"The query field {FIELD!r} is given twice.")
        if NAME.match(given[0]) is None or self.pages.styles.get(given[0]) is None:
            names = ", ".join(style.name for style in self.pages.styles.all())
            raise BadRequest(f"There's no style {given[0]!r}: give one of {names}, or pick "
                             "one from the menu at the top right.")
        return given[0]

    def _params(self, pairs: List[Tuple[str, str]], allowed: Iterable[str]) -> Dict[str, str]:
        params: Dict[str, str] = {}
        for name, value in pairs:
            if name not in allowed:
                raise BadRequest(f"This page takes no query field {name!r}.")
            if name in params:
                raise BadRequest(f"The query field {name!r} is given twice.")
            params[name] = value
        return params


class Handler(BaseHTTPRequestHandler):
    """Strict HTTP/1.1 keep-alive handler shared by node and edge servers."""

    protocol_version = "HTTP/1.1"
    server_version = "node"
    sys_version = ""

    def version_string(self) -> str:
        return self.server_version

    def log_message(self, format, *args) -> None:
        pass  # every path holds the token, so no request is logged

    def _answer(self) -> None:
        framing_error, body = self._read_body()
        if framing_error is not None:
            self.close_connection = True
            self._send(framing_error)
            return
        try:
            req = HttpRequest(
                method=self.command,
                target=self.path,
                hosts=tuple(self.headers.get_all("Host") or ()),
                headers=tuple(self.headers.items()),
                origins=tuple(self.headers.get_all("Origin") or ()),
                marked=self.headers.get(STORE_HEADER) is not None,
                content_type=self.headers.get("Content-Type"),
                body=body,
                peer=self.client_address[0] if self.client_address else None,
                scheme="https" if getattr(self.server, "ssl_context", None) is not None else "http",
            )
            if hasattr(self.server.app, "respond_http"):
                response = self.server.app.respond_http(req)
            else:
                post = ({"origins": req.origins, "marked": req.marked,
                         "content_type": req.content_type, "body": req.body}
                        if self.command == "POST" else {})
                response = self.server.app.respond(self.command, self.path, list(req.hosts), **post)
        except Exception as exc:
            print("node: a page failed:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            response = plain(500, "The node server failed on this page: "
                             f"{type(exc).__name__}: {exc}")
        self._send(response)

    do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _answer

    def _read_body(self) -> Tuple[Optional[Response], Optional[bytes]]:
        """Validate request framing strictly and read bounded POST bodies."""
        if self.headers.get_all("Transfer-Encoding"):
            return plain(400, "Transfer-Encoding is not supported."), None
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) > 1:
            return plain(400, "Duplicate Content-Length header."), None
        raw_len = lengths[0].strip() if lengths else ""
        if self.command in ("GET", "HEAD"):
            if raw_len and raw_len != "0":
                return plain(400, "GET and HEAD requests do not accept a body."), None
            return None, None
        if self.command == "POST":
            max_body = getattr(self.server, "max_body_bytes", MAX_BYTES)
            if raw_len.isascii() and raw_len.isdigit() and int(raw_len) <= max_body:
                size = int(raw_len)
                data = self.rfile.read(size) if size else b""
                if len(data) == size:
                    return None, data
            # Unread or truncated body: close socket after answering so keep-alive stays clean.
            self.close_connection = True
            return None, None
        if raw_len and raw_len != "0":
            self.close_connection = True
        return None, None

    def _send(self, response: Response) -> None:
        # Pages escape every lone surrogate (pages.h); the rest, such as an
        # error's text, shows one as an escape. A body of bytes goes as it is.
        raw = response.raw is not None
        body = response.raw if raw else response.body.encode("utf-8", "backslashreplace")
        extra_names = {name.lower() for name, _ in response.headers}
        has_encoding = "content-encoding" in extra_names
        headers: List[Tuple[str, str]] = [
            ("Content-Type", response.content_type if raw
             else f"{response.content_type}; charset=utf-8")]
        for name, value in HEADERS:
            if name.lower() not in extra_names:
                headers.append((name, value))
        if "content-security-policy" not in extra_names:
            headers.append(("Content-Security-Policy", response.csp or CSP))
        if response.location is not None:
            headers.append(("Location", response.location))
        headers.extend(response.headers)
        if not raw and not has_encoding and len(body) >= GZIP_BYTES:
            if "vary" not in extra_names:
                headers.append(("Vary", "Accept-Encoding"))
            if accepts_gzip(self.headers.get("Accept-Encoding")):
                body = gzip.compress(body, compresslevel=6)
                headers.append(("Content-Encoding", "gzip"))
        headers.append(("Content-Length", str(len(body))))
        if self.close_connection:
            headers.append(("Connection", "close"))
        self.send_response(response.status)
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)


class Server(ThreadingHTTPServer):
    """Shared HTTP/1.1 TCP server for node and edge apps: bounded concurrency, timeouts,
    optional TLS 1.3 wrapping, and optional peer-IP allowlisting.

    Raises OSError when the port can't be had.
    """

    daemon_threads = True  # Ctrl-C doesn't wait for a slow client

    def __init__(self, app, port: int, *, host: str = ADDRESS,
                 max_requests: int = MAX_REQUESTS,
                 ssl_context: Optional[ssl.SSLContext] = None,
                 peer_allowed: Optional[Callable[[str], bool]] = None,
                 request_timeout: Optional[float] = None,
                 max_body_bytes: int = MAX_BYTES) -> None:
        self.app = app
        self.bind_host = host
        self.ssl_context = ssl_context
        self.peer_allowed = peer_allowed
        self.request_timeout = request_timeout
        self.max_body_bytes = max_body_bytes
        self.slots = threading.BoundedSemaphore(max_requests)
        super().__init__((host, port), Handler)

    def server_bind(self) -> None:
        # HTTPServer's would look the address up in DNS, for a name it never uses.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.bind_host, self.server_address[1]

    @property
    def url(self) -> str:
        scheme = "https" if self.ssl_context is not None else "http"
        host_fmt = f"[{self.server_name}]" if ":" in self.server_name else self.server_name
        return f"{scheme}://{host_fmt}:{self.server_port}{self.app.path}"

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(SOCKET_TIMEOUT if self.request_timeout is None
                              else self.request_timeout)
        return connection, address

    def process_request(self, request, address) -> None:
        if self.peer_allowed is not None and not self.peer_allowed(address[0]):
            self.shutdown_request(request)
            return
        if not self.slots.acquire(blocking=False):
            if self.ssl_context is None:
                try:
                    request.settimeout(0.1)
                    try:
                        request.recv(MAX_TARGET + 4096)  # its request, so closing sends no reset
                    except OSError:
                        pass
                    request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n"
                                    b"Retry-After: 1\r\nConnection: close\r\n\r\n")
                except OSError:
                    pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address) -> None:
        try:
            if self.ssl_context is not None:
                try:
                    request = self.ssl_context.wrap_socket(request, server_side=True)
                except (ssl.SSLError, OSError):
                    self.shutdown_request(request)
                    return
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def handle_error(self, request, address) -> None:
        pass  # a client that went away: no traceback on the terminal
