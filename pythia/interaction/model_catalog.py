"""Static, profile-scoped model facts and Pythia request presets.

This module has no adapter, credential, environment, or network dependencies.
Maximum/output limits are metadata rather than request budgets;
``auto_compaction_context_tokens`` is caller policy consumed by interaction
frontends and server-compaction configuration. Endpoints contain non-secret
delivery policy, not resolved credential values or permission to use account
services. Timeouts are per-model wait budgets that launch options and per-call
params override. Sample params (``SampleParamDefaults``) are a model's
temperature and top_p, which per-call params override. Compaction settings
(``CompactionDefaults``) are defaults that launch options and ``/config``
override. Unknown names remain valid pass-through candidates for the owning
adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from datetime import datetime
import json
import math
import os
import re
from types import MappingProxyType
from collections.abc import Mapping as MappingABC
from typing import Iterable
from typing import Mapping
from typing import Optional
from typing import Tuple
from typing import Union
from urllib.parse import urlsplit
import warnings


OPENAI_RESPONSES_API_URL = "https://api.openai.com/v1"
CODEX_RESPONSES_API_URL = "https://chatgpt.com/backend-api/codex"
META_RESPONSES_API_URL = "https://api.meta.ai/v1"
ANTHROPIC_MESSAGES_API_URL = "https://api.anthropic.com"
TINKER_CHAT_COMPLETIONS_API_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
# The Gemini API's base, version included, for its legacy generateContent
# method. A gemini-legacy endpoint's URL is such a base, the one exception to
# the complete POST URL: the model and the method are in the path, which the
# adapter appends (/models/<model>:generateContent).
GEMINI_LEGACY_API_URL = "https://generativelanguage.googleapis.com/v1beta"
# The Gemini Interactions API's POST URL, on its stable version; the model
# goes in the body.
GEMINI_INTERACTIONS_API_URL = "https://generativelanguage.googleapis.com/v1/interactions"
# Shared protocol constraint for catalog validation and Messages request policy.
MESSAGES_MIN_COMPACTION_TRIGGER_TOKENS = 50_000

_PROFILES = frozenset(("codex", "responses", "messages", "chat-completions", "claude-relay",
                       "gemini-legacy", "gemini-interactions"))
# Other names for a profile: each is read as the profile it names, which is
# the one that bindings, catalogs, and saves record.
_PROFILE_ALIASES = MappingProxyType({"gemini": "gemini-interactions"})

# Extensions are not a second path for typed policy or adapter-owned structure.
_RESERVED_EXTRA_SAMPLE_PARAMS = frozenset((
    "model", "messages", "input", "instructions", "stream", "stream_options",
    "tools", "parallel_tool_calls", "max_tokens", "max_output_tokens",
    "max_completion_tokens", "max_new_tokens", "temperature", "top_p", "stop",
    "stop_sequences", "seed", "enable_auto_compaction", "auto_compaction_context_tokens",
    "max_context_tokens", "context_management", "api", "model_api", "api_model",
    "api_url", "api_key", "api_key_env", "headers", "authorization",
    "bearer_token", "access_token", "account_id", "request_timeout_seconds",
    "timeouts_request_seconds",
))
# Each API's adapter also owns these top-level fields.
# They are protected even when a particular request omits them.
_RESPONSES_RESERVED_EXTRA_SAMPLE_PARAMS = frozenset((
    "tool_choice", "store", "include", "prompt_cache_key",
    # Stateless requests carry the complete context; no server-side history.
    "previous_response_id", "conversation",
))
# The Responses fields that the adapter fills from an entry's typed
# responses.* defaults: reasoning (effort and summary) and text (verbosity). An
# extra sample param of the same name replaces the field whole, and must be an
# object, as the API takes it.
RESPONSES_DEFAULT_FIELDS = ("reasoning", "text")
# Chat Completions reads one choice (n) and owns the tools, which the legacy
# functions and function_call would compete with. It sends no tool_choice: with
# tools, servers default to "auto", and pi's summary requests carry no tools,
# without which servers refuse a tool_choice other than "none".
_CHAT_COMPLETIONS_RESERVED_EXTRA_SAMPLE_PARAMS = frozenset((
    "n", "tool_choice", "functions", "function_call", "prompt_cache_key",
))
# endpoint.token_trace, Chat Completions only: how much of each sample's
# tokens a vLLM server returns, and the save keeps (pythia.interaction.tokens).
# Each level adds to the one before: token_ids, the prompt's and the sample's
# token IDs, and sends the previous ones back while they chain;
# sample_log_probs, the sampled tokens' log probs; prefix_log_probs, the
# prompt's. Unset, it is none.
TOKEN_TRACE_LEVELS = ("none", "token_ids", "sample_log_probs", "prefix_log_probs")
# The request fields that the levels own, vLLM's, which an extension can't set.
TOKEN_TRACE_FIELDS = frozenset((
    "return_token_ids", "logprobs", "top_logprobs", "return_tokens_as_token_ids",
    "prompt_logprobs", "skip_reading_prefix_cache", "prompt_token_ids", "token_ids",
))
# Gemini legacy owns the request's contents, system instruction, tool config,
# cached content and storage, in both of the JSON spellings that Google
# accepts (names compare lowercased). An extension may add to
# generationConfig, which the adapter merges, but only in that spelling.
_GEMINI_LEGACY_RESERVED_EXTRA_SAMPLE_PARAMS = frozenset((
    "contents", "systeminstruction", "system_instruction", "toolconfig", "tool_config",
    "cachedcontent", "cached_content", "generation_config", "store",
))
# Gemini Interactions owns the request's system instruction and storage, and
# makes stateless, foreground requests: no server-side history, background
# runs, long-decode continuations, agents, or response formats. An extension
# may add to generation_config, which the adapter merges; safety_settings
# replaces the adapter's.
_GEMINI_INTERACTIONS_RESERVED_EXTRA_SAMPLE_PARAMS = frozenset((
    "system_instruction", "store", "background", "previous_interaction_id",
    "continuation_token", "agent", "agent_config", "environment", "response_format",
    "response_modalities", "webhook_config",
))
_PROFILE_RESERVED_EXTRA_SAMPLE_PARAMS = MappingProxyType({
    "chat-completions": (_RESERVED_EXTRA_SAMPLE_PARAMS | _CHAT_COMPLETIONS_RESERVED_EXTRA_SAMPLE_PARAMS
                         | TOKEN_TRACE_FIELDS),
    "messages": _RESERVED_EXTRA_SAMPLE_PARAMS | {"system", "cache_control"},
    "responses": _RESERVED_EXTRA_SAMPLE_PARAMS | _RESPONSES_RESERVED_EXTRA_SAMPLE_PARAMS,
    "codex": _RESERVED_EXTRA_SAMPLE_PARAMS | _RESPONSES_RESERVED_EXTRA_SAMPLE_PARAMS,
    "claude-relay": _RESERVED_EXTRA_SAMPLE_PARAMS,
    "gemini-legacy": _RESERVED_EXTRA_SAMPLE_PARAMS | _GEMINI_LEGACY_RESERVED_EXTRA_SAMPLE_PARAMS,
    "gemini-interactions": (_RESERVED_EXTRA_SAMPLE_PARAMS
                            | _GEMINI_INTERACTIONS_RESERVED_EXTRA_SAMPLE_PARAMS),
})
MAX_EXTRA_SAMPLE_PARAMS_BYTES = 65_536
# Every configurable timeout is at most this long, so an accepted value is
# always a valid socket, queue, and event-loop timeout. Defined here so this
# module stays dependency-free; ``timeouts`` re-exports it with the defaults.
MAX_TIMEOUT_SECONDS = 86_400.0
# ModelTimeouts fields; all but request_seconds are Claude Relay deadlines.
# idle_seconds alone may be 0 (validate_idle_seconds).
_RELAY_TIMEOUT_FIELDS = ("generation_seconds", "parked_seconds", "startup_seconds", "stop_seconds",
                         "idle_seconds")
MODEL_TIMEOUT_FIELDS = ("request_seconds", *_RELAY_TIMEOUT_FIELDS)
# endpoint.prefix_caching (deprecated alias: endpoint.prompt_caching):
# - Messages: 5m (default), 1h, or none (omits cache_control).
# - Responses / Codex: auto (default; sends Init.prefix_id as prompt_cache_key)
#   or none (omits prompt_cache_key).
# - Chat Completions: none (default; safe for local OpenAI-compatible servers)
#   or auto (sends Init.prefix_id as prompt_cache_key).
MESSAGES_PREFIX_CACHING_VALUES = ("5m", "1h", "none")
OPENAI_PREFIX_CACHING_VALUES = ("auto", "none")
PREFIX_CACHING_VALUES = ("auto", "5m", "1h", "none")
PREFIX_CACHING_APIS = ("messages", "responses", "codex", "chat-completions")
PROMPT_CACHING_VALUES = MESSAGES_PREFIX_CACHING_VALUES
LEGACY_PROMPT_CACHING = "prompt_caching"
_UNSET = object()


def prefix_caching_values_for_api(api: str) -> Tuple[str, ...]:
    """Valid ``endpoint.prefix_caching`` values for normalized ``api``."""
    if api == "messages":
        return MESSAGES_PREFIX_CACHING_VALUES
    if api in {"responses", "codex", "chat-completions"}:
        return OPENAI_PREFIX_CACHING_VALUES
    return ()


def default_prefix_caching_for_api(api: str) -> Optional[str]:
    """Default ``endpoint.prefix_caching`` for normalized ``api``, or None."""
    if api == "messages":
        return "5m"
    if api in {"responses", "codex"}:
        return "auto"
    if api == "chat-completions":
        return "none"
    return None


def _format_choices(values: Tuple[str, ...]) -> str:
    if len(values) <= 2:
        return " or ".join(values)
    return f"{', '.join(values[:-1])}, or {values[-1]}"


def validate_prefix_caching(
    value: object, *, api: Optional[str] = None, name: str = "endpoint.prefix_caching",
) -> str:
    allowed = PREFIX_CACHING_VALUES if api is None else prefix_caching_values_for_api(api)
    if api is not None and not allowed:
        raise ValueError(f"{name} does not apply to the {api} API")
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be {_format_choices(allowed)}")
    return value
# The turn loop's automatic retries (loop.kernel), by the class of the failed
# sample's error (ModelError.retry_class): how many times in all the loop
# samples again after an error of the class, each after a fixed wait, with no
# retries of the adapter's own; "unbounded" retries until a sample succeeds or
# the user cancels or stops. endpoint.error_retries sets every class, and
# endpoint.<class>_error_retries sets one of ERROR_RETRY_KEY_CLASSES, before
# it. Unset, each class retries DEFAULT_ERROR_RETRIES times. Claude Relay
# takes all but the rate limit's: its native CLI retries its own rate limits.
ERROR_RETRY_CLASSES = ("rate_limit", "transient", "timeout", "response", "empty_response",
                       "refusal", "auth", "error")
# The classes with a key of their own; the others follow endpoint.error_retries.
ERROR_RETRY_KEY_CLASSES = ("rate_limit", "timeout", "refusal", "auth")
ERROR_RETRIES_UNBOUNDED = "unbounded"
DEFAULT_ERROR_RETRIES = 7
# EndpointSpec's fields for them: the catalog's endpoint.<field> keys.
ERROR_RETRY_FIELDS = ("error_retries",
                      *(f"{name}_error_retries" for name in ERROR_RETRY_KEY_CLASSES))
# The deprecated name of endpoint.rate_limit_error_retries.
LEGACY_RATE_LIMIT_RETRIES = "rate_limit_retries"


def validate_error_retries(value, name="endpoint.error_retries"):
    """A retry count: a nonnegative integer, or ``"unbounded"``."""
    if value == ERROR_RETRIES_UNBOUNDED:
        return value
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer or {ERROR_RETRIES_UNBOUNDED}")
    return value


def error_retries_field(retry_class):
    """The EndpointSpec field of a class's own count (its endpoint.* key), or
    None for a class that follows ``error_retries``."""
    return f"{retry_class}_error_retries" if retry_class in ERROR_RETRY_KEY_CLASSES else None


def validate_token_trace(value, name="endpoint.token_trace"):
    """A token-trace level: one of ``TOKEN_TRACE_LEVELS``."""
    if not isinstance(value, str) or value not in TOKEN_TRACE_LEVELS:
        raise ValueError(f"{name} must be {', '.join(TOKEN_TRACE_LEVELS[:-1])}, "
                         f"or {TOKEN_TRACE_LEVELS[-1]}")
    return value


# endpoint.user_agent's longest value; servers allow far longer headers.
MAX_USER_AGENT_CHARS = 256
USER_AGENT_EXPECTED = (f"printable ASCII text, up to {MAX_USER_AGENT_CHARS} characters, "
                       "without leading or trailing spaces")


def validate_user_agent(value, name="endpoint.user_agent"):
    """A User-Agent header's whole value: printable ASCII, with spaces only
    inside, so that no line break or other control reaches a request's headers."""
    if (not isinstance(value, str) or not value or len(value) > MAX_USER_AGENT_CHARS
            or value != value.strip() or any(not " " <= char <= "~" for char in value)):
        raise ValueError(f"{name} must be {USER_AGENT_EXPECTED}")
    return value


def parse_json_value(text: str):
    """Strict JSON, also used for structured INI values; never evaluate Python."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def constant(_value):
        raise ValueError("non-finite JSON number")

    def floating(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("non-finite JSON number")
        return result

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant, parse_float=floating)
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON value.") from None


def _freeze_json(value, depth=0):
    if depth > 32:
        raise ValueError("Extra sample params exceed maximum nesting depth.")
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, MappingABC):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Extra sample param object keys must be strings.")
        return MappingProxyType({key: _freeze_json(item, depth + 1) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, depth + 1) for item in value)
    raise ValueError("Extra sample params must contain only finite JSON values.")


def validate_timeout_seconds(value, name):
    """Return ``value`` as float seconds, or raise ``ValueError`` naming ``name``.

    The one validator for every configurable timeout: a number (not a bool)
    greater than 0 and at most ``MAX_TIMEOUT_SECONDS``; NaN and infinities fail
    the range check. The message never echoes the value.
    """
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not 0 < value <= MAX_TIMEOUT_SECONDS):
        raise ValueError(
            f"{name} must be positive and finite, at most "
            f"{MAX_TIMEOUT_SECONDS:g} seconds"
        )
    return float(value)


def validate_idle_seconds(value, name):
    """Return ``value`` as float seconds, or raise ``ValueError`` naming ``name``.

    For a wait that may be skipped: 0, or what ``validate_timeout_seconds``
    accepts. The message never echoes the value.
    """
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not 0 <= value <= MAX_TIMEOUT_SECONDS):
        raise ValueError(
            f"{name} must be 0 or positive and finite, at most "
            f"{MAX_TIMEOUT_SECONDS:g} seconds"
        )
    return float(value)


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric or None")
    try:
        parsed = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def validate_temperature(value):
    """Return ``value`` as a float temperature: finite and at least 0.

    ``SampleParams`` and the catalog's ``sample_params.temperature`` share it.
    A ``TypeError`` names a value that is not a number (bools included).
    """
    temperature = _finite_number(value, "temperature")
    if temperature < 0:
        raise ValueError("temperature must be nonnegative")
    return temperature


def validate_top_p(value):
    """Return ``value`` as a float ``top_p``, from 0 to 1; shared like the temperature's."""
    top_p = _finite_number(value, "top_p")
    if not 0 <= top_p <= 1:
        raise ValueError("top_p must be between 0 and 1")
    return top_p


def thaw_json(value):
    """Return fresh JSON containers; never expose a frozen config's internals."""
    if isinstance(value, MappingABC):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


def freeze_extra_sample_params(value, profile=None):
    """Validate and freeze request-body extensions.

    Without a profile only names reserved for every API are checked; bindings
    and adapters also reject the names owned by their API's adapter.
    """
    if not isinstance(value, MappingABC):
        raise ValueError("extra_sample_params must be an object.")
    reserved = (_RESERVED_EXTRA_SAMPLE_PARAMS if profile is None
                else _PROFILE_RESERVED_EXTRA_SAMPLE_PARAMS[_normalize_profile(profile)])
    if profile is not None and _normalize_profile(profile) == "chat-completions":
        traced = sorted(key for key in value if isinstance(key, str)
                        and key.lower() in TOKEN_TRACE_FIELDS)
        if traced:
            raise ValueError(f"Extra sample param {traced[0]} belongs to endpoint.token_trace; "
                             "set that instead.")
    if any(not isinstance(key, str) or not key or key.lower() in reserved
           or any(ord(char) < 32 for char in key) for key in value):
        raise ValueError("Invalid or adapter-owned extra sample param.")
    if profile is not None and _normalize_profile(profile) in ("responses", "codex"):
        shapeless = [key for key in RESPONSES_DEFAULT_FIELDS
                     if key in value and not isinstance(value[key], MappingABC)]
        if shapeless:
            raise ValueError(f"Extra sample param {shapeless[0]} must be an object, as the "
                             "Responses API takes it.")
    frozen = _freeze_json(value)
    try:
        encoded = json.dumps(thaw_json(frozen), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("Extra sample params are not valid JSON.") from None
    if len(encoded) > MAX_EXTRA_SAMPLE_PARAMS_BYTES:
        raise ValueError("Extra sample params exceed the size limit.")
    return frozen


def validate_endpoint_url(value):
    """Validate a complete external endpoint URL."""
    try:
        if not isinstance(value, str) or not value or any(char.isspace() or ord(char) < 32 for char in value):
            raise ValueError()
        parsed = urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment or parsed.port == 0):
            raise ValueError()
    except (ValueError, TypeError):
        raise ValueError(
            "Endpoint URL must be HTTP(S), without credentials, query, or fragment."
        ) from None


def _normalize_profile(profile: str) -> str:
    if isinstance(profile, str):
        profile = _PROFILE_ALIASES.get(profile, profile)
    if not isinstance(profile, str) or profile not in _PROFILES:
        raise ValueError("unknown model catalog profile")
    return profile


def canonical_profile(profile: str) -> str:
    """A profile's canonical name, an alias's included (``gemini`` is
    ``gemini-interactions``); ValueError for an unknown profile."""
    return _normalize_profile(profile)


def _require_identifier(value: object, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{field_name} must be nonempty and contain no whitespace or controls")


def normalize_endpoint_auth(auth: Any) -> Any:
    """Canonicalize endpoint auth aliases (codex-login -> codex-oauth-login)."""
    if auth == "codex-login":
        return "codex-oauth-login"
    return auth


LOGIN_AUTH_METHODS = frozenset(("codex-oauth-login", "gemini-oauth-login"))


@dataclass(frozen=True)
class EndpointSpec:
    """Non-secret delivery authority; only claude-relay has no HTTP URL."""

    api: str
    url: Optional[str]
    model: Optional[str] = None
    auth: str = "none"
    # Resolved login reference, not file contents. Filled at the launch boundary.
    auth_file: Optional[str] = None
    # Per-API prefix caching policy; None uses the API default. Not part of connection identity.
    prefix_caching: Optional[str] = None
    # Automatic retries (ERROR_RETRY_FIELDS): each a count or
    # ERROR_RETRIES_UNBOUNDED. An unset class field follows error_retries, and
    # an unset error_retries is DEFAULT_ERROR_RETRIES. Not part of the
    # connection identity.
    error_retries: Optional[Union[int, str]] = None
    rate_limit_error_retries: Optional[Union[int, str]] = None
    timeout_error_retries: Optional[Union[int, str]] = None
    refusal_error_retries: Optional[Union[int, str]] = None
    auth_error_retries: Optional[Union[int, str]] = None
    # TOKEN_TRACE_LEVELS; None is none. Not part of the connection identity.
    token_trace: Optional[str] = None
    # The User-Agent header's whole value (validate_user_agent), for HTTP APIs;
    # None is the default, _http.USER_AGENT. Not part of the connection identity.
    user_agent: Optional[str] = None
    # Gemini Interactions only: whether API-side Google Search grounding is
    # enabled (None/False is off). Not part of the connection identity.
    google_search: Optional[bool] = None

    def __post_init__(self):
        object.__setattr__(self, "api", _normalize_profile(self.api))
        object.__setattr__(self, "auth", normalize_endpoint_auth(self.auth))
        if self.api == "claude-relay":
            if self.url is not None or self.auth != "runtime" or self.auth_file is not None:
                raise ValueError("claude-relay requires no URL, runtime-owned auth, and no auth file")
        else:
            validate_endpoint_url(self.url)
            if self.auth == "runtime":
                raise ValueError("runtime-owned auth is only valid for claude-relay")
        if self.model is not None:
            _require_identifier(self.model, "endpoint.model")
        if not isinstance(self.auth, str) or not (
            self.auth in {"none", "supplied", "codex-oauth-login", "gemini-oauth-login", "runtime"}
            or (self.auth.startswith("env:") and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.auth[4:]))
        ):
            raise ValueError(
                "endpoint.auth must be none, supplied, codex-oauth-login, gemini-oauth-login, or env:NAME"
            )
        if self.auth == "codex-oauth-login" and self.api != "codex":
            raise ValueError("codex-oauth-login requires the Codex API")
        if self.auth == "gemini-oauth-login" and self.api != "gemini-interactions":
            raise ValueError("gemini-oauth-login requires the Gemini Interactions API")
        if self.auth_file is not None:
            if self.auth not in LOGIN_AUTH_METHODS or not isinstance(self.auth_file, str) or not self.auth_file.strip() or "\x00" in self.auth_file:
                raise ValueError("auth_file requires a nonempty login reference")
        if self.prefix_caching is not None:
            validate_prefix_caching(self.prefix_caching, api=self.api, name="endpoint.prefix_caching")
        for name in ERROR_RETRY_FIELDS:
            if getattr(self, name) is not None:
                validate_error_retries(getattr(self, name), "endpoint." + name)
        if self.rate_limit_error_retries is not None and self.api == "claude-relay":
            raise ValueError("endpoint.rate_limit_error_retries does not apply to Claude Relay")
        if self.token_trace is not None:
            validate_token_trace(self.token_trace)
            if self.api != "chat-completions":
                raise ValueError("endpoint.token_trace requires the Chat Completions API")
        if self.user_agent is not None:
            validate_user_agent(self.user_agent)
            # The native CLI makes the requests, with its own.
            if self.api == "claude-relay":
                raise ValueError("endpoint.user_agent does not apply to Claude Relay")
        if self.google_search is not None:
            if not isinstance(self.google_search, bool):
                raise ValueError("endpoint.google_search must be true or false")
            if self.api != "gemini-interactions":
                raise ValueError("endpoint.google_search requires the Gemini Interactions API")

    @property
    def prompt_caching(self) -> Optional[str]:
        """Deprecated alias for ``prefix_caching``."""
        return self.prefix_caching

    @property
    def environment_variable(self):
        return self.auth[4:] if self.auth.startswith("env:") else None

    @property
    def connection_identity(self):
        return self.api, self.url, self.auth, self.auth_file

    @property
    def is_official_codex(self):
        return self.api == "codex" and self.url.rstrip("/") == CODEX_RESPONSES_API_URL + "/responses"

    @property
    def is_official_gemini_oauth(self):
        if self.api != "gemini-interactions" or not isinstance(self.url, str):
            return False
        parsed = urlsplit(self.url)
        return (
            parsed.scheme == "https"
            and parsed.hostname == "generativelanguage.googleapis.com"
            and parsed.port is None
        )

    @property
    def supports_remote_compaction(self):
        """Codex remote compaction: the official route, with its login or a supplied token."""
        return self.is_official_codex and self.auth in {"codex-oauth-login", "supplied"}


_ENDPOINT_SPEC_INIT = EndpointSpec.__init__


def _endpoint_spec_init(self, *args, prompt_caching=_UNSET, **kwargs):
    if prompt_caching is not _UNSET:
        warnings.warn(
            "EndpointSpec.prompt_caching is deprecated; use prefix_caching.",
            FutureWarning,
            stacklevel=2,
        )
        kwargs["prefix_caching"] = prompt_caching
    _ENDPOINT_SPEC_INIT(self, *args, **kwargs)


EndpointSpec.__init__ = _endpoint_spec_init

@dataclass(frozen=True)
class ModelLimits:
    """Context policy and known ceilings for one catalogued model."""

    auto_compaction_context_tokens: Optional[int] = None
    max_context_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        for name in (
            "auto_compaction_context_tokens",
            "max_context_tokens",
            "max_output_tokens",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer or None")
        if (
            self.auto_compaction_context_tokens is not None
            and self.max_context_tokens is not None
            and self.auto_compaction_context_tokens > self.max_context_tokens
        ):
            raise ValueError(
                "auto-compaction context must not exceed maximum context"
            )


@dataclass(frozen=True)
class ModelTimeouts:
    """Per-model wait budgets in seconds; ``None`` keeps the built-in default.

    ``request_seconds`` is the HTTP blocking-I/O timeout of an HTTP API's model
    requests, per operation and per attempt. The others are Claude Relay's
    generation, parked, startup, stop, and idle deadlines; ``idle_seconds`` 0
    keeps no native process between turns. Launch options, ``/config``, and
    per-call params take precedence; account commands never use these.
    """

    request_seconds: Optional[float] = None
    generation_seconds: Optional[float] = None
    parked_seconds: Optional[float] = None
    startup_seconds: Optional[float] = None
    stop_seconds: Optional[float] = None
    idle_seconds: Optional[float] = None

    def __post_init__(self) -> None:
        for name in MODEL_TIMEOUT_FIELDS:
            value = getattr(self, name)
            if value is not None:
                validate = validate_idle_seconds if name == "idle_seconds" else validate_timeout_seconds
                object.__setattr__(self, name, validate(value, name))


# The SampleParams fields that a catalog entry may set (sample_params.<name>).
SAMPLE_PARAM_DEFAULT_FIELDS = ("temperature", "top_p")
# The APIs whose adapters send them. Codex rejects them, and Claude Relay
# cannot pass them to its native client.
_SAMPLE_PARAM_APIS = frozenset((
    "chat-completions", "messages", "responses", "gemini-interactions", "gemini-legacy",
))


@dataclass(frozen=True)
class SampleParamDefaults:
    """A model's typed sample params from the catalog; ``None`` sends none.

    Pythia request preferences, not claims about a model's native defaults:
    an unset field leaves the server's default. A per-call ``SampleParams``
    value takes precedence, also in compaction requests, which inherit the
    turn's params. Only the APIs whose adapters send these fields accept them
    (``sample_params_route_error``).
    """

    temperature: Optional[float] = None
    top_p: Optional[float] = None

    def __post_init__(self) -> None:
        if self.temperature is not None:
            object.__setattr__(self, "temperature", validate_temperature(self.temperature))
        if self.top_p is not None:
            object.__setattr__(self, "top_p", validate_top_p(self.top_p))


def sample_params_route_error(api: str, defaults: SampleParamDefaults) -> Optional[str]:
    """Why ``defaults`` can't be sent on ``api``, or None."""
    if api in _SAMPLE_PARAM_APIS or defaults == SampleParamDefaults():
        return None
    return ("Codex and Claude Relay requests carry no temperature or top_p; sample params "
            "require the chat-completions, messages, or responses API")


# What a catalog's [compaction] section and a model section's compaction.*
# fields set; each is the runtime setting "compaction_" + its name.
COMPACTION_DEFAULT_FIELDS = ("mode", "pi_keep_recent_tokens", "pi_max_output_tokens")
# [compaction] applies to every route, but only some routes have provider.
SECTION_PROVIDER_ERROR = (
    "it may not name provider, which only some routes have; legacydefault names "
    "each route's own method"
)


def _compaction_grammar():
    """The compaction module, for its sequence grammar.

    It imports ``model``, which imports this module, so it is imported on use.
    """
    from . import compaction

    return compaction


@dataclass(frozen=True)
class CompactionDefaults:
    """Compaction settings from a model catalog; ``None`` leaves the next layer's.

    A model entry's values (``compaction.*``) apply over the catalog's
    ``[compaction]`` section, field by field (``over``); launch options and
    ``/config`` apply over both, as pi's ``compaction.modelOverrides`` do.
    ``mode`` is a compaction sequence, kept in its normal form;
    ``pi_keep_recent_tokens`` may be 0, and ``pi_max_output_tokens`` is
    positive.
    """

    mode: Optional[str] = None
    pi_keep_recent_tokens: Optional[int] = None
    pi_max_output_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        if self.mode is not None:
            object.__setattr__(
                self, "mode", _compaction_grammar().normalize_compaction_mode(self.mode))
        for name, minimum, kind in (("pi_keep_recent_tokens", 0, "nonnegative"),
                                    ("pi_max_output_tokens", 1, "positive")):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < minimum
            ):
                raise ValueError(f"{name} must be a {kind} integer or None")

    def over(self, base: "CompactionDefaults") -> "CompactionDefaults":
        """These values where set, else ``base``'s."""
        return CompactionDefaults(**{
            name: getattr(base, name) if getattr(self, name) is None else getattr(self, name)
            for name in COMPACTION_DEFAULT_FIELDS
        })


def compaction_route_error(endpoint: EndpointSpec, mode: Optional[str]) -> Optional[str]:
    """Why a compaction ``mode`` can't run on ``endpoint``, or None.

    ``provider`` needs the endpoint's own compaction: Anthropic server-side
    compaction on Messages, where it comes first since it runs inside
    samples, or Codex remote compaction (``supports_remote_compaction``).
    Launch options can change the endpoint, so frontends check again for the
    route they bind.
    """
    if mode is None:
        return None
    methods = _compaction_grammar().compaction_methods(mode)
    if "provider" not in methods:
        return None
    if endpoint.api == "messages":
        if "provider" in methods[1:]:
            return ("on Messages, provider may only come first: it turns on server-side "
                    "compaction, which runs inside samples")
        return None
    if not endpoint.supports_remote_compaction:
        return "this endpoint has no provider compaction"
    return None


# TODO: Fold these typed presets into extra_sample_params (Responses ``reasoning``
# and ``text``), as catalog v3 did for Messages effort; Responses would then
# no longer reserve those fields.
@dataclass(frozen=True)
class ResponsesDefaults:
    """Pythia request preferences, not claims about a model's native defaults."""

    reasoning_effort: Optional[str] = None
    reasoning_summary: Optional[str] = None
    text_verbosity: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("reasoning_effort", "reasoning_summary", "text_verbosity"):
            value = getattr(self, name)
            if value is not None:
                _require_identifier(value, name)


# What a catalog's [display] section sets: how the frontends show each kind
# of item; each is the runtime setting "display_" + its name.
DISPLAY_FIELDS = ("assistant",)
# display.assistant: markdown styles an assistant message's headings, bold
# text and tables (_markdown_display); plain shows it as written.
DISPLAY_ASSISTANT_VALUES = ("markdown", "plain")
DEFAULT_DISPLAY_ASSISTANT = "markdown"


@dataclass(frozen=True)
class DisplayDefaults:
    """A catalog's [display] settings; ``None`` leaves the built-in default.

    Launch options and ``/config`` apply over them. They concern the
    frontends' display only, never a model or its requests.
    """

    assistant: Optional[str] = None

    def __post_init__(self) -> None:
        if self.assistant is not None and self.assistant not in DISPLAY_ASSISTANT_VALUES:
            raise ValueError(f"assistant must be {' or '.join(DISPLAY_ASSISTANT_VALUES)}")


# What a catalog's [afk] section sets: the CLI's AFK (/afk, /autoafk,
# /autonoafk, and /auto), which tells main that the user is away (_cli_afk).
# Reminders repeat within icron's bounds for repeats (IcronLimits.min_every
# and max_delay).
AFK_FIELDS = ("interval_seconds", "auto_enable", "auto_disable", "message")
DEFAULT_AFK_INTERVAL_SECONDS = 1800
MIN_AFK_INTERVAL_SECONDS = 30
MIN_AFK_AFTER_SECONDS = 60  # a duration rule's shortest, as AFK's commands and the catalog give it
MAX_AFK_SECONDS = 7 * 24 * 3600
AFK_MESSAGE_MAX_CHARS = 4000
AFK_WHEN_EXPECTED = ("a duration such as 20m (s, m, h, or d; 1m to 7d), a local time of day "
                     "such as 18:00, or a local date and time such as 2026-11-07 18:00")
# A rule's class (AfkWhen.kind), as notices and errors name it: singular, plural.
AFK_CLASSES = {"after": ("duration", "durations"), "daily": ("time of day", "times of day"),
               "once": ("date and time", "dates and times")}
_AFK_DURATION = re.compile(r"([1-9][0-9]*)([smhd])")
_AFK_CLOCK_TIME = re.compile(r"([01]?[0-9]|2[0-3]):([0-5][0-9])")
_AFK_DATE_TIME = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})[T ]([01]?[0-9]|2[0-3]):([0-5][0-9])")
_AFK_UNITS = (("d", 86400), ("h", 3600), ("m", 60), ("s", 1))


@dataclass(frozen=True)
class AfkWhen:
    """When an automatic AFK rule fires, as [afk] auto_enable and auto_disable,
    and /autoafk, give it (parse_afk_when). ``kind`` is "after": a duration,
    ``seconds``; "daily": a local time of day, ``clock`` (HH:MM); or "once": a
    local date and time, ``moment`` (naive, to the minute). str() writes it as
    parse_afk_when reads it: 20m, 08:30, or 2026-11-07 18:00.
    """

    kind: str
    seconds: Optional[int] = None
    clock: Optional[str] = None
    moment: Optional[datetime] = None

    def __post_init__(self) -> None:
        fields = {"after": "seconds", "daily": "clock", "once": "moment"}
        if self.kind not in fields:
            raise ValueError("kind must be after, daily, or once")
        if any(getattr(self, name) is not None for name in fields.values()
               if name != fields[self.kind]):
            raise ValueError(f"{self.kind} sets only {fields[self.kind]}")
        if self.kind == "after":
            if (isinstance(self.seconds, bool) or not isinstance(self.seconds, int)
                    or not MIN_AFK_AFTER_SECONDS <= self.seconds <= MAX_AFK_SECONDS):
                raise ValueError("expected a duration from 1m to 7d")
        elif self.kind == "daily":
            match = (_AFK_CLOCK_TIME.fullmatch(self.clock) if isinstance(self.clock, str)
                     else None)
            if match is None:
                raise ValueError("expected a local time of day as HH:MM, such as 08:30")
            object.__setattr__(self, "clock", f"{int(match.group(1)):02d}:{match.group(2)}")
        elif (not isinstance(self.moment, datetime) or self.moment.tzinfo is not None
              or self.moment.second or self.moment.microsecond):
            raise ValueError("expected a local date and time, to the minute")

    def __str__(self) -> str:
        if self.kind == "after":
            unit, size = next((unit, size) for unit, size in _AFK_UNITS
                              if self.seconds % size == 0)
            return f"{self.seconds // size}{unit}"
        if self.kind == "daily":
            return self.clock
        return self.moment.strftime("%Y-%m-%d %H:%M")


def parse_afk_when(text) -> AfkWhen:
    """[afk] auto_enable's or auto_disable's value, or /autoafk's argument: a
    duration (20m), a local time of day (18:00), or a local date and time
    (2026-11-07 18:00, or 2026-11-07T18:00). Raises ValueError, which says
    what was expected."""
    if not isinstance(text, str):
        raise ValueError(f"expected {AFK_WHEN_EXPECTED}")
    text = " ".join(text.split())
    match = _AFK_DURATION.fullmatch(text)
    if match is not None:
        size = dict(_AFK_UNITS)[match.group(2)]
        return AfkWhen("after", seconds=int(match.group(1)) * size)
    if _AFK_CLOCK_TIME.fullmatch(text) is not None:
        return AfkWhen("daily", clock=text)
    match = _AFK_DATE_TIME.fullmatch(text)
    if match is not None:
        try:
            moment = datetime(*(int(part) for part in match.groups()))
        except ValueError:
            raise ValueError("expected a real date and time, such as 2026-11-07 18:00") from None
        return AfkWhen("once", moment=moment)
    raise ValueError(f"expected {AFK_WHEN_EXPECTED}")


def parse_afk_rules(text) -> Tuple[AfkWhen, ...]:
    """[afk] auto_enable's or auto_disable's value: rules as parse_afk_when
    reads them, separated by commas, at most one per class. Raises
    ValueError, which says what was expected."""
    if not isinstance(text, str):
        raise ValueError(f"expected {AFK_WHEN_EXPECTED}")
    items = [item.strip() for item in text.split(",")]
    rules = []
    for item in items:
        try:
            rules.append(parse_afk_when(item))
        except ValueError as exc:
            if len(items) == 1:
                raise
            raise ValueError(f"{item or 'an empty rule'}: {exc}") from None
    error = afk_rules_error(rules)
    if error is not None:
        raise ValueError(error)
    return tuple(rules)


def afk_rules_error(rules) -> Optional[str]:
    """Why ``rules`` can't be the rules of one kind, as "expected …": one
    that isn't an AfkWhen, or two of one class. None if they can."""
    seen = {}
    for rule in rules:
        if not isinstance(rule, AfkWhen):
            return f"expected {AFK_WHEN_EXPECTED}"
        if rule.kind in seen:
            return (f"expected at most one rule per class, but {seen[rule.kind]} and {rule} "
                    f"are both {AFK_CLASSES[rule.kind][1]}")
        seen[rule.kind] = rule
    return None


def afk_shared_time(enable, disable) -> Optional[AfkWhen]:
    """A time of day, or a date and time, among the rules of both kinds: it
    would end AFK and start it again there. None if there's none."""
    return next((rule for rule in enable or ()
                 if rule.kind != "after" and rule in tuple(disable or ())), None)


def afk_pair_error(enable, disable) -> Optional[str]:
    """Why auto_enable's and auto_disable's rules can't go together, or None."""
    shared = afk_shared_time(enable, disable)
    if shared is None:
        return None
    return (f"auto_enable and auto_disable both have {shared}, so AFK would end and start "
            "again there")


def afk_field_error(name: str, value) -> Optional[str]:
    """Why ``value`` can't be [afk]'s ``name``, as "expected …"; None if it can."""
    if value is None:
        return None
    if name == "interval_seconds":
        if isinstance(value, bool) or not isinstance(value, int) or not (
                MIN_AFK_INTERVAL_SECONDS <= value <= MAX_AFK_SECONDS):
            return (f"expected a whole number of seconds from {MIN_AFK_INTERVAL_SECONDS} to "
                    f"{MAX_AFK_SECONDS}, or null")
    elif name in ("auto_enable", "auto_disable"):
        if isinstance(value, AfkWhen):
            return None
        if isinstance(value, tuple):
            error = afk_rules_error(value) if value else f"expected {AFK_WHEN_EXPECTED}"
            return None if error is None else f"{error}, or null"
        try:
            parse_afk_rules(value)
        except ValueError as exc:
            return f"{exc}, or null"
    elif name == "message":
        if not isinstance(value, str) or not value.strip() or len(value) > AFK_MESSAGE_MAX_CHARS:
            return f"expected nonblank text of at most {AFK_MESSAGE_MAX_CHARS} characters, or null"
    else:
        return f"expected one of {', '.join(AFK_FIELDS)}"
    return None


@dataclass(frozen=True)
class AfkDefaults:
    """A catalog's [afk] settings; ``None`` leaves the built-in default.

    ``interval_seconds``: between AFK's reminders (default 1800).
    ``auto_enable``: the rules that turn AFK on by itself, which /autoafk and
    /noautoafk change: after a duration without a message from the user, at a
    time each day, or once (default: none). ``auto_disable``: the rules that
    turn it off by itself, besides the user's next message, which /autonoafk
    and /noautonoafk change: once it has been on for a duration, at a time
    each day, or once (default: none). Each is a tuple of AfkWhen, at most
    one per class, given also as one AfkWhen or as text that parse_afk_rules
    reads; the two can't share a time (afk_pair_error). ``message``: what a
    reminder says after its first sentence (default: the CLI's guidance).
    They concern the CLI only, never a model or its requests.
    """

    interval_seconds: Optional[int] = None
    auto_enable: Optional[Tuple[AfkWhen, ...]] = None
    auto_disable: Optional[Tuple[AfkWhen, ...]] = None
    message: Optional[str] = None

    def __post_init__(self) -> None:
        for name in AFK_FIELDS:
            error = afk_field_error(name, getattr(self, name))
            if error is not None:
                raise ValueError(f"afk {name}: {error}")
        for name in ("auto_enable", "auto_disable"):
            value = getattr(self, name)
            if isinstance(value, str):  # as the catalog writes it
                value = parse_afk_rules(value)
            elif isinstance(value, AfkWhen):
                value = (value,)
            object.__setattr__(self, name, value)
        error = afk_pair_error(self.auto_enable, self.auto_disable)
        if error is not None:
            raise ValueError(f"afk {error}")


@dataclass(frozen=True)
class ModelSpec:
    """A named policy and its single authoritative endpoint."""

    name: str
    endpoint: EndpointSpec
    limits: ModelLimits = field(default_factory=ModelLimits)
    responses: Optional[ResponsesDefaults] = None
    aliases: Tuple[str, ...] = ()
    source: Optional[str] = None
    extra_sample_params: Mapping = field(default_factory=dict)
    timeouts: ModelTimeouts = field(default_factory=ModelTimeouts)
    compaction: CompactionDefaults = field(default_factory=CompactionDefaults)
    sample_params: SampleParamDefaults = field(default_factory=SampleParamDefaults)

    def __post_init__(self) -> None:
        _require_identifier(self.name, "name")
        if not isinstance(self.endpoint, EndpointSpec):
            raise TypeError("endpoint must be EndpointSpec")
        _require_identifier(self.endpoint.model, "endpoint.model")
        if not isinstance(self.limits, ModelLimits):
            raise TypeError("limits must be ModelLimits")
        if (self.endpoint.api == "messages" and self.limits.auto_compaction_context_tokens is not None
                and self.limits.auto_compaction_context_tokens < MESSAGES_MIN_COMPACTION_TRIGGER_TOKENS):
            raise ValueError("Messages compaction threshold must be at least 50000.")
        if not isinstance(self.timeouts, ModelTimeouts):
            raise TypeError("timeouts must be ModelTimeouts")
        if self.endpoint.api == "claude-relay":
            if self.timeouts.request_seconds is not None:
                raise ValueError("Claude Relay sends no HTTP model requests; use its relay timeouts")
        elif any(getattr(self.timeouts, name) is not None for name in _RELAY_TIMEOUT_FIELDS):
            raise ValueError("Generation, parked, startup, stop, and idle timeouts require Claude Relay")
        if not isinstance(self.compaction, CompactionDefaults):
            raise TypeError("compaction must be CompactionDefaults")
        error = compaction_route_error(self.endpoint, self.compaction.mode)
        if error is not None:
            raise ValueError(f"compaction.mode: {error}")
        if not isinstance(self.sample_params, SampleParamDefaults):
            raise TypeError("sample_params must be SampleParamDefaults")
        error = sample_params_route_error(self.endpoint.api, self.sample_params)
        if error is not None:
            raise ValueError(error)
        if self.responses is not None:
            if not isinstance(self.responses, ResponsesDefaults):
                raise TypeError("responses must be ResponsesDefaults or None")
            if self.endpoint.api not in {"codex", "responses"}:
                raise ValueError("Responses defaults require a Responses endpoint API")
        if isinstance(self.aliases, (str, bytes)):
            raise TypeError("aliases must be an iterable of strings")
        aliases = tuple(self.aliases)
        for alias in aliases:
            _require_identifier(alias, "alias")
        object.__setattr__(self, "aliases", aliases)
        if self.source is not None and (not isinstance(self.source, str) or not self.source.strip()):
            raise ValueError("source must be a nonempty string or None")
        object.__setattr__(self, "extra_sample_params", freeze_extra_sample_params(
            self.extra_sample_params, self.endpoint.api,
        ))


_CHATGPT = EndpointSpec(
    "codex", CODEX_RESPONSES_API_URL + "/responses", auth="codex-oauth-login",
)
_OPENAI = EndpointSpec(
    "responses", OPENAI_RESPONSES_API_URL + "/responses", auth="env:OPENAI_API_KEY",
)
_META = EndpointSpec(
    "codex", META_RESPONSES_API_URL + "/responses", auth="env:META_API_KEY",
)
_ANTHROPIC = EndpointSpec(
    "messages", ANTHROPIC_MESSAGES_API_URL + "/v1/messages",
    auth="env:ANTHROPIC_API_KEY",
)
_TINKER = EndpointSpec(
    "chat-completions", TINKER_CHAT_COMPLETIONS_API_URL + "/chat/completions",
    auth="env:TINKER_API_KEY",
)
_GEMINI_INTERACTIONS = EndpointSpec(
    "gemini-interactions", GEMINI_INTERACTIONS_API_URL, auth="env:GEMINI_API_KEY",
)
_PROFILE_DEFAULT_ENDPOINTS = MappingProxyType({
    "claude-relay": EndpointSpec("claude-relay", None, auth="runtime"),
    "codex": _CHATGPT,
    "responses": _OPENAI,
    "messages": _ANTHROPIC,
    "chat-completions": EndpointSpec(
        "chat-completions", "http://127.0.0.1:8000/v1/chat/completions",
    ),
    "gemini-legacy": EndpointSpec("gemini-legacy", GEMINI_LEGACY_API_URL, auth="env:GEMINI_API_KEY"),
    "gemini-interactions": _GEMINI_INTERACTIONS,
})

_GPT_LIMITS = ModelLimits(
    auto_compaction_context_tokens=872_000,
    max_context_tokens=1_000_000,
    max_output_tokens=128_000,
)
_CLAUDE_LIMITS = ModelLimits(
    auto_compaction_context_tokens=872_000,
    max_context_tokens=1_000_000,
    max_output_tokens=128_000,
)
_GPT6_RESPONSES = ResponsesDefaults(reasoning_summary="auto", text_verbosity="low")
_GPT6_2_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_SUMMARIZED_THINKING = {"thinking": {"type": "adaptive", "display": "summarized"}}
# Gemini 4 shares one 1,048,576-token window between input, thinking, and
# output, and a synchronous request produces at most 65,536 tokens: the
# threshold leaves that much headroom, as Claude's leaves its 128,000. (A
# non-streaming request, as Pythia's are, produces at most 32,768 on Carbon.)
_GEMINI_4_LIMITS = ModelLimits(
    auto_compaction_context_tokens=983_040,
    max_context_tokens=1_048_576,
    max_output_tokens=65_536,
)
# Thought summaries, which Gemini sends only when asked (none by default).
# The thinking level is left unset, for the model's default: high on Hydrogen,
# Helium, and Neon, medium on Carbon.
_GEMINI_THOUGHT_SUMMARIES = {"generation_config": {"thinking_summaries": "auto"}}
_GEMINI_4_HELIUM_LEVELS = ("minimal", "low", "medium", "high", "xhigh")

_CODEX_GPT5_6_SOL = ModelSpec(
    name="codex-gpt-5.6-sol",
    endpoint=replace(_CHATGPT, model="gpt-5.6-sol"),
    limits=_GPT_LIMITS,
    responses=ResponsesDefaults(),
    source=(
        "codex-latest-20260904/codex-rs/models-manager/models.json; "
        "Pythia auto-compaction/max-context policy override"
    ),
)
_CODEX_GPT6_ASTRA = ModelSpec(
    name="codex-gpt-6-astra",
    endpoint=replace(_CHATGPT, model="gpt-6-astra"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "codex-latest-20260904/codex-rs/models-manager/models.json; "
        "Pythia auto-compaction/max-context policy override"
    ),
)
_CODEX_GPT6_SOL = ModelSpec(
    name="codex-gpt-6-sol",
    endpoint=replace(_CHATGPT, model="gpt-6-sol"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "codex-latest-20260927/codex-rs/models-manager/models.json; "
        "Pythia auto-compaction/max-context policy override"
    ),
)
_CODEX_GPT6_LUNA = ModelSpec(
    name="codex-gpt-6-luna",
    endpoint=replace(_CHATGPT, model="gpt-6-luna"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "codex-latest-20260927/codex-rs/models-manager/models.json; "
        "Pythia auto-compaction/max-context policy override"
    ),
)
_CODEX_GPT6_1_SOL = ModelSpec(
    name="codex-gpt-6.1-sol",
    endpoint=replace(_CHATGPT, model="gpt-6.1-sol"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://github.com/openai/codex/blob/b1e72963c3b71a9265a551e54beff078384efed9/"
        "codex-rs/models-manager/models.json; "
        "Pythia auto-compaction/max-context policy override"
    ),
)
_CODEX_GPT6_1_TERRA = ModelSpec(
    name="codex-gpt-6.1-terra",
    endpoint=replace(_CHATGPT, model="gpt-6.1-terra"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "OpenAI model list and a ChatGPT Codex request, 2026-11-01; not yet in "
        "codex-rs/models-manager/models.json, so GPT-6.1 Sol's capacities; "
        "Pythia auto-compaction/max-context policy override"
    ),
)
_CODEX_GPT6_2_ASTRA = ModelSpec(
    name="codex-gpt-6.2-astra",
    endpoint=replace(_CHATGPT, model="gpt-6.2-astra"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://chatgpt.com/backend-api/codex/models, 2026-11-17; "
        "Pythia context/output policy override"
    ),
)
_CODEX_GPT6_2_SOL = ModelSpec(
    name="codex-gpt-6.2-sol",
    endpoint=replace(_CHATGPT, model="gpt-6.2-sol"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://chatgpt.com/backend-api/codex/models, 2026-11-17; "
        "Pythia context/output policy override"
    ),
)
_CODEX_GPT6_3_ASTRA = ModelSpec(
    name="codex-gpt-6.3-astra",
    endpoint=replace(_CHATGPT, model="gpt-6.3-astra"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://chatgpt.com/backend-api/codex/models, 2026-12-12; "
        "Pythia context/output policy override"
    ),
)
_GPT5_6_SOL = ModelSpec(
    name="gpt-5.6-sol",
    endpoint=replace(_OPENAI, model="gpt-5.6-sol"),
    limits=_GPT_LIMITS,
    responses=ResponsesDefaults(),
    source=(
        "https://developers.openai.com/api/docs/models/gpt-5.6-sol; "
        "Pythia context/output policy override"
    ),
)
_GPT6_ASTRA = ModelSpec(
    name="gpt-6-astra",
    endpoint=replace(_OPENAI, model="gpt-6-astra"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://developers.openai.com/api/docs/models/gpt-6-astra; "
        "Pythia context/output policy override"
    ),
)
_GPT6_SOL = ModelSpec(
    name="gpt-6-sol",
    endpoint=replace(_OPENAI, model="gpt-6-sol"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://developers.openai.com/api/docs/models/gpt-6-sol; "
        "Pythia context/output policy override"
    ),
)
_GPT6_LUNA = ModelSpec(
    name="gpt-6-luna",
    endpoint=replace(_OPENAI, model="gpt-6-luna"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://developers.openai.com/api/docs/models/gpt-6-luna; "
        "Pythia context/output policy override"
    ),
)
_GPT6_1_SOL = ModelSpec(
    name="gpt-6.1-sol",
    endpoint=replace(_OPENAI, model="gpt-6.1-sol"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://developers.openai.com/api/docs/models/gpt-6.1-sol; "
        "Pythia context/output policy override"
    ),
)
_GPT6_1_TERRA = ModelSpec(
    name="gpt-6.1-terra",
    endpoint=replace(_OPENAI, model="gpt-6.1-terra"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://developers.openai.com/api/docs/models/gpt-6.1-terra; "
        "Pythia context/output policy override"
    ),
)
_GPT6_2_ASTRA = ModelSpec(
    name="gpt-6.2-astra",
    endpoint=replace(_OPENAI, model="gpt-6.2-astra"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://developers.openai.com/api/docs/models/gpt-6.2-astra; "
        "Pythia context/output policy override"
    ),
)
_GPT6_2_SOL = ModelSpec(
    name="gpt-6.2-sol",
    endpoint=replace(_OPENAI, model="gpt-6.2-sol"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://developers.openai.com/api/docs/models/gpt-6.2-sol; "
        "Pythia context/output policy override"
    ),
)
_GPT6_3_ASTRA = ModelSpec(
    name="gpt-6.3-astra",
    endpoint=replace(_OPENAI, model="gpt-6.3-astra"),
    limits=_GPT_LIMITS,
    responses=_GPT6_RESPONSES,
    source=(
        "https://developers.openai.com/api/docs/models/gpt-6.3-astra; "
        "Pythia context/output policy override"
    ),
)
_SPARK = ModelSpec(
    name="muse-spark-1.3",
    endpoint=replace(_META, model="muse-spark-1.3-contributor"),
    responses=ResponsesDefaults(),
    source="Existing Pythia Meta Responses integration presets; token capacities unknown",
)
_FABLE_5_1 = ModelSpec(
    name="claude-fable-5.1",
    endpoint=replace(_ANTHROPIC, model="claude-fable-5-1"),
    limits=_CLAUDE_LIMITS,
    source=(
        "https://platform.claude.com/docs/en/models/fable-5-1/overview; "
        "https://platform.claude.com/docs/en/build-with-claude/effort"
    ),
    extra_sample_params={"thinking": {"type": "adaptive"}},
)
_FABLE_5_2 = ModelSpec(
    name="claude-fable-5.2",
    endpoint=replace(_ANTHROPIC, model="claude-fable-5-2"),
    limits=_CLAUDE_LIMITS,
    source=(
        "https://platform.claude.com/docs/en/models/fable-5-2/overview; "
        "https://platform.claude.com/docs/en/build-with-claude/effort; "
        "Anthropic Models API and a Messages request with summarized thinking, 2026-11-15"
    ),
    extra_sample_params=_SUMMARIZED_THINKING,
)
_OPUS = ModelSpec(
    name="claude-opus-5.5",
    endpoint=replace(_ANTHROPIC, model="claude-opus-5-5"),
    limits=_CLAUDE_LIMITS,
    source=(
        "https://platform.claude.com/docs/en/models/opus-5-5/overview; "
        "https://platform.claude.com/docs/en/build-with-claude/effort"
    ),
    extra_sample_params=_SUMMARIZED_THINKING,
)
_SONNET = ModelSpec(
    name="claude-sonnet-5.5",
    endpoint=replace(_ANTHROPIC, model="claude-sonnet-5-5"),
    limits=_CLAUDE_LIMITS,
    source=(
        "https://platform.claude.com/docs/en/models/sonnet-5-5/overview; "
        "https://platform.claude.com/docs/en/build-with-claude/effort"
    ),
    extra_sample_params=_SUMMARIZED_THINKING,
)
_HAIKU = ModelSpec(
    name="claude-haiku-5.5",
    endpoint=replace(_ANTHROPIC, model="claude-haiku-5-5"),
    limits=_CLAUDE_LIMITS,
    source=(
        "https://platform.claude.com/docs/en/models/haiku-5-5/overview; "
        "https://platform.claude.com/docs/en/build-with-claude/effort"
    ),
    extra_sample_params=_SUMMARIZED_THINKING,
)
_INKLING_2_SMALL = ModelSpec(
    name="inkling-2-small",
    endpoint=replace(_TINKER, model="thinkingmachines/Inkling-2-Small"),
    limits=ModelLimits(
        auto_compaction_context_tokens=872_000,
        max_context_tokens=1_000_000,
    ),
    source=(
        "Pythia user model catalog entry, 2026-11-06, and a Tinker Chat Completions "
        "request, 2026-11-08; Tinker's /v1/models lists no models, so the output "
        "ceiling is unknown; Pythia auto-compaction/max-context policy"
    ),
)
_GEMINI_4_HYDROGEN = ModelSpec(
    name="gemini-4-hydrogen",
    endpoint=replace(_GEMINI_INTERACTIONS, model="gemini-4-hydrogen"),
    limits=_GEMINI_4_LIMITS,
    source=(
        "https://aistudio.google.com/docs/models/gemini-4-hydrogen.md; "
        "https://aistudio.google.com/docs/thinking.md; Interactions API requests, "
        "2026-11-27; Pythia auto-compaction policy"
    ),
    extra_sample_params=_GEMINI_THOUGHT_SUMMARIES,
)
_GEMINI_4_NEON = ModelSpec(
    name="gemini-4-neon",
    endpoint=replace(_GEMINI_INTERACTIONS, model="gemini-4-neon"),
    limits=_GEMINI_4_LIMITS,
    source=(
        "https://aistudio.google.com/docs/models/gemini-4-neon.md; "
        "https://aistudio.google.com/docs/thinking.md; Interactions API requests, "
        "2026-11-27; Pythia auto-compaction policy"
    ),
    extra_sample_params=_GEMINI_THOUGHT_SUMMARIES,
)
_GEMINI_4_CARBON = ModelSpec(
    name="gemini-4-carbon",
    endpoint=replace(_GEMINI_INTERACTIONS, model="gemini-4-carbon"),
    limits=_GEMINI_4_LIMITS,
    source=(
        "https://aistudio.google.com/docs/models/gemini-4-carbon.md; "
        "https://aistudio.google.com/docs/thinking.md; Interactions API requests, "
        "2026-11-27; Pythia auto-compaction policy"
    ),
    extra_sample_params=_GEMINI_THOUGHT_SUMMARIES,
)
_GEMINI_4_HELIUM = ModelSpec(
    name="gemini-helium",
    aliases=("gemini-4-helium",),
    endpoint=replace(_GEMINI_INTERACTIONS, model="gemini-helium"),
    limits=_GEMINI_4_LIMITS,
    source=(
        "https://aistudio.google.com/docs/models/gemini-helium.md; "
        "https://aistudio.google.com/docs/thinking.md; Interactions API requests, "
        "2026-12-21; Pythia auto-compaction policy"
    ),
    extra_sample_params=_GEMINI_THOUGHT_SUMMARIES,
)


def _efforts(base: ModelSpec, *efforts: str) -> Tuple[ModelSpec, ...]:
    return (base, *(replace(
        base, name=f"{base.name}-{effort}",
        aliases=tuple(f"{alias}-{effort}" for alias in base.aliases),
        responses=replace(base.responses or ResponsesDefaults(), reasoning_effort=effort),
    ) for effort in efforts))


def _messages_efforts(base: ModelSpec, *efforts: str) -> Tuple[ModelSpec, ...]:
    return (base, *(replace(
        base, name=f"{base.name}-{effort}", aliases=(),
        extra_sample_params={**base.extra_sample_params, "output_config": {"effort": effort}},
    ) for effort in efforts))


def _gemini_levels(base: ModelSpec, *levels: str) -> Tuple[ModelSpec, ...]:
    """The base, at the model's default thinking level, and one preset per
    ``generation_config.thinking_level``. Hydrogen and Neon take low, medium,
    high (their default), and xhigh, their highest; Carbon takes low, medium
    (its default), and high, its highest (probed 2026-11-27); Helium takes
    minimal, low, medium, high (its default), and xhigh, its highest (probed
    2026-12-21). None takes max."""
    config = base.extra_sample_params.get("generation_config", {})
    return (base, *(replace(
        base, name=f"{base.name}-{level}",
        aliases=tuple(f"{alias}-{level}" for alias in base.aliases),
        extra_sample_params={**base.extra_sample_params,
                             "generation_config": {**config, "thinking_level": level}},
    ) for level in levels))


_MODEL_SPECS = (
    *_efforts(_CODEX_GPT5_6_SOL, "medium", "max"),
    *_efforts(_CODEX_GPT6_ASTRA, "medium", "max"),
    *_efforts(_CODEX_GPT6_SOL, "medium", "max"),
    *_efforts(_CODEX_GPT6_LUNA, "medium", "max"),
    *_efforts(_CODEX_GPT6_1_SOL, "medium", "max"),
    *_efforts(_CODEX_GPT6_1_TERRA, "medium", "max"),
    *_efforts(_CODEX_GPT6_2_ASTRA, *_GPT6_2_EFFORTS),
    *_efforts(_CODEX_GPT6_2_SOL, *_GPT6_2_EFFORTS),
    *_efforts(_CODEX_GPT6_3_ASTRA, *_GPT6_2_EFFORTS),
    *_efforts(_SPARK, "xhigh"),
    *_efforts(_GPT5_6_SOL, "medium", "max"),
    *_efforts(_GPT6_ASTRA, "medium", "max"),
    *_efforts(_GPT6_SOL, "medium", "max"),
    *_efforts(_GPT6_LUNA, "medium", "max"),
    *_efforts(_GPT6_1_SOL, "medium", "max"),
    *_efforts(_GPT6_1_TERRA, "medium", "max"),
    *_efforts(_GPT6_2_ASTRA, *_GPT6_2_EFFORTS),
    *_efforts(_GPT6_2_SOL, *_GPT6_2_EFFORTS),
    *_efforts(_GPT6_3_ASTRA, *_GPT6_2_EFFORTS),
    *_messages_efforts(_FABLE_5_1, "max"),
    *_messages_efforts(_FABLE_5_2, "max"),
    *_messages_efforts(_OPUS, "max"),
    *_messages_efforts(_SONNET, "max"),
    *_messages_efforts(_HAIKU, "max"),
    _INKLING_2_SMALL,
    *_gemini_levels(_GEMINI_4_HYDROGEN, "xhigh"),
    *_gemini_levels(_GEMINI_4_NEON, "xhigh"),
    *_gemini_levels(_GEMINI_4_CARBON, "high"),
    *_gemini_levels(_GEMINI_4_HELIUM, *_GEMINI_4_HELIUM_LEVELS),
)


def _build_index(specs: Iterable[ModelSpec]) -> Mapping[Tuple[str, str], ModelSpec]:
    index = {}
    for spec in specs:
        if not isinstance(spec, ModelSpec):
            raise TypeError("catalog entries must be ModelSpec")
        for name in (spec.name, *spec.aliases):
            key = (spec.endpoint.api, name)
            if key in index:
                raise ValueError(
                    f"duplicate model selector in {spec.endpoint.api}: {name}"
                )
            index[key] = spec
    return MappingProxyType(index)


_MODEL_INDEX = _build_index(_MODEL_SPECS)


@dataclass(frozen=True)
class ModelBinding:
    """One resolved endpoint, including explicitly bound pass-through models.

    ``extra_sample_params`` (catalog map plus launch overlay) is the model's
    default for ``SampleParams.extra``, and ``sample_params`` (the catalog
    entry's) its default temperature and top_p. ``compaction`` is the
    catalog's compaction settings for it: its entry's ``compaction.*`` over
    the catalog's ``[compaction]``.
    """

    selector: Optional[str]
    endpoint: EndpointSpec
    spec: Optional[ModelSpec] = None
    extra_sample_params: Mapping = field(default_factory=dict)
    origin: str = "builtin"
    api_explicit: bool = True
    compaction: CompactionDefaults = field(default_factory=CompactionDefaults)

    def __post_init__(self):
        if not isinstance(self.endpoint, EndpointSpec):
            raise TypeError("binding endpoint must be EndpointSpec")
        if not isinstance(self.api_explicit, bool):
            raise TypeError("api_explicit must be a bool")
        if not isinstance(self.origin, str) or not self.origin:
            raise TypeError("binding origin must be a nonempty string")
        if self.selector is not None and not isinstance(self.selector, str):
            raise TypeError("selector must be a string or None")
        if self.spec is not None:
            if (not isinstance(self.spec, ModelSpec)
                    or self.spec.endpoint.api != self.api):
                raise ValueError("binding spec must match the selected API")
            if self.selector not in (self.spec.name, *self.spec.aliases):
                raise ValueError("binding selector does not select its spec")
        if not isinstance(self.compaction, CompactionDefaults):
            raise TypeError("binding compaction must be CompactionDefaults")
        object.__setattr__(self, "extra_sample_params", freeze_extra_sample_params(self.extra_sample_params, self.api))

    @property
    def api(self):
        return self.endpoint.api

    @property
    def limits(self):
        return ModelLimits() if self.spec is None else self.spec.limits

    @property
    def timeouts(self):
        return ModelTimeouts() if self.spec is None else self.spec.timeouts

    @property
    def sample_params(self):
        """The catalog entry's temperature and top_p; none for a pass-through model."""
        return SampleParamDefaults() if self.spec is None else self.spec.sample_params

    @property
    def supports_account_services(self):
        return self.endpoint.is_official_codex and self.endpoint.auth == "codex-oauth-login"

    @property
    def supports_login(self):
        return self.supports_account_services or (
            self.endpoint.is_official_gemini_oauth
            and self.endpoint.auth == "gemini-oauth-login"
        )

    @property
    def supports_remote_compaction(self):
        return self.endpoint.supports_remote_compaction

    def with_extra_sample_params(self, overlay=None):
        params = dict(self.extra_sample_params)
        if overlay is not None:
            params.update(freeze_extra_sample_params(overlay, self.api))
        return replace(self, extra_sample_params=params)

@dataclass(frozen=True)
class ModelCatalog:
    """Immutable registry. File loading belongs to model_catalog_config, not here.

    auto_models maps auto role names to their default catalog selectors (the
    user catalog's optional [auto] section); other frontends ignore it.
    compaction holds the [compaction] section's settings, which every model
    bound through the catalog takes under its own (``bind``). display holds
    the [display] section's, which the frontends read at launch, and afk the
    [afk] section's, which only the CLI reads, at launch.
    """

    specs: Tuple[ModelSpec, ...] = ()
    origins: Mapping = field(default_factory=dict, repr=False)
    auto_models: Mapping = field(default_factory=dict)
    compaction: CompactionDefaults = field(default_factory=CompactionDefaults)
    display: DisplayDefaults = field(default_factory=DisplayDefaults)
    afk: AfkDefaults = field(default_factory=AfkDefaults)
    services: Mapping = field(default_factory=dict)
    default_model: Optional[str] = None
    _index: Mapping = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        specs = tuple(self.specs)
        index = _build_index(specs)
        if not isinstance(self.origins, MappingABC) or any(
            not isinstance(value, str) or not value for value in self.origins.values()
        ):
            raise TypeError("catalog origins must be nonempty strings")
        if not isinstance(self.auto_models, MappingABC) or any(
            not isinstance(key, str) or not isinstance(value, str) or not value.strip()
            for key, value in self.auto_models.items()
        ):
            raise TypeError("catalog auto_models must map role names to model names")
        if not isinstance(self.compaction, CompactionDefaults):
            raise TypeError("catalog compaction must be CompactionDefaults")
        if not isinstance(self.display, DisplayDefaults):
            raise TypeError("catalog display must be DisplayDefaults")
        if not isinstance(self.afk, AfkDefaults):
            raise TypeError("catalog afk must be AfkDefaults")
        if not isinstance(self.services, MappingABC) or any(
            not isinstance(key, str) or not key.isidentifier() or key.startswith("_")
            or not isinstance(value, ModelSpec)
            for key, value in self.services.items()
        ):
            raise TypeError("catalog services must map service names to ModelSpec")
        if self.default_model is not None and (
            not isinstance(self.default_model, str) or not self.default_model.strip()
        ):
            raise TypeError("catalog default_model must be a nonblank string or None")
        if (self.compaction.mode is not None
                and "provider" in _compaction_grammar().compaction_methods(self.compaction.mode)):
            raise ValueError(f"[compaction] mode: {SECTION_PROVIDER_ERROR}")
        object.__setattr__(self, "specs", specs)
        object.__setattr__(self, "_index", index)
        object.__setattr__(self, "origins", MappingProxyType({
            (spec.endpoint.api, spec.name): self.origins.get(
                (spec.endpoint.api, spec.name), "python",
            )
            for spec in specs
        }))
        object.__setattr__(self, "auto_models", MappingProxyType(dict(self.auto_models)))
        object.__setattr__(self, "services", MappingProxyType(dict(self.services)))
        if self.default_model is not None:
            object.__setattr__(self, "default_model", self.default_model.strip())

    def get_model_spec(self, api, name):
        api = _normalize_profile(api)
        if name is None:
            return None
        if not isinstance(name, str):
            raise TypeError("model name must be a string or None")
        return self._index.get((api, name.strip()))

    def list_model_specs(self, api=None):
        if api is None:
            return self.specs
        api = _normalize_profile(api)
        return tuple(spec for spec in self.specs if spec.endpoint.api == api)

    def matches(self, name, *, canonical_only=False):
        if name is None:
            return ()
        if not isinstance(name, str):
            raise TypeError("model name must be a string or None")
        name = name.strip()
        return tuple(spec for spec in self.specs if name == spec.name or (
            not canonical_only and name in spec.aliases
        ))

    def bind(self, api=None, name=None, *, extra_sample_params=None,
             endpoint_url=None, endpoint_model=None, endpoint_auth=None,
             endpoint_auth_file=None,
             endpoint_prefix_caching=None, endpoint_prompt_caching=None,
             endpoint_error_retries=None,
             endpoint_rate_limit_error_retries=None, endpoint_timeout_error_retries=None,
             endpoint_refusal_error_retries=None, endpoint_auth_error_retries=None,
             endpoint_token_trace=None, endpoint_user_agent=None,
             endpoint_google_search=None):
        if name is not None:
            if not isinstance(name, str):
                raise TypeError("model name must be a string or None")
            name = name.strip() or None
        explicit = api is not None
        if api is None:
            matches = self.matches(name)
            if len(matches) > 1:
                raise ValueError("Ambiguous catalog model; select its API with --endpoint-api.")
            api = matches[0].endpoint.api if matches else "chat-completions"
        api = _normalize_profile(api)
        spec = self.get_model_spec(api, name)
        endpoint = (
            replace(_PROFILE_DEFAULT_ENDPOINTS[api], model=name)
            if spec is None else spec.endpoint
        )
        changes = {}
        if endpoint_url is not None:
            if endpoint_url != endpoint.url and endpoint.auth != "none" and endpoint_auth is None:
                raise ValueError("Changing a credentialed endpoint URL requires explicit --endpoint-auth.")
            changes["url"] = endpoint_url
        if endpoint_model is not None:
            changes["model"] = endpoint_model
        if endpoint_auth is not None:
            changes.update(auth=endpoint_auth, auth_file=None)
        if endpoint_auth_file is not None:
            if isinstance(endpoint_auth_file, os.PathLike):
                endpoint_auth_file = os.fspath(endpoint_auth_file)
            if not isinstance(endpoint_auth_file, str) or not endpoint_auth_file.strip() or "\x00" in endpoint_auth_file:
                raise ValueError("endpoint_auth_file requires a nonempty path string")
            effective_auth = normalize_endpoint_auth(changes.get("auth", endpoint.auth))
            if effective_auth not in LOGIN_AUTH_METHODS:
                raise ValueError(
                    "endpoint_auth_file requires codex-oauth-login or gemini-oauth-login"
                )
            changes["auth_file"] = endpoint_auth_file
        if endpoint_prompt_caching is not None:
            warnings.warn(
                "endpoint_prompt_caching is deprecated; use endpoint_prefix_caching.",
                FutureWarning,
                stacklevel=2,
            )
            if endpoint_prefix_caching is not None and endpoint_prefix_caching != endpoint_prompt_caching:
                raise ValueError("Conflicting endpoint_prefix_caching and endpoint_prompt_caching.")
            if endpoint_prefix_caching is None:
                endpoint_prefix_caching = endpoint_prompt_caching
        if endpoint_prefix_caching is not None:
            changes["prefix_caching"] = validate_prefix_caching(
                endpoint_prefix_caching, api=endpoint.api, name="--endpoint-prefix-caching",
            )
        for field_name, value in zip(ERROR_RETRY_FIELDS, (
                endpoint_error_retries, endpoint_rate_limit_error_retries,
                endpoint_timeout_error_retries, endpoint_refusal_error_retries,
                endpoint_auth_error_retries)):
            if value is None:
                continue
            option = "--endpoint-" + field_name.replace("_", "-")
            if field_name == "rate_limit_error_retries" and endpoint.api == "claude-relay":
                raise ValueError(f"{option} does not apply to --endpoint-api claude-relay")
            changes[field_name] = validate_error_retries(value, option)
        if endpoint_token_trace is not None:
            if endpoint.api != "chat-completions":
                raise ValueError("--endpoint-token-trace requires --endpoint-api chat-completions")
            changes["token_trace"] = validate_token_trace(
                endpoint_token_trace, "--endpoint-token-trace")
        if endpoint_user_agent is not None:
            if endpoint.api == "claude-relay":
                raise ValueError("--endpoint-user-agent does not apply to --endpoint-api "
                                 "claude-relay")
            changes["user_agent"] = validate_user_agent(
                endpoint_user_agent, "--endpoint-user-agent")
        if endpoint_google_search is not None:
            if not isinstance(endpoint_google_search, bool):
                raise ValueError("--endpoint-google-search must be True or False")
            if endpoint.api != "gemini-interactions":
                raise ValueError("--endpoint-google-search requires --endpoint-api gemini-interactions")
            changes["google_search"] = endpoint_google_search
        endpoint = replace(endpoint, **changes)
        binding = ModelBinding(
            name, endpoint, spec,
            {} if spec is None else spec.extra_sample_params,
            "builtin" if spec is None else self.origins[(spec.endpoint.api, spec.name)],
            explicit,
            compaction=self.compaction if spec is None else spec.compaction.over(self.compaction),
        )
        return binding.with_extra_sample_params(extra_sample_params)


BUILTIN_MODEL_CATALOG = ModelCatalog(
    _MODEL_SPECS,
    {(spec.endpoint.api, spec.name): "builtin" for spec in _MODEL_SPECS},
)


def binding_from_namespace(args, catalog=None):
    """Prepared bindings are authoritative; raw args cannot reconfigure them."""
    existing = getattr(args, "model_binding", None)
    if isinstance(existing, ModelBinding):
        return existing
    if existing is not None:
        raise TypeError("model_binding must be ModelBinding or None")
    if catalog is None and getattr(args, "model_catalog", None) is not None:
        raise ValueError("Load and bind the explicit model catalog before resolving model configuration.")
    catalog = BUILTIN_MODEL_CATALOG if catalog is None else catalog
    auth = getattr(args, "endpoint_auth", None)
    supplied = getattr(args, "api_key", None) is not None
    inferred_supplied = supplied and auth is None
    if supplied:
        if auth is not None and auth != "supplied":
            raise ValueError("A supplied API key requires endpoint-auth supplied.")
        auth = "supplied"
    binding = catalog.bind(
        getattr(args, "model_api", None), getattr(args, "model", None),
        endpoint_url=getattr(args, "endpoint_url", None),
        endpoint_model=getattr(args, "endpoint_model", None),
        endpoint_auth=auth,
        endpoint_prefix_caching=(
            getattr(args, "endpoint_prefix_caching", None)
            if getattr(args, "endpoint_prefix_caching", None) is not None
            else getattr(args, "endpoint_prompt_caching", None)
        ),
        **{f"endpoint_{name}": getattr(args, f"endpoint_{name}", None)
           for name in ERROR_RETRY_FIELDS},
        endpoint_token_trace=getattr(args, "endpoint_token_trace", None),
        endpoint_user_agent=getattr(args, "endpoint_user_agent", None),
        endpoint_google_search=getattr(args, "endpoint_google_search", None),
        extra_sample_params=getattr(args, "extra_sample_params", None),
    )
    if inferred_supplied and binding.api == "codex" and (
        binding.spec is None or binding.spec.endpoint.auth == "codex-oauth-login"
    ):
        raise ValueError(
            "--endpoint-api-key is not used with Codex login; select "
            "--endpoint-auth supplied explicitly."
        )
    if (
        inferred_supplied
        and binding.spec is not None
        and binding.spec.endpoint.auth == "gemini-oauth-login"
    ):
        raise ValueError(
            "--endpoint-api-key is not used with Gemini OAuth login; select "
            "--endpoint-auth supplied explicitly."
        )
    return binding


def get_model_spec(profile: str, name: Optional[str]) -> Optional[ModelSpec]:
    """Look up an exact, case-sensitive selector; unknown models return None.

    Outer whitespace is stripped at the selector boundary. Generic Responses
    (``responses``) and Chat Completions do not inherit Codex presets.
    """
    profile = _normalize_profile(profile)
    if name is None:
        return None
    if not isinstance(name, str):
        raise TypeError("model name must be a string or None")
    return _MODEL_INDEX.get((profile, name.strip()))


def list_model_specs(profile: Optional[str] = None) -> Tuple[ModelSpec, ...]:
    """List canonical presets in declaration order; aliases do not duplicate entries."""
    if profile is None:
        return _MODEL_SPECS
    profile = _normalize_profile(profile)
    return tuple(spec for spec in _MODEL_SPECS if spec.endpoint.api == profile)


__all__ = [
    "ANTHROPIC_MESSAGES_API_URL",
    "CODEX_RESPONSES_API_URL",
    "GEMINI_INTERACTIONS_API_URL",
    "GEMINI_LEGACY_API_URL",
    "META_RESPONSES_API_URL",
    "OPENAI_RESPONSES_API_URL",
    "TINKER_CHAT_COMPLETIONS_API_URL",
    "AFK_FIELDS",
    "AfkDefaults",
    "COMPACTION_DEFAULT_FIELDS",
    "CompactionDefaults",
    "DEFAULT_DISPLAY_ASSISTANT",
    "DISPLAY_ASSISTANT_VALUES",
    "DISPLAY_FIELDS",
    "DisplayDefaults",
    "LOGIN_AUTH_METHODS",
    "ModelLimits",
    "ModelCatalog",
    "ModelBinding",
    "ModelTimeouts",
    "BUILTIN_MODEL_CATALOG",
    "EndpointSpec",
    "ModelSpec",
    "MESSAGES_PREFIX_CACHING_VALUES",
    "OPENAI_PREFIX_CACHING_VALUES",
    "PREFIX_CACHING_APIS",
    "PREFIX_CACHING_VALUES",
    "PROMPT_CACHING_VALUES",
    "default_prefix_caching_for_api",
    "prefix_caching_values_for_api",
    "validate_prefix_caching",
    "ResponsesDefaults",
    "SAMPLE_PARAM_DEFAULT_FIELDS",
    "SampleParamDefaults",
    "canonical_profile",
    "get_model_spec",
    "list_model_specs",
    "normalize_endpoint_auth",
]
