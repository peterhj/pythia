"""Shared argument defaults and provider construction for interaction frontends."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Optional
from typing import Union
import warnings

from ._http import USER_AGENT
from ._prompt import add_prompt_arguments
from ._request_gate import cancellable_urlopen
from .chat_completions import ChatCompletionsEndpoint
from .chat_completions import ChatCompletionsModel
from .compaction import compaction_methods
from .compaction import normalize_compaction_mode
from .compaction import DEFAULT_KEEP_RECENT_TOKENS
from .messages import MessagesEndpoint
from .messages import MessagesModel
from .messages import MessagesPrefixCaching
from .messages import MessagesServerCompaction
from .messages import MESSAGES_MIN_COMPACTION_TRIGGER_TOKENS
from .model import Model
from .model import ModelConfigurationError
from .model import _load_api_key_file
from .model_catalog import AFK_FIELDS
from .model_catalog import ModelBinding
from .model_catalog import list_model_specs
from .model_catalog import binding_from_namespace
from .model_catalog import COMPACTION_DEFAULT_FIELDS
from .model_catalog import DEFAULT_ERROR_RETRIES
from .model_catalog import ERROR_RETRIES_UNBOUNDED
from .model_catalog import ERROR_RETRY_FIELDS
from .model_catalog import DISPLAY_ASSISTANT_VALUES
from .model_catalog import DISPLAY_FIELDS
from .model_catalog import LOGIN_AUTH_METHODS
from .model_catalog import MODEL_TIMEOUT_FIELDS
from .model_catalog import PREFIX_CACHING_VALUES
from .model_catalog import SAMPLE_PARAM_DEFAULT_FIELDS
from .model_catalog import TOKEN_TRACE_LEVELS
from .model_catalog import USER_AGENT_EXPECTED, validate_user_agent
from .model_catalog import parse_json_value, freeze_extra_sample_params, thaw_json
from .codex_auth import CodexAuth, _resolve_auth_file
from .gemini_oauth_login import resolve_auth_file as _resolve_gemini_auth_file
from .model_catalog_config import load_model_catalog
from .responses import CodexResponsesModel
from .responses import ResponsesModel
from .runtime_config import RENAMED_CONFIG_KEYS
from .runtime_config import resolve_request_timeout_seconds
from .timeouts import DEFAULT_CLAUDE_RELAY_GENERATION_TIMEOUT_SECONDS
from .timeouts import DEFAULT_CLAUDE_RELAY_IDLE_TIMEOUT_SECONDS
from .timeouts import DEFAULT_CLAUDE_RELAY_PARKED_TIMEOUT_SECONDS
from .timeouts import DEFAULT_CLAUDE_RELAY_STARTUP_TIMEOUT_SECONDS
from .timeouts import DEFAULT_CLAUDE_RELAY_STOP_TIMEOUT_SECONDS
from .timeouts import DEFAULT_REQUEST_TIMEOUT_SECONDS

# The APIs that the frontends build models for, by canonical profile name.
FRONTEND_APIS = (
    "chat-completions", "messages", "codex", "responses", "claude-relay",
    "gemini-interactions", "gemini-legacy",
)
# What --endpoint-api accepts: those, and "gemini", which names
# gemini-interactions (model_catalog._PROFILE_ALIASES).
ENDPOINT_API_CHOICES = (*FRONTEND_APIS, "gemini")


DEFAULT_SAVE_PATH = Path("interaction.jsonl")
# The CLI's --save names a save prefix (see _cli_save): interaction.jsonl and
# interaction._private/.
DEFAULT_SAVE_PREFIX = Path("interaction")
_CLAUDE_RELAY_TIMEOUT_DEFAULTS = {
    "generation": DEFAULT_CLAUDE_RELAY_GENERATION_TIMEOUT_SECONDS,
    "parked": DEFAULT_CLAUDE_RELAY_PARKED_TIMEOUT_SECONDS,
    "startup": DEFAULT_CLAUDE_RELAY_STARTUP_TIMEOUT_SECONDS,
    "stop": DEFAULT_CLAUDE_RELAY_STOP_TIMEOUT_SECONDS,
    "idle": DEFAULT_CLAUDE_RELAY_IDLE_TIMEOUT_SECONDS,
}

# Invocation-only, never restored from conversation/auto config snapshots.
CLAUDE_RELAY_FIELDS = (
    "claude_relay_launcher", "claude_relay_socket", "claude_relay_server_uid",
    "claude_relay_cli_version", "claude_relay_tool_id_pointer",
    "claude_relay_generation_timeout", "claude_relay_parked_timeout",
    "claude_relay_startup_timeout", "claude_relay_stop_timeout",
    "claude_relay_idle_timeout",
)
# Likewise; auto gives them to roles whose API supports the chosen policy.
PREFIX_CACHING_FIELDS = ("endpoint_prefix_caching",)
MESSAGES_FIELDS = PREFIX_CACHING_FIELDS
# Likewise; auto gives them to its HTTP roles, all but Claude Relay.
HTTP_FIELDS = ("endpoint_rate_limit_error_retries", "endpoint_user_agent")
# Likewise; auto gives them to every role.
ERROR_RETRY_OPTION_FIELDS = tuple("endpoint_" + name for name in ERROR_RETRY_FIELDS
                                  if name != "rate_limit_error_retries")
# Likewise; auto gives them to its Chat Completions roles.
CHAT_COMPLETIONS_FIELDS = ("endpoint_token_trace",)
# Likewise; auto gives them to its Gemini Interactions roles.
GEMINI_INTERACTIONS_FIELDS = ("endpoint_google_search",)


def google_search_warning(*, local_tools: bool) -> str:
    """Startup warning when Gemini Interactions Google Search grounding is enabled."""
    if local_tools:
        return (
            "Warning: Gemini Google Search grounding is enabled. Untrusted web "
            "results can steer a model that runs unsandboxed local tools, search "
            "queries leave the host, and searches are billed per query (retries "
            "re-run searches)."
        )
    return (
        "Warning: Gemini Google Search grounding is enabled. Search queries leave "
        "the host, and searches are billed per query (retries re-run searches)."
    )


def _user_agent_argument(text: str):
    """An ``--endpoint-user-agent`` value: the header's whole value."""
    try:
        return validate_user_agent(text, "--endpoint-user-agent")
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be {USER_AGENT_EXPECTED}") from None


def _error_retries_argument(text: str):
    """An ``--endpoint-*error-retries`` count: a nonnegative integer, or
    ``unbounded``."""
    if text == ERROR_RETRIES_UNBOUNDED:
        return text
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(
            f"must be a nonnegative integer or {ERROR_RETRIES_UNBOUNDED}")
    return value


def relay_endpoint(args, binding):
    from .claude_relay import ClaudeRelayEndpoint
    def value(name, env=None, default=None):
        supplied = getattr(args, "claude_relay_" + name, None)
        return supplied if supplied is not None else os.environ.get(env, default) if env else default
    raw_uid = value("server_uid", "CLAUDE_RELAY_SERVER_UID")
    try:
        uid = int(raw_uid) if raw_uid is not None and not isinstance(raw_uid, bool) else None
    except (ValueError, TypeError):
        raise ValueError("Claude Relay expected server UID must be an integer") from None
    if getattr(args, "max_output_tokens", None) is not None or getattr(args, "compaction_pi_max_output_tokens", None) is not None:
        # TODO(claude-relay output-budgets): remove this guard only alongside the
        # verified _sampling/runtime mapping and relay/wrapper capability checks.
        raise ValueError("Claude Relay does not yet support explicit output-token budgets")
    if getattr(args, "timeouts_request_seconds", None) is not None:
        raise ValueError("Use --claude-relay-generation-timeout or the model catalog's "
                         "timeouts.generation_seconds; HTTP request timeouts do not apply")

    def deadline(name):
        # Launch option, then the bound model's catalog value, then the default.
        configured = getattr(binding.timeouts, f"{name}_seconds")
        return value(f"{name}_timeout", default=(
            _CLAUDE_RELAY_TIMEOUT_DEFAULTS[name] if configured is None else configured))

    return ClaudeRelayEndpoint(
        model=binding.endpoint.model,
        launcher=value("launcher", "CLAUDE_RELAY_LAUNCHER"),
        socket_path=value("socket", "CLAUDE_RELAY_SOCKET"), server_uid=uid,
        expected_version=value("cli_version", "CLAUDE_RELAY_CLI_VERSION"),
        tool_id_pointer=value("tool_id_pointer", default="/params/_meta/claudecode~1toolUseId"),
        generation_timeout_seconds=deadline("generation"),
        parked_timeout_seconds=deadline("parked"),
        startup_timeout_seconds=deadline("startup"),
        stop_timeout_seconds=deadline("stop"),
        idle_timeout_seconds=deadline("idle"), binding=binding,
    )


def compaction_mode_argument(value: str) -> str:
    """``--compaction-mode``: a compaction sequence, such as ``coldstart,pi:2``."""
    try:
        return normalize_compaction_mode(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


COMPACTION_MODE_HELP = (
    "compaction methods to try in order, each with its attempts (1 when "
    "omitted), such as coldstart,warmpi:2. pi summarizes older context on "
    "the host and keeps recent items verbatim; warmpi makes pi's checkpoint "
    "from the conversation's own request, which reads its prompt cache; "
    "provider uses Codex remote compaction or Anthropic server-side "
    "compaction (on Messages only first); coldstart makes no model request "
    "and points the model to the saved log, and fails when the save doesn't "
    "hold the context. legacydefault is the route's own method, the default "
    "until October 2026: provider on the official ChatGPT/Codex route, pi "
    "elsewhere"
)


def _boolean_argument(value: str) -> bool:
    if not isinstance(value, str):
        raise argparse.ArgumentTypeError("expected True or False")
    normalized = value.casefold()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise argparse.ArgumentTypeError("expected True or False")


def _option(key: str) -> str:
    return "--" + key.replace("_", "-")


class _RenamedOption(argparse.Action):
    """A renamed option's old name: it sets the new option, with a warning."""

    def __init__(self, option_strings, dest, *, new_option, **kwargs):
        super().__init__(option_strings, dest, **kwargs)
        self.new_option = new_option

    def __call__(self, parser, namespace, values, option_string=None):
        # FutureWarning, not DeprecationWarning: Python shows it by default.
        warnings.warn(f"{option_string} is deprecated; use {self.new_option}.",
                      FutureWarning)
        setattr(namespace, self.dest, values)


def add_renamed_options(parser: argparse.ArgumentParser) -> None:
    """Add the old names of renamed options (RENAMED_CONFIG_KEYS), hidden.

    Each sets its new option's destination, with a FutureWarning that names
    the new option. Each takes what its new option takes: decimal seconds for
    --request-timeout-seconds, a count or unbounded for
    --endpoint-rate-limit-retries, an integer for the others. They set no
    default, so the new option's default stands.
    """
    for old, new in RENAMED_CONFIG_KEYS.items():
        seconds = new.endswith("_seconds")
        retries = new.endswith("_error_retries")
        prefix_caching = new == "endpoint_prefix_caching"
        if prefix_caching:
            parser.add_argument(
                _option(old), action=_RenamedOption, new_option=_option(new), dest=new,
                choices=PREFIX_CACHING_VALUES, default=argparse.SUPPRESS,
                help=argparse.SUPPRESS,
            )
            continue
        parser.add_argument(
            _option(old), action=_RenamedOption, new_option=_option(new), dest=new,
            type=float if seconds else _error_retries_argument if retries else int,
            default=argparse.SUPPRESS,
            metavar="SECONDS" if seconds else "N|unbounded" if retries else "N",
            help=argparse.SUPPRESS,
        )


def _save_path_argument(value: str) -> Path:
    # Validate before Path("") can turn an empty argument into the current dir.
    if not value.strip() or "\x00" in value or value == "-":
        raise argparse.ArgumentTypeError(
            "expected a non-empty file path (--save does not support stdin/stdout)"
        )
    return Path(value)


def resolve_save_path(path: Path) -> Path:
    """Anchor a frontend's log to its launch directory without resolving links."""
    selected = path.expanduser().absolute()
    if selected.exists() and not selected.is_file():
        raise ValueError(f"save destination must be a regular file: {selected}")
    if not selected.parent.is_dir():
        raise ValueError(f"save parent must be an existing directory: {selected.parent}")
    return selected


def initial_model_name(model: Optional[Model]) -> Optional[str]:
    """Return the configured model name when exposed by an adapter."""
    name = getattr(getattr(model, "endpoint", None), "model", None)
    return name if isinstance(name, str) and name.strip() else None


def supports_account_services(args: argparse.Namespace) -> bool:
    """Only the official ChatGPT endpoint supports initial login/quota tools."""
    if not getattr(args, "model", None):
        return False
    return binding_from_namespace(args).supports_account_services


def supports_login(args: argparse.Namespace) -> bool:
    """Official Codex or Gemini OAuth routes support interactive /login."""
    if not getattr(args, "model", None):
        return False
    return binding_from_namespace(args).supports_login


_EXPLICIT_MODEL_ATTRS = (
    "model",
    "model_api",
    "endpoint_url",
    "endpoint_model",
    "endpoint_auth",
    "api_key",
)


def _has_explicit_model_selection(args) -> bool:
    return any(getattr(args, name, None) is not None for name in _EXPLICIT_MODEL_ATTRS)


def prepare_namespace(args, catalog=None, *, use_default_model: bool = False):
    """Resolve without changing raw launch/saved input or rereading a catalog."""
    api = getattr(args, "model_api", None)
    if api is not None and api not in ENDPOINT_API_CHOICES:
        raise ValueError(f"unsupported model API: {api!r}")
    bind_args = args
    if (
        use_default_model
        and getattr(args, "model_binding", None) is None
        and catalog is not None
        and catalog.default_model is not None
        and not _has_explicit_model_selection(args)
    ):
        raw = vars(args).copy()
        raw["model"] = catalog.default_model
        bind_args = argparse.Namespace(**raw)
    binding = binding_from_namespace(bind_args, catalog)
    endpoint = binding.endpoint
    if (endpoint.auth == "codex-oauth-login" and not endpoint.is_official_codex
            and not binding.api_explicit):
        raise ValueError(
            "A custom Codex destination requires explicit --endpoint-api codex; "
            "use --endpoint-api chat-completions for a local chat model."
        )
    if binding.api not in FRONTEND_APIS:
        raise ValueError(f"The frontend does not support the {binding.api} API.")
    if not getattr(args, "_endpoint_prepared", False):
        if getattr(args, "codex_home", None) is not None or getattr(args, "codex_auth_file", None) is not None:
            if endpoint.auth not in LOGIN_AUTH_METHODS:
                raise ValueError(
                    "Endpoint auth paths require endpoint-auth codex-oauth-login or gemini-oauth-login."
                )
    if endpoint.auth == "codex-oauth-login" and endpoint.auth_file is None:
        endpoint = replace(endpoint, auth_file=str(_resolve_auth_file(
            codex_home=getattr(args, "codex_home", None), auth_file=getattr(args, "codex_auth_file", None),
        ).resolve()))
        binding = replace(binding, endpoint=endpoint)
    elif endpoint.auth == "gemini-oauth-login" and endpoint.auth_file is None:
        endpoint = replace(endpoint, auth_file=str(_resolve_gemini_auth_file(
            auth_home=getattr(args, "codex_home", None), auth_file=getattr(args, "codex_auth_file", None),
        ).resolve()))
        binding = replace(binding, endpoint=endpoint)
    values = vars(args).copy()
    values.update(model_api=binding.api, model_binding=binding, _endpoint_prepared=True,
                  model=binding.selector if binding.selector is not None else endpoint.model)
    if catalog is not None:
        # The catalog's [display] value: how a config resolves display_assistant
        # when no option sets it, and what /config's null restores.
        values["catalog_display_assistant"] = catalog.display.assistant
    return argparse.Namespace(**values)


def frontend_catalog(args):
    return load_model_catalog(
        getattr(args, "model_catalog", None),
        enabled=not getattr(args, "no_user_model_catalog", False),
    )


def render_model_catalog(catalog):
    lines = []
    for spec in catalog.specs:
        aliases = f" (aliases: {', '.join(spec.aliases)})" if spec.aliases else ""
        origin = catalog.origins[(spec.endpoint.api, spec.name)]
        settings = "".join(f", {setting}" for setting in (
            *_request_settings(spec), *_sample_param_settings(spec), *_timeout_settings(spec),
            *(f"compaction.{name}={value}" for name, value in _compaction_settings(spec.compaction))))
        caching = ("" if spec.endpoint.prefix_caching is None
                   else f", prefix_caching={spec.endpoint.prefix_caching}")
        for name in ERROR_RETRY_FIELDS:
            if getattr(spec.endpoint, name) is not None:
                caching += f", {name}={getattr(spec.endpoint, name)}"
        if spec.endpoint.token_trace is not None:
            caching += f", token_trace={spec.endpoint.token_trace}"
        if spec.endpoint.user_agent is not None:
            # Quoted, as the value may hold commas and spaces.
            caching += f", user_agent={json.dumps(spec.endpoint.user_agent)}"
        if spec.endpoint.google_search is not None:
            caching += f", google_search={str(spec.endpoint.google_search).lower()}"
        lines.append(f"{spec.name}{aliases}: api={spec.endpoint.api}, model={spec.endpoint.model}, "
                     f"url={spec.endpoint.url}, auth={spec.endpoint.auth}{caching}, "
                     f"source={origin}{settings}")
    if catalog.default_model is not None:
        lines.append(f"[defaults] model = {catalog.default_model}")
    if catalog.auto_models:
        lines.append("[auto] " + ", ".join(
            f"{role}.model = {name}" for role, name in catalog.auto_models.items()))
    compaction = _compaction_settings(catalog.compaction)
    if compaction:
        lines.append("[compaction] " + ", ".join(f"{name} = {value}" for name, value in compaction))
    display = [(name, getattr(catalog.display, name)) for name in DISPLAY_FIELDS
               if getattr(catalog.display, name) is not None]
    if display:
        lines.append("[display] " + ", ".join(f"{name} = {value}" for name, value in display))
    afk = [(name, getattr(catalog.afk, name)) for name in AFK_FIELDS
           if getattr(catalog.afk, name) is not None]
    if afk:
        lines.append("[afk] " + ", ".join(f"{name} = {_afk_setting(value)}" for name, value in afk))
    return "\n".join(lines)


def _afk_setting(value) -> str:
    """An [afk] value as the catalog writes it: a number, rules as
    parse_afk_rules reads them, or a message as a JSON string."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, tuple):
        rules = ", ".join(str(rule) for rule in value)
        return rules if len(value) == 1 else json.dumps(rules)  # its commas aren't the line's
    return str(value)


def _compaction_settings(defaults) -> list:
    """A catalog's set compaction values, as (name, value), in the catalog's names."""
    return [(name, getattr(defaults, name)) for name in COMPACTION_DEFAULT_FIELDS
            if getattr(defaults, name) is not None]


def _extra_sample_params_argument(text):
    try:
        value = parse_json_value(text)
        return None if value is None else thaw_json(freeze_extra_sample_params(value))
    except ValueError:
        raise argparse.ArgumentTypeError("expected a JSON object of extra sample params or null") from None


def add_catalog_arguments(parser, *, suppress_extra_sample_params=False):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model-catalog", type=Path,
                       help="INI user catalog (default: ~/.pythia/model-catalog.ini)")
    group.add_argument("--no-user-model-catalog", action="store_true", help="use only the built-in model catalog")
    parser.add_argument("--list-models", action="store_true", help="list the selected catalog without loading credentials")
    parser.add_argument(
        "--debug-save-model-binding",
        action="store_true",
        help=(
            "write an opt-in resolved model-binding snapshot next to the save; "
            "may include endpoint and request configuration"
        ),
    )
    parser.add_argument(
        "--debug-raw-tool-call-ids",
        action="store_true",
        help=(
            "show raw provider/internal tool call IDs instead of monotonic #1, #2, ... "
            "in display output"
        ),
    )
    parser.add_argument("--extra-sample-params", type=_extra_sample_params_argument,
                        default=argparse.SUPPRESS if suppress_extra_sample_params else None,
                        help=("JSON object of model-specific request-body extensions, "
                              "overlaid on the catalog's extra_sample_params; launch-only"))


def add_endpoint_arguments(parser, *, auto=False):
    default = argparse.SUPPRESS if auto else None
    parser.add_argument("--endpoint-api", dest="model_api",
                        choices=ENDPOINT_API_CHOICES,
                        default=default, help=("endpoint API (gemini is gemini-interactions); "
                                               "omitted infers a unique catalog selection"))
    parser.add_argument("--endpoint-url", default=default, help="complete model POST URL")
    parser.add_argument("--endpoint-model", default=default, help="wire model ID (not a catalog selector)")
    parser.add_argument(
        "--endpoint-auth", default=default,
        help="none, env:NAME, codex-oauth-login (or codex-login), gemini-oauth-login, supplied, or runtime (claude-relay)",
    )
    parser.add_argument("--claude-relay-launcher", default=argparse.SUPPRESS, help="absolute standalone relay client path; launch-only")
    parser.add_argument("--claude-relay-socket", default=argparse.SUPPRESS, help="broker UNIX socket; launch-only")
    parser.add_argument("--claude-relay-server-uid", type=int, default=argparse.SUPPRESS, help="expected non-root broker UID")
    parser.add_argument("--claude-relay-cli-version", default=argparse.SUPPRESS, help="required pinned native version (not live-verified by Pythia)")
    parser.add_argument("--claude-relay-tool-id-pointer", default=argparse.SUPPRESS,
                        help="JSON pointer into MCP params._meta; default /params/_meta/claudecode~1toolUseId")
    for name, fallback in _CLAUDE_RELAY_TIMEOUT_DEFAULTS.items():
        what = (f"Claude Relay {name} deadline in seconds" if name != "idle" else
                "seconds a Claude Relay process waits for the next turn after a final answer, "
                "counted from the start of the answer's request; 0 keeps none")
        parser.add_argument(f"--claude-relay-{name}-timeout", type=float, default=argparse.SUPPRESS,
                            help=(f"{what} (default: the model catalog's timeouts.{name}_seconds, "
                                  f"else {fallback:g}); launch-only"))
    parser.add_argument(
        "--endpoint-prefix-caching", choices=PREFIX_CACHING_VALUES, default=argparse.SUPPRESS,
        help=("Prefix caching policy: on Messages, 5m (default), 1h, or none (omits "
              "cache_control); on Responses and Codex, auto (default; sends explicit "
              "Init.prefix_id as prompt_cache_key) or none (omits prompt_cache_key); "
              "on Chat Completions, none (default) or auto"
              + ("" if auto else "; the CLI's /config endpoint_prefix_caching changes it later")
              + " (default: the model catalog's endpoint.prefix_caching, else API default)"))
    parser.add_argument(
        "--endpoint-error-retries", type=_error_retries_argument,
        default=argparse.SUPPRESS, metavar="N|unbounded",
        help=("how many times a turn samples again after a failed sample, by itself, "
              "waiting 2, 2, 5, 10, 20, then 30 seconds each time; each try is one request, "
              "as a turn's requests get no HTTP retries of their own. It counts each class "
              "of error apart (rate limits, transient errors, timeouts, invalid and empty "
              "responses, refusals, auth and other errors); the four options below set "
              "their class instead. 0 turns it off, and unbounded retries until a sample "
              "succeeds or the turn is stopped (/cancel in the CLI and auto)"
              + ("" if auto else "; the CLI's /config endpoint_error_retries changes it "
                 "later")
              + f" (default: the model catalog's endpoint.error_retries, else "
                f"{DEFAULT_ERROR_RETRIES})"))
    for name, what, relay in (
            ("rate_limit", "a rate limit or an exhausted quota (HTTP 429)", False),
            ("timeout", "a timeout", True),
            ("refusal", "a refusal", True),
            ("auth", "an authentication failure (HTTP 401)", True)):
        option = f"endpoint-{name.replace('_', '-')}-error-retries"
        parser.add_argument(
            "--" + option, type=_error_retries_argument,
            default=argparse.SUPPRESS, metavar="N|unbounded",
            help=(f"how many times a turn samples again after {what}, as "
                  "--endpoint-error-retries does"
                  + ("" if relay else "; not for Claude Relay, whose native CLI retries "
                     "its own")
                  + ("" if auto else f"; the CLI's /config {option.replace('-', '_')} "
                     "changes it later")
                  + f" (default: the model catalog's endpoint.{name}_error_retries, else "
                    "--endpoint-error-retries)"))
    parser.add_argument(
        "--endpoint-token-trace", choices=TOKEN_TRACE_LEVELS, default=argparse.SUPPRESS,
        help=("Chat Completions token traces from a vLLM server, saved with each sample: "
              "token_ids, the prompt's and the sample's token IDs, sending the previous ones "
              "back so that the server reads the model's own tokens; sample_log_probs, the "
              "sampled tokens' log probs too; prefix_log_probs, the prompt's too (without the "
              "fork's patch 0057 the server then prefills every prompt whole); or none"
              + ("" if auto else "; the CLI's /config endpoint_token_trace changes it later")
              + " (default: the model catalog's endpoint.token_trace, else none)"))
    parser.add_argument(
        "--endpoint-user-agent", type=_user_agent_argument, default=argparse.SUPPRESS,
        metavar="TEXT",
        help=(("the User-Agent header's whole value, for every role's requests; Claude "
               "Relay roles, whose native CLI sends its own, ignore it" if auto else
               "the User-Agent header's whole value, for the model's requests; not for "
               "Claude Relay, whose native CLI sends its own")
              + f"; launch-only (default: the model catalog's endpoint.user_agent, else "
                f"{USER_AGENT})"))
    parser.add_argument(
        "--endpoint-google-search",
        nargs="?",
        const=True,
        type=_boolean_argument,
        default=argparse.SUPPRESS,
        metavar="{False,True}",
        help=("Gemini Interactions API-side Google Search grounding; bare flag means True; "
              "untrusted web results and per-query billing apply; launch-only "
              "(default: the model catalog's endpoint.google_search, else False)"))
    if not auto:
        parser.add_argument("--endpoint-api-key", dest="api_key", default=None,
                            help="supplied credential; prefer an env:NAME reference")
    parser.add_argument("--endpoint-auth-home", dest="codex_home", default=default)
    parser.add_argument("--endpoint-auth-file", dest="codex_auth_file", default=default)


def _endpoint_api_key(args, binding):
    endpoint = binding.endpoint
    if endpoint.auth == "none":
        return None
    if endpoint.auth == "supplied":
        value = args.api_key
    elif endpoint.environment_variable is not None:
        value = os.environ.get(endpoint.environment_variable)
    else:
        raise ValueError("This endpoint requires its OAuth credential manager.")
    if value is None or not isinstance(value, str) or not value.strip():
        raise ValueError("Required endpoint credential is unavailable.")
    return value


def _binding_api_key(
    binding: ModelBinding,
    *,
    api_key: Optional[str],
    api_key_file: Optional[Union[str, Path]],
) -> Optional[str]:
    if api_key is not None and api_key_file is not None:
        raise ModelConfigurationError("pass at most one of api_key and api_key_file")
    auth = binding.endpoint.auth
    if auth == "none":
        if api_key is not None or api_key_file is not None:
            raise ModelConfigurationError(
                "Credentials cannot be passed with endpoint auth 'none'"
            )
        return None
    if auth == "supplied":
        if api_key is not None:
            return api_key
        if api_key_file is not None:
            return _load_api_key_file(api_key_file)
        raise ModelConfigurationError(
            "This endpoint uses supplied auth; pass api_key or api_key_file"
        )
    if api_key is not None or api_key_file is not None:
        raise ModelConfigurationError(
            "api_key and api_key_file require endpoint auth 'supplied'"
        )
    var = binding.endpoint.environment_variable
    if var is not None:
        value = os.environ.get(var)
        if value is None or not value.strip():
            raise ModelConfigurationError(
                f"{var} is required for this {binding.api} model"
            )
        return value.strip()
    return None


def model_from_binding(
    binding: ModelBinding,
    *,
    api_key: Optional[str] = None,
    api_key_file: Optional[Union[str, Path]] = None,
    stream: Optional[bool] = None,
    request_timeout_seconds: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
    opener: Optional[Callable[..., Any]] = None,
    auth_opener: Optional[Callable[..., Any]] = None,
    retry_sleep: Optional[Callable[[float], None]] = None,
) -> Model:
    """Construct an HTTP interaction ``Model`` uniformly from a ``ModelBinding``."""
    if not isinstance(binding, ModelBinding):
        raise TypeError("binding must be ModelBinding")
    if stream is not None and not isinstance(stream, bool):
        raise TypeError("stream must be a bool or None")
    if api_key is not None and api_key_file is not None:
        raise ModelConfigurationError("pass at most one of api_key and api_key_file")
    timeout = resolve_request_timeout_seconds(binding, request_timeout_seconds)
    api = binding.api
    if api == "responses":
        return ResponsesModel(
            binding=binding,
            api_key=api_key,
            api_key_file=api_key_file,
            stream=False if stream is None else stream,
            request_timeout_seconds=timeout,
            opener=opener,
            retry_sleep=retry_sleep,
        )
    if api == "codex":
        if stream is False:
            raise ModelConfigurationError("Codex Responses requires stream=True")
        auth = None
        if binding.endpoint.auth == "supplied":
            token = _binding_api_key(binding, api_key=api_key, api_key_file=api_key_file)
            auth = CodexAuth(token)
        elif api_key is not None or api_key_file is not None:
            raise ModelConfigurationError(
                "api_key and api_key_file require endpoint auth 'supplied'"
            )
        return CodexResponsesModel(
            binding=binding,
            auth=auth,
            request_timeout_seconds=timeout,
            opener=opener,
            auth_opener=auth_opener,
            retry_sleep=retry_sleep,
        )
    if api == "chat-completions":
        if stream is True:
            raise ModelConfigurationError("Chat Completions does not support streaming")
        return ChatCompletionsModel(
            binding=binding,
            api_key=api_key,
            api_key_file=api_key_file,
            request_timeout_seconds=timeout,
            opener=opener,
            retry_sleep=retry_sleep,
        )
    if api == "messages":
        if stream is True:
            raise ModelConfigurationError("Messages adapter does not support streaming")
        token = _binding_api_key(binding, api_key=api_key, api_key_file=api_key_file)
        caching = binding.endpoint.prefix_caching
        endpoint = MessagesEndpoint(
            binding=binding,
            api_key=token,
            max_output_tokens=max_output_tokens,
            request_timeout_seconds=timeout,
            prefix_caching=(
                None if caching == "none"
                else MessagesPrefixCaching() if caching is None
                else MessagesPrefixCaching(ttl=caching)
            ),
        )
        return MessagesModel(endpoint, opener=opener, retry_sleep=retry_sleep)
    if api == "gemini-interactions":
        if stream is True:
            raise ModelConfigurationError("Gemini Interactions adapter does not support streaming")
        from .gemini_interactions import GeminiGoogleSearch
        from .gemini_interactions import GeminiInteractionsEndpoint
        from .gemini_interactions import GeminiInteractionsModel
        oauth_login = binding.endpoint.auth == "gemini-oauth-login"
        if oauth_login and (api_key is not None or api_key_file is not None):
            raise ModelConfigurationError(
                "api_key and api_key_file require endpoint auth 'supplied'"
            )
        token = None if oauth_login else _binding_api_key(
            binding, api_key=api_key, api_key_file=api_key_file,
        )
        endpoint = GeminiInteractionsEndpoint(
            binding=binding,
            api_key=token,
            request_timeout_seconds=timeout,
            model_tools=(GeminiGoogleSearch(),) if binding.endpoint.google_search else (),
        )
        return GeminiInteractionsModel(
            endpoint, opener=opener, auth_opener=auth_opener, retry_sleep=retry_sleep,
        )
    if api == "gemini-legacy":
        if stream is True:
            raise ModelConfigurationError("Gemini Legacy adapter does not support streaming")
        from .gemini_legacy import GeminiLegacyEndpoint
        from .gemini_legacy import GeminiLegacyModel
        token = _binding_api_key(binding, api_key=api_key, api_key_file=api_key_file)
        endpoint = GeminiLegacyEndpoint(
            binding=binding,
            api_key=token,
            request_timeout_seconds=timeout,
        )
        return GeminiLegacyModel(endpoint, opener=opener, retry_sleep=retry_sleep)
    raise ModelConfigurationError(f"model_from_binding does not support API {api!r}")


def build_model(
    args: argparse.Namespace,
    *,
    catalog=None,
    opener=None,
    auth_opener=None,
    trace=None,
) -> Model:
    """Build the configured model.

    ``opener`` replaces the adapter's model HTTP opener. ``auth_opener``
    replaces the Codex OAuth refresh opener; other APIs make no auth requests.
    ``trace`` is invocation-only: it wraps HTTP openers or is passed directly
    to Claude Relay for native/MCP events, never included in a model binding.
    """
    args = prepare_namespace(args, catalog)
    binding = args.model_binding
    from .runtime_config import InteractionConfig
    from .runtime_config import resolve_compaction_mode
    from .runtime_config import resolve_request_timeout_seconds

    mode = resolve_compaction_mode(binding, getattr(args, "compaction_mode", None))
    for name in ("auto_compaction_context_tokens", "max_context_tokens"):
        value = getattr(args, name, None)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ValueError(
                f"--{name.replace('_', '-')} must be a positive integer"
            )
    keep = getattr(args, "compaction_pi_keep_recent_tokens", None)
    if keep is not None and (
        isinstance(keep, bool) or not isinstance(keep, int) or keep < 0
    ):
        raise ValueError(
            "--compaction-pi-keep-recent-tokens must be a nonnegative integer"
        )
    budget = getattr(args, "compaction_pi_max_output_tokens", None)
    if budget is not None and (
        isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0
    ):
        raise ValueError(
            "--compaction-pi-max-output-tokens must be a positive integer"
        )

    if args.model_api == "claude-relay":
        from .claude_relay import ClaudeRelayModel
        if opener is not None or auth_opener is not None:
            raise ValueError("Claude Relay does not use model HTTP openers")
        return ClaudeRelayModel(relay_endpoint(args, binding), trace=trace)

    # The adapter's default for calls without a per-call timeout: the launch
    # option, then the catalog's timeouts.request_seconds, then the default.
    request_timeout_seconds = resolve_request_timeout_seconds(
        binding, getattr(args, "timeouts_request_seconds", None),
    )
    if trace is not None:
        from ._account_http import default_account_opener
        # The adapters' default underneath, so that traced requests stay
        # cancellable (see _request_gate).
        opener = trace.opener(opener if opener is not None else cancellable_urlopen)
        auth_opener = trace.opener(auth_opener if auth_opener is not None else default_account_opener(),
                                   op="auth_refresh")

    if args.model_api == "chat-completions":
        if args.codex_home is not None or args.codex_auth_file is not None:
            raise ValueError(
                "Endpoint auth paths require endpoint-auth codex-oauth-login or gemini-oauth-login."
            )
        endpoint = ChatCompletionsEndpoint(
            binding=binding,
            request_timeout_seconds=request_timeout_seconds,
            api_key=_endpoint_api_key(args, binding),
        )
        return ChatCompletionsModel(endpoint, opener=opener)

    if args.model_api == "messages":
        if args.codex_home is not None or args.codex_auth_file is not None:
            raise ValueError(
                "Endpoint auth paths require endpoint-auth codex-oauth-login or gemini-oauth-login."
            )
        if args.model is None or not args.model.strip():
            raise ValueError("--model is required with --endpoint-api messages")
        auto_compaction_context_tokens = getattr(args, "auto_compaction_context_tokens", None)
        server = compaction_methods(mode)[0] == "provider"
        if (
            server
            and auto_compaction_context_tokens is not None
            and auto_compaction_context_tokens < MESSAGES_MIN_COMPACTION_TRIGGER_TOKENS
        ):
            raise ValueError(
                "--auto-compaction-context-tokens must be at least "
                f"{MESSAGES_MIN_COMPACTION_TRIGGER_TOKENS} for "
                "--endpoint-api messages with --compaction-mode provider"
            )
        # In provider mode the endpoint always carries server compaction; the
        # config's per-call enable_auto_compaction suppresses it, so a later
        # /config change applies from the next sample (loop.TurnHost.
        # compaction_config). Pi mode attaches none.
        compaction_options = (
            MessagesServerCompaction() if server else None
        )
        # Validate required budgets before touching credential sources.
        output_budget = InteractionConfig.from_namespace(args).get("max_output_tokens")
        # The bound endpoint's prefix caching (--endpoint-prefix-caching, else
        # the catalog's): unset is 5m, and none sends no cache_control.
        caching = binding.endpoint.prefix_caching
        endpoint = MessagesEndpoint(
            binding=binding,
            max_output_tokens=output_budget,
            request_timeout_seconds=request_timeout_seconds,
            api_key=_endpoint_api_key(args, binding),
            server_compaction=compaction_options,
            prefix_caching=(None if caching == "none" else MessagesPrefixCaching()
                            if caching is None else MessagesPrefixCaching(ttl=caching)),
        )
        return MessagesModel(endpoint, opener=opener)

    if args.model_api == "codex":
        if args.model is None or not args.model.strip():
            raise ValueError(
                "--model is required with --endpoint-api codex"
            )
        return CodexResponsesModel(
            request_timeout_seconds=request_timeout_seconds,
            binding=binding,
            auth=(CodexAuth(_endpoint_api_key(args, binding))
                  if binding.endpoint.auth == "supplied" else None),
            opener=opener,
            auth_opener=auth_opener,
        )

    if args.model_api == "responses":
        if args.codex_home is not None or args.codex_auth_file is not None:
            raise ValueError(
                "Endpoint auth paths require endpoint-auth codex-oauth-login or gemini-oauth-login."
            )
        if args.model is None or not args.model.strip():
            raise ValueError(
                "--model is required with --endpoint-api responses"
            )
        # API-key or anonymous auth only: there is no OAuth refresh for
        # auth_opener to carry, and env:NAME is reread by the model per sample.
        return ResponsesModel(
            binding=binding,
            api_key=(_endpoint_api_key(args, binding)
                     if binding.endpoint.auth == "supplied" else None),
            request_timeout_seconds=request_timeout_seconds,
            opener=opener,
        )

    if args.model_api in ("gemini-interactions", "gemini-legacy"):
        if (
            (args.codex_home is not None or args.codex_auth_file is not None)
            and binding.endpoint.auth != "gemini-oauth-login"
        ):
            raise ValueError(
                "Endpoint auth paths require endpoint-auth codex-oauth-login or gemini-oauth-login."
            )
        if args.model is None or not args.model.strip():
            raise ValueError(
                f"--model is required with --endpoint-api {args.model_api}"
            )
        if args.model_api == "gemini-interactions":
            from .gemini_interactions import GeminiGoogleSearch
            from .gemini_interactions import GeminiInteractionsEndpoint as endpoint_type
            from .gemini_interactions import GeminiInteractionsModel as model_type
            oauth_login = binding.endpoint.auth == "gemini-oauth-login"
            endpoint = endpoint_type(
                binding=binding,
                api_key=None if oauth_login else _endpoint_api_key(args, binding),
                request_timeout_seconds=request_timeout_seconds,
                model_tools=(GeminiGoogleSearch(),) if binding.endpoint.google_search else (),
            )
            return model_type(endpoint, opener=opener, auth_opener=auth_opener)
        else:
            from .gemini_legacy import GeminiLegacyEndpoint as endpoint_type
            from .gemini_legacy import GeminiLegacyModel as model_type
            endpoint = endpoint_type(
                binding=binding,
                api_key=_endpoint_api_key(args, binding),
                request_timeout_seconds=request_timeout_seconds,
            )
            return model_type(endpoint, opener=opener)

    raise ValueError(f"unsupported model API: {args.model_api!r}")


def _request_settings(spec) -> list:
    """A preset's typed Responses defaults, but those that an extra sample
    param of their field's name replaces (RESPONSES_DEFAULT_FIELDS), then its
    extra sample params, as sent."""
    settings = []
    if spec.responses is not None:
        for label, value, field_name in (
            ("effort", spec.responses.reasoning_effort, "reasoning"),
            ("summary", spec.responses.reasoning_summary, "reasoning"),
            ("verbosity", spec.responses.text_verbosity, "text"),
        ):
            if value is not None and field_name not in spec.extra_sample_params:
                settings.append(f"{label}={value}")
    # Compact JSON, i.e. the value syntax of extra_sample_params.<key> and --extra-sample-params.
    for key, value in spec.extra_sample_params.items():
        settings.append(f"{key}={json.dumps(thaw_json(value), ensure_ascii=False, separators=(',', ':'))}")
    return settings


def _timeout_settings(spec) -> list:
    """A catalog entry's configured timeouts, in the catalog's key syntax."""
    return [f"timeouts.{name}={getattr(spec.timeouts, name):g}"
            for name in MODEL_TIMEOUT_FIELDS if getattr(spec.timeouts, name) is not None]


def _sample_param_settings(spec) -> list:
    """A catalog entry's typed sample params, in the catalog's key syntax."""
    return [f"sample_params.{name}={json.dumps(getattr(spec.sample_params, name))}"
            for name in SAMPLE_PARAM_DEFAULT_FIELDS if getattr(spec.sample_params, name) is not None]


def _model_argument_help() -> str:
    entries = []
    for spec in list_model_specs():
        details = [spec.endpoint.api, *_request_settings(spec)]
        if spec.endpoint.environment_variable is not None:
            details.append(spec.endpoint.environment_variable)
        if spec.aliases:
            details.append("aliases: " + ", ".join(spec.aliases))
        entries.append(f"{spec.name} ({', '.join(details)})")
    text = "model name; uncatalogued names pass through. Catalog presets: " + "; ".join(entries)
    return text.replace("%", "%%")  # argparse %-formats help strings


def build_parser(description: str, *, allow_prompt_file: bool = False,
                 save_prefix: bool = False) -> argparse.ArgumentParser:
    """The options that the CLI and the demo share.

    With ``save_prefix`` (the CLI), ``--save`` names a save prefix rather
    than a file.
    """
    parser = argparse.ArgumentParser(description=description)
    add_endpoint_arguments(parser)
    add_catalog_arguments(parser)
    parser.add_argument("--model", help=_model_argument_help())
    parser.add_argument("--cwd", default=".")
    parser.add_argument(
        "--enable-auto-compaction",
        nargs="?",
        const=True,
        default=True,
        type=_boolean_argument,
        metavar="{False,True}",
        help=(
            "enable automatic compaction: a pi summary, or Codex remote "
            "compaction in provider mode, when the context reaches "
            "auto_compaction_context_tokens, with one compact-and-retry when a sample "
            "exceeds the context window; Messages server edits in provider "
            "mode. A bare flag means True (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--enable-workspace",
        nargs="?",
        const=True,
        default=True,
        type=_boolean_argument,
        metavar="{False,True}",
        help=(
            "restrict exec_command workdir and apply_patch paths to --cwd; "
            "a bare flag means True (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--enable-experimental-media",
        nargs="?",
        const=True,
        default=False,
        type=_boolean_argument,
        metavar="{False,True}",
        help=(
            "experimental: expand leading @path-or-uri tokens in user "
            "prompts; images become media message content and local "
            ".txt/.md files are pasted as text. In the CLI, with the "
            "default or codex toolset, the model also gets a media tool "
            "that attaches images to its own context in the same way; "
            "launch-only (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--display-assistant",
        choices=DISPLAY_ASSISTANT_VALUES,
        default=None,
        help=(
            "how assistant messages show: markdown styles their headings, bold text and "
            "tables with ANSI escapes, fitting tables to the terminal; plain shows them as "
            "written. Tunable with /config display_assistant in the CLI (default: the model "
            "catalog's [display] assistant, else markdown)"
        ),
    )
    parser.add_argument(
        "--auto-compaction-context-tokens",
        type=int,
        default=None,
        metavar="N",
        help=(
            "initial automatic-compaction token threshold; overrides the model "
            "catalog value and is tunable at runtime with "
            "/config auto_compaction_context_tokens (default: catalog value, if known; "
            "setting null restores that value)"
        ),
    )
    parser.add_argument(
        "--compaction-mode",
        type=compaction_mode_argument,
        default=None,
        metavar="SEQUENCE",
        help=(
            COMPACTION_MODE_HELP + "; tunable with /config compaction_mode "
            "(default: coldstart,warmpi:2; a session without exec_command "
            "or icron drops coldstart)"
        ),
    )
    parser.add_argument(
        "--compaction-pi-keep-recent-tokens",
        type=int,
        default=None,
        metavar="N",
        help=(
            "estimated tokens of recent context that pi compaction keeps "
            "verbatim; 0 keeps nothing. Tunable with "
            "/config compaction_pi_keep_recent_tokens "
            f"(default: {DEFAULT_KEEP_RECENT_TOKENS})"
        ),
    )
    parser.add_argument(
        "--compaction-pi-max-output-tokens",
        type=int,
        default=None,
        metavar="N",
        help=(
            "output budget of each pi summary request; tunable with "
            "/config compaction_pi_max_output_tokens "
            "(default: the turn's max_output_tokens)"
        ),
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=None,
        metavar="N",
        help=(
            "initial context-window ceiling in tokens; informational only and "
            "tunable with /config max_context_tokens "
            "(default: catalog value, if known)"
        ),
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="maximum model samples; unlimited when omitted",
    )
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument(
        "--timeouts-request-seconds",
        type=float,
        default=None,
        help=(
            "HTTP blocking-I/O timeout for model requests (default: "
            f"{DEFAULT_REQUEST_TIMEOUT_SECONDS} seconds unless the model catalog "
            "sets timeouts.request_seconds; not an overall deadline); tunable "
            "with /config timeouts_request_seconds. /login and /quota keep "
            "their fixed timeout"
        ),
    )
    add_prompt_arguments(parser, allow_file=allow_prompt_file)
    parser.add_argument(
        "--instructions",
        default=None,
        help=(
            "Optional system instructions (Chat Completions system message). "
            "Empty string is preserved; omit to send none. "
            "On --resume, appends an override."
        ),
    )
    if save_prefix:
        parser.add_argument(
            "--save",
            dest="save_path",
            metavar="PREFIX",
            type=_save_path_argument,
            default=DEFAULT_SAVE_PREFIX,
            help=(
                "save prefix (default: %(default)s); relative to the launch directory, "
                "not --cwd; its directory must exist; a trailing .jsonl is ignored. "
                "PREFIX.jsonl is the save log, which leaves reasoning out or shows its "
                "summaries (--save-log-reasoning), and PREFIX._private/ holds the full "
                "log, context.jsonl, which resuming reads, and debug files. "
                "--resume=False replaces the save"
            ),
        )
    else:
        parser.add_argument(
            "--save",
            dest="save_path",
            metavar="PATH",
            type=_save_path_argument,
            default=DEFAULT_SAVE_PATH,
            help=(
                "interaction JSONL file to read/write (default: %(default)s); "
                "relative to the launch directory, not --cwd; parent must exist; "
                "replaces the file when --resume is False"
            ),
        )
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        default=False,
        type=_boolean_argument,
        metavar="{False,True}",
        help=(
            ("resume the save that --save names instead of starting a new one; "
             "a missing save starts a new one. ")
            if save_prefix else
            ("resume the selected --save file instead of starting a new save; "
             "a missing file starts a new one. ")
        ) + "A bare flag means True (default: %(default)s)",
    )
    add_renamed_options(parser)
    return parser

