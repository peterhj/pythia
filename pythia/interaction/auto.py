"""Fixed-role auto app. Run ``python3 -m pythia.interaction.auto --help``.

All contexts initially wait. By default only #1 (main) and #-1 (watcher) run:
frontend tasks wake main directly, and whenever main's turn loop stops it yields
to the watcher, whose own model turn may resume main with a follow-up message
(see ``loop.supervision``). ``--enable-experimental-worker-board`` adds the
experimental #2 (worker) and shared message board: user tasks then become board
threads that wake main, main's posted plans wake the worker, and the watcher only
displays main's end-of-turn condition.
This module deliberately does not change the existing CLI or demo.
"""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import replace
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import sys
import threading
import time
from typing import Optional
from urllib.parse import urlsplit
import uuid

from ._auto_board import Board, BoardError, BoardService, atomic_text
from ._auto_config import (DEFAULTS, NAMES, ROLE_INDEX, build_parser, load_saved_config,
                           namespace, resolve_config, saved_document)
from ._model_binding_debug import save_debug_model_bindings
from ._debug_trace import DebugTrace
from ._cli_editor import Editor, safe_text
from ._cli_terminal import PosixTerminal
from ._prompt import load_prompt
from .loop.supervision import Fault, SupervisedHandle, Yield, YieldChannel, supervise
from .loop.supervision import SupervisorTools, YieldTool, decide, run_supervised_task
from .loop import MissingFinalText, SampleLimitExceeded  # noqa: F401 (re-exported)
from .loop import Interrupt, Preemption, Steer, TurnHost, Urgency, run_turn
from .loop import command_urgency, escalated_stop, urgency_marker
from .loop import turn_tail
from .context import InteractionContext
from .default_environment import DefaultEnvironment
from .display import DisplayItem, InteractionItemRenderer, ToolCallDisplayIds, render_interaction_items  # noqa: F401 (re-exported)
from .display import message_summary
from .display import safe_display_item
from .environment import Environment, Tool, ToolOutcome, ToolSpec
from .items import Init, Instructions, Message, ToolResult, Tools, UserInteractionBoundary
from .items import UserToolResult
from .media import AttachmentError, join_user_messages, parse_user_prompt, require_media_api
from .model_config import build_model
from .model_config import CHAT_COMPLETIONS_FIELDS, CLAUDE_RELAY_FIELDS, GEMINI_INTERACTIONS_FIELDS, HTTP_FIELDS
from .model_config import ERROR_RETRY_OPTION_FIELDS
from .model_config import MESSAGES_FIELDS, google_search_warning, relay_endpoint
from .model import close_model
from .model_config import frontend_catalog, render_model_catalog
from .model_catalog import BUILTIN_MODEL_CATALOG
from .model_catalog import prefix_caching_values_for_api
from .model_catalog import DEFAULT_DISPLAY_ASSISTANT
from .model_catalog import DISPLAY_ASSISTANT_VALUES
from .compaction import coldstart_unavailable
from .runtime_config import InteractionConfig
from .save import InteractionSaveWriter, SaveError, resume_interaction_save
from .timeouts import DEFAULT_CLAUDE_RELAY_GENERATION_TIMEOUT_SECONDS
from .timeouts import DEFAULT_REQUEST_TIMEOUT_SECONDS
from .user import UserInteraction


_FRAME_INTERVAL = 1 / 128
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_TIMED_PHASES = {"sampling", "retrying", "compacting", "executing tools", "saving",
                 "awaiting watcher"}
_ACTIVE_PHASES = {"starting", *_TIMED_PHASES}
# The phases a context takes when no turn of its is running: after a board
# job or a watcher decision ("quiescent"), between main's supervised turns
# ("awaiting watcher"), at shutdown. Each ends the context's automatic retry.
_BETWEEN_TURNS_PHASES = {"quiescent", "awaiting watcher", "closed"}
# Unfinished in-process tasks admitted without the board (its user-task limit).
_MAX_PENDING_TASKS = 16


_COOPERATION_PREAMBLE = (
    "This session is a cooperative effort to complete the user's task through a "
    "shared message board. Main plans and reviews, worker carries out assigned "
    "work, and feedback guides iterative revisions toward a verified result. "
    "Coordinate complementary work rather than duplicating it, and respect the "
    "user's requested scope."
)


_ROLE_INSTRUCTIONS = {
    1: (
        "You are main, the user-facing planner and reviewer. Your input is a "
        "shared-board task thread. For implementation requests, inspect enough "
        "context to form a self-contained, bounded execution plan with scope, "
        "acceptance criteria, and required checks. Call board_post_plan to assign "
        "implementation and tests to worker #2. Worker owns code and test edits; "
        "do not instead assign worker a read-only review and implement the change "
        "yourself. Use local tools to inspect actual changes and run independent "
        "checks, not to take over implementation.\n\n"
        "Use board_read_thread to obtain the result for each plan. Review the "
        "diff and reported checks against the user's requirements. If corrections "
        "are needed, post a concrete follow-up execution plan in the same thread, "
        "referring to the prior plan/result, and review the revised work. Continue "
        "this cycle until accepted or blocked. Do not finalize merely because a "
        "plan was posted: remain active through worker execution and your review. "
        "A final answer ends your turn; later worker results do not automatically "
        "restart it. If blocked, report what remains unresolved.\n\n"
        "Respect explicitly planning-only or review-only user requests; do not "
        "authorize implementation for those tasks. The host publishes your final "
        "answer to the board. Report what is actually verified. "
        "Do not resubmit a plan after an uncertain tool outcome without checking "
        "the board. Local update_plan only maintains your checklist; it does not "
        "delegate work."
    ),
    2: (
        "You are worker, the implementer. Execute main's current assignment with "
        "the allowed local tools, including code changes and tests when "
        "implementation is requested. Do not substitute another implementation "
        "proposal for the requested implementation. board_read_thread supplies "
        "the shared task context. For follow-up assignments, revise the existing "
        "work according to main's review rather than starting an unrelated task. "
        "Respect explicit read-only assignments and the user's requested scope. "
        "Finish relevant commands before handing work back to main for review. "
        "Return a concrete account of changed files, checks and their outcomes, "
        "and remaining blockers; do not claim unperformed work. The host will "
        "publish your final outcome; do not create new tasks or invent credentials."
    ),
    -1: "You are watcher. The host displays a debug event when main's end-of-turn condition fires. No model polling is needed.",
}
# Without the board, main defaults to no instructions (like the CLI): its
# board-era role text is about delegating to the worker.
_STANDALONE_ROLE_INSTRUCTIONS = {-1: _ROLE_INSTRUCTIONS[-1]}
_SUPERVISOR_INSTRUCTIONS = (
    "You are watcher (#-1), the supervisor of main (#1), an agent that works on the "
    "user's tasks in a shared workspace. Whenever main's turn loop stops, the host "
    "sends you a report: the user's request, how main stopped (ended or failed), "
    "main's final answer or a safe failure summary, and how many times main was "
    "already resumed for that task. Main can also hand off mid-task with its yield "
    "tool (Outcome: yielded, with main's handoff note); that is not a finished task, "
    "so respond to the note. Your purpose is to recover main from errors and to "
    "continue tasks main left unfinished. If the report lists user steers (messages "
    "the user sent during the task), judge main's work against the request as the "
    "steers changed it; resuming main delivers any steers it has not received yet. "
    "When they differ from the request, the report also quotes the user's first "
    "message of the session and, for a request queued from a steer main never "
    "received, the earlier request that steer was sent to. Use these to interpret "
    "the request, not as further requirements.\n\n"
    "Use read_context to inspect main's log when the report is not enough. If "
    "main's work completes the request, or the task is blocked on the user, end your "
    "turn without resuming main. Otherwise call resume once with a concise "
    "message for main's next turn: what to retry or continue, and why. Releasing a "
    "yielded task records it as incomplete; to finish it, or to put a question to the "
    "user, resume main and have it write the answer. Do not add "
    "requirements beyond the user's request or repeat finished work. Main receives "
    "your message as an automated follow-up, not as the user. You have no "
    "workspace tools. A report may say that main continued an unfinished turn from "
    "its saved log (/continue): the user sent no new message then, and the quoted "
    "request is the one that turn belongs to."
)
_SUPERVISED_MAIN_INSTRUCTIONS = (
    "A watcher (#-1) supervises your work on the user's tasks: it reviews each final "
    "answer or failure and may resume you with an automated follow-up. Use the yield "
    "tool when you want the watcher's review or decision before going on; your turn "
    "then ends once that tool batch is saved. If you need something only the user can "
    "provide, ask in your final answer instead. When the task is done, give the final "
    "answer; don't yield first."
)
_FOLLOW_UP_HEADER = "Automated follow-up from the watcher (#-1):\n\n"
_RESTART_NOTICE = ("Restart notice: saved history was resumed without "
                   "restoring old command-session IDs or runtime state.")
_YIELD_CONTINUE_REFUSAL = ("Cannot continue: main's last turn handed off with yield, which "
                           "still needs a reply. Enter a message instead.")
_NO_REQUEST = "(No request was found in main's saved log.)"


def _instructions(index, settings, base_url, *, supervisor=False):
    """Effective role instructions; None without the board and any body."""
    body = settings["instructions"]
    if base_url is None:
        if body is None:
            body = (_SUPERVISOR_INSTRUCTIONS if supervisor and index == -1
                    else _SUPERVISED_MAIN_INSTRUCTIONS if supervisor and index == 1
                    else _STANDALONE_ROLE_INSTRUCTIONS.get(index))
        return None if body is None else Instructions(body)
    if body is None:
        body = _COOPERATION_PREAMBLE + "\n\n" + _ROLE_INSTRUCTIONS[index]
    return Instructions(body + "\n\n# Shared message board instructions\n\n"
                        "<INSTRUCTIONS>\n"
                        "This session has a shared message board for user task threads, plans, and results.\n"
                        f"Address: {base_url}\n"
                        f"Read {base_url}/README.md for API and usage instructions.\n"
                        "Use the bound board tools; the host supplies their credentials privately.\n"
                        "</INSTRUCTIONS>")


@dataclass(frozen=True)
class _Event:
    index: Optional[int]
    items: tuple[DisplayItem, ...]
    # "output" (the transcript: model output, tool calls and results, user
    # messages), "notice" (host lines such as startup and task outcomes),
    # "error", or "debug". Headless runs print only notices and errors, on
    # stderr (_print_notices); the other displays show every kind.
    kind: str = "output"


@dataclass(frozen=True)
class _Completion:
    record_id: str
    thread_id: str


@dataclass(frozen=True)
class _Task:
    """One in-process user task for main when the experimental board is off."""
    sequence: int
    record_id: str
    # The request as the user typed it, leading @ references included: the
    # watcher's reports quote it.
    content: str
    # For a task queued from a steer main never received: the content of the
    # task that steer was sent to.
    steer_target: Optional[str] = None
    # A task queued by /continue: main's first turn adds no user message and
    # continues its saved, unfinished turn; content is that turn's request.
    continued: bool = False
    # Main's user message, as read on submission (see _Session.read_submission);
    # None: the content itself.
    message: Optional[Message] = None


@dataclass(frozen=True)
class _MainTail:
    """Whether /continue can resume main's last turn, from main's saved log."""
    refusal: Optional[str]  # None: it can
    description: str  # what the log ends with, as in the CLI's resume notice
    request: str  # the request that turn belongs to


def _last_request(items):
    """The last request in main's raw log: a task's user message, which a
    boundary follows (a steer has none) and the watcher's header doesn't start."""
    for index in range(len(items) - 2, -1, -1):
        item = items[index]
        if (isinstance(item, Message) and item.role == "user"
                and isinstance(items[index + 1], UserInteractionBoundary)
                and not item.content_text.startswith(_FOLLOW_UP_HEADER)):
            # The log keeps attachments' content, not their names: a pasted
            # file is its text, and an image its label.
            return message_summary(item)
    return None


class _Stopping(RuntimeError):
    pass


class _StartupError(RuntimeError):
    """A role failed to start; its notice has the details, and this text is safe."""


def _role_summary(index, settings, binding, source, runs_model):
    """One startup line: the role's API and model, and where the model came from."""
    name = settings["name"]
    if not runs_model:
        return f"#{index} ({name}): no model (observe-only)"
    text = f"#{index} ({name}): {binding.api} / {settings['model'] or '(server default)'}"
    if binding.spec is None:
        # Not catalogued: name the endpoint, which may be a local default.
        text += (" via Claude Relay" if binding.api == "claude-relay"
                 else f" at {urlsplit(binding.endpoint.url).netloc}")
    return text if source is None else f"{text} ({source})"


def _timeout_summary(settings, binding, relay_options):
    """The role's effective model wait budget, and where it came from.

    A configured request timeout may come from the command line, a config
    file, or a save (saves made before catalog timeouts keep their value).
    """
    if binding.api == "claude-relay":
        label, configured, source = (
            "generation timeout", relay_options.get("claude_relay_generation_timeout"),
            "command line")
        catalog, default = (binding.timeouts.generation_seconds,
                            DEFAULT_CLAUDE_RELAY_GENERATION_TIMEOUT_SECONDS)
    else:
        label, configured, source = (
            "request timeout", settings["timeouts_request_seconds"], "configured")
        catalog, default = binding.timeouts.request_seconds, DEFAULT_REQUEST_TIMEOUT_SECONDS
    if configured is None:
        configured, source = ((default, "default") if catalog is None
                              else (catalog, "model catalog"))
    return f"{label} {configured:g}s ({source})"


def _compaction_summary(index, settings, catalog, enable_default_tools):
    """The role's compaction sequence as it would run, for --print-config.

    The watcher never has exec_command, and neither has a role with
    --enable-default-tools False, so their sequences lose coldstart.
    """
    reason = ("it has no exec_command"
              if index == -1 or not enable_default_tools else None)
    config = InteractionConfig.from_namespace(namespace(settings, catalog),
                                              coldstart_unavailable=reason)
    text = f"compaction {config.get('compaction_mode')}"
    return text if config.coldstart_dropped is None else f"{text} (coldstart dropped)"


def _check_credentials(settings, indices, catalog):
    """Fail before a save exists when a sampling role's credential reference is
    unusable; messages name the variable or file, never a value."""
    for index in indices:
        value = settings[index]
        endpoint = namespace(value, catalog).model_binding.endpoint
        if endpoint.api == "claude-relay":
            args = namespace(value, catalog)
            vars(args).update(getattr(settings, "relay_options", {}))
            relay_endpoint(args, args.model_binding)  # no connection or native execution
        who = (f"#{index} ({value['name']}) uses "
               f"{value['model'] or 'the server default model'}")
        if endpoint.auth == "supplied":
            raise ValueError(f"{who}, which needs a supplied API key; auto takes credentials "
                             "only by reference (--endpoint-auth env:NAME).")
        variable = endpoint.environment_variable
        if variable is not None and not os.environ.get(variable, "").strip():
            raise ValueError(f"{who}, which needs the {variable} environment variable; "
                             "it is not set.")
        if endpoint.auth == "codex-oauth-login":
            from .codex_oauth_login import client_from_environment as codex_client_from_environment
            try:
                codex_client_from_environment()
            except ValueError as exc:
                raise ValueError(f"{who}: {exc}") from None
        if (endpoint.auth == "codex-oauth-login" and endpoint.auth_file is not None
                and not Path(endpoint.auth_file).is_file()):
            raise ValueError(f"{who}, which needs a Codex login at {endpoint.auth_file}; "
                             "none was found.")
        if endpoint.auth == "gemini-oauth-login":
            from .gemini_oauth_login import client_from_environment as gemini_client_from_environment
            try:
                gemini_client_from_environment(require_client_id=True)
            except ValueError as exc:
                raise ValueError(f"{who}: {exc}") from None
            if endpoint.auth_file is not None and not Path(endpoint.auth_file).is_file():
                raise ValueError(
                    f"{who}, which needs a Gemini OAuth login at {endpoint.auth_file}; "
                    "none was found."
                )


class _Binding:
    """Only touched on its context's owner thread; credentials never reach a model."""
    def __init__(self, index, client):
        self.index, self.client = index, client
        self.source = None

    def tools(self):
        def read(arguments, *, timeout_seconds=None):
            del timeout_seconds
            if self.source is None or set(arguments) - {"after", "limit"}:
                raise BoardError("Invalid board_read_thread arguments or no active task.")
            after, limit = arguments.get("after", 0), arguments.get("limit", 20)
            if (type(after) is not int or after < 0 or type(limit) is not int or not 1 <= limit <= 100):
                raise BoardError("Expected after >= 0 and 1 <= limit <= 100.")
            value = self.client.read(self.source.thread_id, after=after, limit=limit)
            return ToolOutcome(json.dumps(value, ensure_ascii=False))

        def post(arguments, *, timeout_seconds=None):
            del timeout_seconds
            if self.source is None or set(arguments) != {"content"}:
                raise BoardError("board_post_plan requires only content and an active task.")
            value = self.client.post(self.source.thread_id, "plan", arguments["content"],
                                     self.source.record_id)
            return ToolOutcome(json.dumps({"thread_id": value["thread_id"],
                                           "plan_id": value["record_id"], "status": "accepted"}))

        tools = [Tool(ToolSpec(
            "board_read_thread", "Read this task's board thread, including plans/results. Follow next_after when has_more is true.",
            {"type": "object", "properties": {
                "after": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100}},
             "additionalProperties": False}), read, timeout_seconds=10)]
        if self.index == 1:
            tools.append(Tool(ToolSpec(
                "board_post_plan", "Submit a self-contained plan to worker #2 in this task thread. Returns a plan ID, not a completed result. Author/thread/credentials are supplied by the host.",
                {"type": "object", "properties": {"content": {"type": "string"}},
                 "required": ["content"], "additionalProperties": False}),
                post, timeout_seconds=10))
        return tuple(tools)


def _model_factory(index, args):
    del index
    trace = getattr(args, "_debug_trace", None)
    return build_model(args) if trace is None else build_model(args, trace=trace)


def _yield_debug(yield_):
    if yield_.kind == "ended":
        return f"[debug] main end-of-turn condition fired: #1 source={yield_.job_id}"
    if yield_.kind == "yielded":
        return f"[debug] main called yield: #1 source={yield_.job_id}"
    reason = "" if yield_.reason is None else f" ({yield_.reason})"
    resumable = "" if yield_.resumable else ", non-resumable"
    return f"[debug] main yielded: #1 source={yield_.job_id} {yield_.kind}{reason}{resumable}"


def _environment_factory(index, args, tools):
    if index == -1 or not getattr(args, "enable_default_tools", True):
        # Only the bound role tools: always for the watcher, and for main and
        # the worker with --enable-default-tools False.
        return Environment(tools)
    return DefaultEnvironment(cwd=args.cwd, enable_workspace=args.enable_workspace,
                              extra_tools=tools)


class _AutoHost(TurnHost):
    """Auto's side of the shared turn loop for one role, on its owner thread."""

    def __init__(self, session, index):
        self._session, self._index = session, index
        renderers = getattr(session, "_renderers", None)
        self.renderer = (
            renderers[index]
            if renderers is not None and index in renderers
            else InteractionItemRenderer(display_ids=ToolCallDisplayIds())
        )

    def log_path(self):
        return self._session._writers[self._index].path

    def append(self, context, items):
        self._session._checkpoint(self._index, context, items)

    def show(self, items):
        self._session._emit(self._index, items)

    def notice(self, text):
        # Such as a failed compaction attempt; headless runs print it on stderr.
        self._session._emit(self._index, (DisplayItem(text),), "notice")

    def phase(self, phase):
        self._session._phase(self._index, phase)

    def should_stop(self):
        # A stop at IMMEDIATE or above: start no new sample or tool call.
        if not self.stop_requested():
            return False
        level = self._session._preemption[self._index].stop_level
        return level is not None and level >= Urgency.IMMEDIATE

    def stop_requested(self):
        # A stop at any level: sample no more (/exit lets the batch finish).
        # request_stop sets each context's level before _stop.
        try:
            self._session._check_running()  # a failed board raises
        except _Stopping:
            return True
        return self._session._preemption[self._index].stop_level is not None

    def trace(self, op, **tags):
        return self._session._traced_operation(self._index, op, **tags)

    def interrupt(self):
        answer = super().interrupt()
        if answer is Interrupt.STOP or self._index != 1:
            return answer
        messages = self._session._take_steers()
        return Steer(messages) if messages else answer

    def should_steer(self):
        return self._index == 1 and self._session._preemption[1].due()

    def preemptible(self, cancel, *, retry=False):
        # Every role: a preempting stop cancels each context's operation.
        return self._session._preemption[self._index].operation(cancel, retry=retry)

    def after_sample(self, model, sample):
        # The sample succeeded: its automatic retries, if any, are over.
        self._session._end_auto_retry(self._index)

    def retry_cancelled(self):
        """/cancel stopped this context's automatic retries (_Session.cancel_retry)."""
        return self._session._retry_cancel[self._index].is_set()

    def retry_progress(self, failed, attempts):
        """An automatic retry's (failed, attempts), for the status line."""
        self._session._set_retry_progress(self._index, (failed, attempts))


class _Session:
    """Private fixed-role runtime; no dynamic manager/template API.

    The #2 worker and the board it coordinates through are one experimental,
    opt-in unit. Without them, main takes in-process tasks in FIFO order and the
    watcher supervises it: main yields whenever its turn loop stops, and the
    watcher's own model turn may resume it with a follow-up message.
    """
    def __init__(self, path, settings, *, board_port=0,
                 model_factory=_model_factory, environment_factory=_environment_factory,
                 resume=False, enable_board_auth=True,
                 debug_save_model_binding=False, debug_raw_tool_call_ids=False, debug_trace=False,
                 enable_experimental_worker_board=False,
                 watcher_observe_only=False, enable_default_tools=True,
                 enable_experimental_media=False, display_assistant=DEFAULT_DISPLAY_ASSISTANT):
        if type(enable_board_auth) is not bool:
            raise TypeError("enable_board_auth must be a bool.")
        if display_assistant not in DISPLAY_ASSISTANT_VALUES:
            raise ValueError(f"display_assistant must be {' or '.join(DISPLAY_ASSISTANT_VALUES)}.")
        # How assistant messages show (display.assistant), for the whole run.
        self.display_assistant = display_assistant
        if type(debug_save_model_binding) is not bool:
            raise TypeError("debug_save_model_binding must be a bool.")
        if type(debug_raw_tool_call_ids) is not bool:
            raise TypeError("debug_raw_tool_call_ids must be a bool.")
        if type(debug_trace) is not bool:
            raise TypeError("debug_trace must be a bool.")
        if type(enable_experimental_worker_board) is not bool:
            raise TypeError("enable_experimental_worker_board must be a bool.")
        if type(watcher_observe_only) is not bool:
            raise TypeError("watcher_observe_only must be a bool.")
        if type(enable_default_tools) is not bool:
            raise TypeError("enable_default_tools must be a bool.")
        if type(enable_experimental_media) is not bool:
            raise TypeError("enable_experimental_media must be a bool.")
        if watcher_observe_only and enable_experimental_worker_board:
            raise ValueError("watcher_observe_only applies only without the experimental worker/board.")
        if enable_experimental_media and enable_experimental_worker_board:
            # Board threads are text, and other local clients post tasks over
            # HTTP: the host never reads files that their text names.
            raise ValueError("enable_experimental_media applies only without the experimental "
                             "worker/board.")
        self.worker_board = enable_experimental_worker_board
        # Launch-only, like the CLI's options: never saved in config.json.
        self._enable_default_tools = enable_default_tools
        self._enable_experimental_media = enable_experimental_media
        # Resumes per task are not capped. An observe-only watcher only observes
        # main's handoffs and needs no model.
        self._supervising = not self.worker_board and not watcher_observe_only
        # Only these roles run, resolve, and are kept in config.json.
        self.roles = tuple(i for i in NAMES if i != 2 or self.worker_board)
        if set(self.roles) - set(settings):
            raise ValueError("Auto settings must include every running role.")
        self.path = Path(path).expanduser().absolute()
        self.catalog = getattr(settings, "catalog", BUILTIN_MODEL_CATALOG)
        self.settings = {i: deepcopy(s) for i, s in settings.items()}
        self._relay_options = dict(getattr(settings, "relay_options", {}))
        self._messages_options = dict(getattr(settings, "messages_options", {}))
        self._http_options = dict(getattr(settings, "http_options", {}))
        self._error_retry_options = dict(getattr(settings, "error_retry_options", {}))
        self._chat_completions_options = dict(getattr(settings, "chat_completions_options", {}))
        self._gemini_interactions_options = dict(getattr(settings, "gemini_interactions_options", {}))
        self._models = {}
        self._model_lock = threading.Lock()
        self.sources = dict(getattr(settings, "sources", {}))
        self.mode_sources = dict(getattr(settings, "mode_sources", {}))
        # Role index -> (compaction_mode it runs, why coldstart was dropped).
        self._coldstart_dropped = {}
        self.bindings = {i: namespace(self.settings[i], self.catalog).model_binding for i in self.roles}
        caching = self._messages_options.get("endpoint_prefix_caching")
        if caching is None:
            caching = self._messages_options.get("endpoint_prompt_caching")
        if caching is not None:
            # Launch-only: every role whose API accepts the chosen policy takes it,
            # and roles on other APIs ignore it.
            self.bindings = {
                i: (replace(b, endpoint=replace(b.endpoint, prefix_caching=caching))
                    if caching in prefix_caching_values_for_api(b.api) else b)
                for i, b in self.bindings.items()
            }
        retries = self._http_options.get("endpoint_rate_limit_error_retries")
        if retries is not None:
            # Launch-only too: every HTTP role's endpoint takes it, and Claude
            # Relay roles ignore it.
            self.bindings = {i: (replace(b, endpoint=replace(
                                     b.endpoint, rate_limit_error_retries=retries))
                                 if b.api != "claude-relay" else b)
                             for i, b in self.bindings.items()}
        agent = self._http_options.get("endpoint_user_agent")
        if agent is not None:
            # Launch-only too: every HTTP role's endpoint takes it, and Claude
            # Relay roles ignore it.
            self.bindings = {i: (replace(b, endpoint=replace(b.endpoint, user_agent=agent))
                                 if b.api != "claude-relay" else b)
                             for i, b in self.bindings.items()}
        retries = {name[len("endpoint_"):]: value
                   for name, value in self._error_retry_options.items()}
        if retries:
            # Launch-only too: every role's endpoint takes them.
            self.bindings = {i: replace(b, endpoint=replace(b.endpoint, **retries))
                             for i, b in self.bindings.items()}
        trace = self._chat_completions_options.get("endpoint_token_trace")
        if trace is not None:
            # Launch-only too: every Chat Completions role's endpoint takes it,
            # and the other roles ignore it.
            self.bindings = {i: (replace(b, endpoint=replace(b.endpoint, token_trace=trace))
                                 if b.api == "chat-completions" else b)
                             for i, b in self.bindings.items()}
        google_search = self._gemini_interactions_options.get("endpoint_google_search")
        if google_search is not None:
            # Launch-only too: every Gemini Interactions role's endpoint takes it,
            # and the other roles ignore it.
            self.bindings = {i: (replace(b, endpoint=replace(b.endpoint, google_search=google_search))
                                 if b.api == "gemini-interactions" else b)
                             for i, b in self.bindings.items()}
        self.names = {i: self.settings[i]["name"] for i in self.roles}
        self._model_factory, self._environment_factory = model_factory, environment_factory
        self._port = board_port
        self._resume = resume
        self._enable_board_auth = enable_board_auth
        self._debug_save_model_binding = debug_save_model_binding
        self._debug_raw_tool_call_ids = debug_raw_tool_call_ids
        self._renderers = {
            i: InteractionItemRenderer(
                show_raw_tool_call_ids=debug_raw_tool_call_ids,
                display_ids=ToolCallDisplayIds(),
            )
            for i in self.roles
        }
        self._debug_trace = debug_trace
        self._traces = {}
        self._trace_run_id = uuid.uuid4().hex
        self._trace_to_events = False
        self._started = False
        self._resumed = False
        self._baseline = 0
        self._contexts = {}
        self._writers = {}
        # Warnings about context logs repaired on resume, for display.
        self.save_warnings = []
        self._lock_file = None
        self._stop = threading.Event()
        self._changed = threading.Condition()
        self._states = {i: ("starting", time.monotonic()) for i in self.roles}
        self._events = deque(maxlen=512)
        self._dropped = 0
        self._board_failure_shown = False
        self._view_stale_shown = False
        self._done = {}
        self._expected_watches = set()
        self._watched = set()
        self._watch_queue = queue.Queue()
        # Without the board, main yields to the watcher over the same queue.
        self._channel = None if self.worker_board else YieldChannel(self._stop, self._watch_queue)
        self._watcher_tools = SupervisorTools()
        self._yield_tool = YieldTool()  # main's, when supervised
        self._ready = {i: threading.Event() for i in self.roles}
        # Without the board: retained in-process tasks, guarded by _changed.
        self._tasks = []
        self._accepting = False
        # Main's open task without the board: from leaving quiescence with it
        # until _settle. Submissions meanwhile steer it ([text, delivered,
        # message]: the text as typed, and main's user message for it).
        self._open_task = None
        self._steers = []
        # Whether /continue applies to main's log; main's owner records it
        # after startup and after each task (a _MainTail, guarded by _changed).
        self._main_tail = None
        # Each role's tool snapshot, recorded by its owner at startup; start()
        # shows those of the roles that run a model (guarded by _changed).
        self._tool_snapshots = {}
        # Each context's flushed steers (main only) and stop level.
        self._preemption = {i: Preemption() for i in self.roles}
        # Each context's automatic retry (the turn loop's own, after a failure
        # it may sample again): in progress from the first "retrying" wait of
        # a sample until a sample succeeds or the turn ends (a phase in
        # _BETWEEN_TURNS_PHASES); whether /cancel stopped it (cancel_retry),
        # and at which level (/cancel!! after /cancel still cancels the attempt
        # in flight). Guarded by _changed.
        self._auto_retrying = {i: False for i in self.roles}
        self._retry_cancel = {i: threading.Event() for i in self.roles}
        self._retry_cancel_level = {i: None for i in self.roles}
        # Its latest (failed, attempts), as its notice says, shown with the
        # context's status while it waits and while the retried sample runs
        # (TurnHost.retry_progress); None once it is over. Guarded by _changed.
        self._retry_progress = {i: None for i in self.roles}
        # The stop's level once one is requested (an Urgency; guarded by
        # _changed): QUEUED for /exit, IMMEDIATE for /exit! or a first
        # Ctrl-C, PREEMPT for /exit!! or a later one. It only rises.
        self._stop_level = None
        self._threads = {}
        self._errors = []
        self._fatal = False
        self._close_lock = threading.Lock()
        self._closed = False
        self.service = None

    def _lock(self):
        lock_path = self.path / ".lock"
        file = lock_path.open("a+")
        try:
            os.chmod(lock_path, 0o600)
            if os.name == "posix":
                import fcntl
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt
                if file.tell() == 0:
                    file.write("\0")
                    file.flush()
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except (OSError, ImportError):
            file.close()
            raise BoardError("Auto save directory is already in use.", 409) from None
        self._lock_file = file

    def _unlock(self):
        if self._lock_file is not None:
            file, self._lock_file = self._lock_file, None
            try:
                if os.name == "posix":
                    import fcntl
                    fcntl.flock(file.fileno(), fcntl.LOCK_UN)
                else:
                    import msvcrt
                    file.seek(0)
                    msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                file.close()

    def start(self):
        if self._started or self._closed:
            raise RuntimeError("Auto session cannot be started twice.")
        exists = self.path.exists()
        if exists and not self._resume:
            raise FileExistsError(self.path)
        if not exists:
            self.path.mkdir(mode=0o700)
        self._started = True
        try:
            self._lock()
            self._resumed = exists
            restored = None
            if self._resumed:
                # The board journal marks a worker/board save. Neither mode
                # adopts the other's history; nothing is modified on mismatch.
                journal = (self.path / "index.jsonl").exists()
                if journal and not self.worker_board:
                    raise ValueError("This auto save uses the experimental worker/board; resume it "
                                     "with --enable-experimental-worker-board.")
                if self.worker_board and not journal:
                    raise ValueError("This auto save was created without the experimental "
                                     "worker/board; resume it without "
                                     "--enable-experimental-worker-board.")
                contexts_path = self.path / "contexts"
                for index in self.roles:
                    # Read-only: a resumed writer truncates a line that fails
                    # to parse at its first save, the owner's startup checkpoint.
                    context, writer, incomplete = resume_interaction_save(
                        contexts_path / f"{index}.jsonl")
                    if not len(context) or not isinstance(context[0], Init):
                        raise ValueError("Auto context history must begin with initialization metadata.")
                    self._contexts[index] = context
                    self._writers[index] = writer
                    if incomplete is not None:
                        self.save_warnings.append(incomplete.warning(f"contexts/{index}.jsonl"))
                if self.worker_board:
                    restored = Board.restore(self.path)
                    self._baseline = len(restored)
                    for record, _size in restored:
                        if record.kind in {"answer", "result"}:
                            self._done[record.reply_to] = record.success
            else:
                (self.path / "contexts").mkdir(mode=0o700)
                for index in self.roles:
                    self._writers[index] = InteractionSaveWriter(
                        self.path / "contexts" / f"{index}.jsonl")
            if self._debug_trace:
                for index in self.roles:
                    if index == -1 and not self._supervising:
                        continue
                    trace = DebugTrace.open(self.path / "contexts" / f"{index}.jsonl",
                                            events=True, run_id=self._trace_run_id,
                                            context_id=index, role=NAMES[index])
                    self._traces[index] = trace
                    print(f"Debug trace #{index}: {trace.request_path}, {trace.response_path}, "
                          f"{trace.event_path} (append-only; sensitive payloads and credentials).",
                          file=sys.stderr, flush=True)
            atomic_text(self.path / "config.json", json.dumps(saved_document(
                {i: self.settings[i] for i in self.roles}, self.sources,
            ), indent=2, ensure_ascii=False) + "\n")
            if self.worker_board:
                self.service = BoardService(
                    self.path, port=self._port, restored=restored,
                    enable_board_auth=self._enable_board_auth,
                )
            for index in self.roles:
                thread = threading.Thread(target=self._owner, args=(index,),
                                          name=f"auto-context-{index}")
                self._threads[index] = thread
                thread.start()
            for ready in self._ready.values():
                ready.wait()
            if self._fatal:
                raise _StartupError("Auto context initialization failed (see context error notices).")
            if self._debug_save_model_binding:
                warning = save_debug_model_bindings(
                    self.path / "model-bindings.json",
                    {str(i): binding for i, binding in self.bindings.items()},
                )
                if warning is not None:
                    self._emit(None, (DisplayItem(warning),), "notice")
            if self.service is not None:
                with self.service.board.changed:
                    self.service.board.accepting = True
            else:
                with self._changed:
                    self._accepting = True
            self._emit(None, (DisplayItem(f"Save directory: {self.path}"),
                              *(DisplayItem(line) for line in self._tool_notices()),
                              *(DisplayItem(line) for line in self._coldstart_notices())),
                       "notice")
            if self._resumed:
                self._emit(None, (DisplayItem(
                    "Note: resumed saved history without replaying old work; command-session IDs and runtime state were not restored."
                ),), "notice")
                if self.save_warnings:
                    self._emit(None, tuple(DisplayItem(w) for w in self.save_warnings), "notice")
            summaries = "\n".join(
                _role_summary(i, self.settings[i], self.bindings[i], self.sources.get(i),
                              i != -1 or self._supervising)
                for i in self.roles
            )
            self._emit(None, (DisplayItem(summaries),), "notice")
            # Like the CLI, show each role's tools; a watcher without a model has none.
            with self._changed:
                snapshots, tail = dict(self._tool_snapshots), self._main_tail
            for i in self.roles:
                if (i != -1 or self._supervising) and i in snapshots:
                    self._emit(i, render_interaction_items((snapshots[i],)))
            # Last, as the one startup line to act on.
            if self._resumed and tail is not None and tail.refusal is None:
                self._emit(None, (DisplayItem(
                    f"Note: main's log ends inside a turn ({tail.description}); /continue "
                    "resumes it without a new message."),), "notice")
            return self
        except BaseException:
            self.close()
            raise

    def _tool_notices(self):
        """The startup lines about the roles' default tools, like the CLI's.

        Main has them, and the worker with the experimental worker/board; the
        watcher never does.
        """
        lines = []
        if not self._enable_default_tools:
            lines.append("Note: default model tools are disabled.")
        else:
            tooled = [i for i in self.roles if i != -1]
            lines.append("Warning: local tools are unsandboxed; use a trusted model and workspace.")
            unrestricted = [i for i in tooled if self.settings[i]["enable_workspace"] is False]
            if unrestricted:
                lines.append(f"Warning: workspace path restrictions are disabled for "
                             f"{self._role_list(unrestricted)}; exec_command workdir and "
                             f"apply_patch paths may resolve outside "
                             f"{'its' if len(unrestricted) == 1 else 'their'} cwd.")
            relay = [i for i in tooled if self.bindings[i].api == "claude-relay"]
            if relay:
                lines.append(f"Warning: {self._role_list(relay)} "
                             f"{'runs' if len(relay) == 1 else 'run'} Claude Relay host tools as "
                             "the Pythia user, outside the Claude sandbox.")
        search_roles = [i for i in self.roles if self.bindings[i].endpoint.google_search]
        if search_roles:
            has_local = self._enable_default_tools and any(i != -1 for i in search_roles)
            lines.append(google_search_warning(local_tools=has_local))
        return tuple(lines)

    def _coldstart_reason(self, index, environment):
        """Why a role can't run coldstart compaction, if it can't."""
        reason = coldstart_unavailable(environment.tool_specs, self._writers[index].path)
        if reason is not None:
            if index == -1:
                reason += ", and the watcher's only tools are read_context and resume"
            elif not self._enable_default_tools:
                reason += ", and default model tools are disabled"
        return reason

    def _coldstart_notices(self):
        """Startup lines for roles whose compaction_mode lost coldstart.

        Roles with the same value, source, and result share a line. The
        watcher never has exec_command: a value it takes from main (main's
        options or entries) loses coldstart silently, and only its own entry,
        in a --context-config file or in the save, gets the notice.
        """
        with self._changed:
            dropped = dict(self._coldstart_dropped)
        groups = {}
        for index in self.roles:
            if index not in dropped:
                continue
            source = self.mode_sources.get(index)
            if index == -1 and source not in ("config file", "saved"):
                continue
            after, reason = dropped[index]
            value = self.settings[index]["compaction_mode"]
            groups.setdefault((value, source, after, reason), []).append(index)
        lines = []
        for (value, source, after, reason), indices in groups.items():
            origin = "" if source is None else f" ({source})"
            verb = "compacts" if len(indices) == 1 else "compact"
            lines.append(f"Note: {self._role_list(indices)} {verb} with {after}, not "
                         f"compaction_mode {value}{origin}: {reason}.")
        return tuple(lines)

    def _role_list(self, indices):
        return " and ".join(f"#{i} ({self.names[i]})" for i in indices)

    def _trace_warning(self, index):
        trace = self._traces.get(index)
        warning = trace.take_warning() if trace is not None else None
        if warning:
            with suppress(OSError, ValueError):
                if self._trace_to_events:
                    self._emit(index, (DisplayItem(warning),), "debug")
                else:
                    print(f"#{index}: {warning}", file=sys.stderr, flush=True)

    @contextmanager
    def _traced_operation(self, index, op, **tags):
        trace = self._traces.get(index)
        if trace is None:
            yield
            return
        try:
            with trace.operation(op, **tags):
                yield
        finally:
            self._trace_warning(index)

    def _emit(self, index, items, kind="output"):
        with self._changed:
            if len(self._events) == self._events.maxlen:
                self._dropped += 1
            self._events.append(_Event(index, tuple(items), kind))
            self._changed.notify_all()

    def drain_events(self):
        with self._changed:
            events = list(self._events)
            self._events.clear()
            if self._dropped:
                events.insert(0, _Event(None, (DisplayItem(
                    f"{self._dropped} display events omitted; consult the saved context/board logs."),),
                    "notice"))
                self._dropped = 0
            if self.service is not None:
                if self.service.board.failed and not self._board_failure_shown:
                    events.append(_Event(None, (DisplayItem("Board persistence failed; no further work will run."),), "error"))
                    self._board_failure_shown = True
                stale = self.service.board.view_stale
                if stale and not self._view_stale_shown:
                    events.append(_Event(None, (DisplayItem(
                        "Board derived views are stale; index.jsonl remains authoritative."
                    ),), "notice"))
                self._view_stale_shown = stale
            return events

    def _phase(self, index, phase):
        with self._changed:
            self._states[index] = (phase, time.monotonic())
            if phase == "retrying":
                self._auto_retrying[index] = True
            elif phase in _BETWEEN_TURNS_PHASES:
                # A /cancel applies to the turn it came in.
                self._auto_retrying[index] = False
                self._retry_cancel[index].clear()
                self._retry_cancel_level[index] = None
                self._retry_progress[index] = None
            self._changed.notify_all()

    def _end_auto_retry(self, index):
        """A sample succeeded: no automatic retry is in progress in context
        ``index``, and a /cancel has nothing left to stop."""
        with self._changed:
            self._auto_retrying[index] = False
            self._retry_cancel[index].clear()
            self._retry_cancel_level[index] = None
            self._retry_progress[index] = None

    def _set_retry_progress(self, index, progress):
        with self._changed:
            self._retry_progress[index] = progress
            self._changed.notify_all()

    def cancel_retry(self, index, level=Urgency.QUEUED):
        """/cancel, /cancel! or /cancel!! (``level``) for context ``index``:
        stop its turn's automatic retries.

        Accepted while one is in progress: a wait ends at once, and a retried
        attempt in flight finishes, but no retry follows it; /cancel!! also
        cancels that attempt (Preemption.cancel_retry), and the turn ends at
        once. The failure then ends the turn. A /cancel!! after a /cancel
        still cancels. Returns the notice to show.
        """
        label = f"#{index} ({self.names[index]})"
        level = Urgency(level)
        with self._changed:
            if not self._auto_retrying[index]:
                return f"No automatic retry to cancel in {label}."
            previous = self._retry_cancel_level[index]
            if previous is None and self._retry_cancel[index].is_set():
                previous = Urgency.QUEUED
            if previous is not None and (previous >= Urgency.PREEMPT or level < Urgency.PREEMPT):
                return f"The automatic retries in {label} are already cancelled."
            self._retry_cancel_level[index] = level
            # First, so that no retry starts after the attempt that /cancel!! finds.
            self._retry_cancel[index].set()
            in_flight = self._states[index][0] == "sampling"  # a retried attempt
            self._changed.notify_all()
        if level >= Urgency.PREEMPT and self._preemption[index].cancel_retry() and in_flight:
            return f"Stopped the automatic retries in {label} and cancelled the attempt in flight."
        if in_flight and level < Urgency.PREEMPT:
            return (f"Stopped the automatic retries in {label}; the attempt in flight finishes "
                    "first. /cancel!! cancels it too.")
        return f"Stopped the automatic retries in {label}."

    def status(self, index):
        with self._changed:
            phase, started = self._states[index]
            task = self._open_task if index == 1 else None
            continuable = (index == 1 and phase == "quiescent" and self._continuable_locked())
            urgency = self._preemption[1].level if task is not None else Urgency.QUEUED
            progress = self._retry_progress[index]
        text = f"#{index} ({self.names[index]}) - {phase}"
        if phase in _TIMED_PHASES:
            text += f"... {int(time.monotonic() - started)}s"
        if progress is not None and phase in {"retrying", "sampling"}:
            # An automatic retry: its wait, and the retried sample.
            failed, attempts = progress
            text += f" ({failed}/{'∞' if attempts is None else attempts})"
        if urgency >= Urgency.IMMEDIATE:
            text += " | steer pending" + urgency_marker(urgency)
        if continuable:
            text += " | /continue resumes its turn"
        return text

    def _continuable_locked(self):
        """Whether /continue applies now (with _changed held): main has no open
        or queued task, and its log stopped inside a turn whose next step would
        be a sample."""
        return (self._open_task is None and self._main_tail is not None
                and self._main_tail.refusal is None
                and all(task.record_id in self._done for task in self._tasks))

    def _is_busy(self, index):
        with self._changed:
            return self._states[index][0] in _ACTIVE_PHASES

    @property
    def board_failed(self):
        return self.service is not None and self.service.board.failed

    @property
    def has_errors(self):
        with self._changed:
            return bool(self._errors) or self.board_failed

    def _error(self, index, message, *, fatal=False):
        with self._changed:
            self._errors.append(message)
            self._fatal = self._fatal or fatal
        self._emit(index, (DisplayItem(message),), "error")
        if fatal:
            # Nothing more can run: stop, and cancel what is in flight.
            self.preempt()

    def _checkpoint(self, index, context, items=()):
        self._phase(index, "saving")
        context.extend(items)
        try:
            self._writers[index].save(context)
        except Exception:
            # Serialization/encoding failures are persistence failures too, not
            # permission to continue from accepted-but-unsaved state.
            raise SaveError("Auto context checkpoint failed; further effects are blocked.") from None

    def _owner(self, index):
        environment = context = model = None
        try:
            args = namespace(self.settings[index], self.catalog, binding=self.bindings[index])
            vars(args).update(self._relay_options)
            if index in self._traces:
                args._debug_trace = self._traces[index]  # invocation only, never saved settings
            args.enable_default_tools = self._enable_default_tools  # launch-only, likewise
            service = self.service
            binding = None if service is None else _Binding(index, service.client(str(index)))
            if index == -1:
                tools = self._watcher_tools.tools() if self._supervising else ()
            elif index == 1 and self._supervising:
                tools = self._yield_tool.tools()
            else:
                tools = () if binding is None else binding.tools()
            environment = self._environment_factory(index, args, tools)
            if not isinstance(environment, Environment):
                raise TypeError("Environment factory must return an Environment.")
            # After the environment: a role without exec_command can't run
            # coldstart compaction, so its compaction_mode loses it.
            config = InteractionConfig.from_namespace(
                args, coldstart_unavailable=self._coldstart_reason(index, environment))
            if config.coldstart_dropped is not None and (index != -1 or self._supervising):
                with self._changed:
                    self._coldstart_dropped[index] = (config.coldstart_dropped[1],
                                                      config.coldstart_unavailable)
            config = config.snapshot()
            # An observe-only watcher is host control: no provider/auth
            # initialization. A supervising watcher runs its own model turns.
            needs_model = index != -1 or self._supervising
            model = self._model_factory(index, args) if needs_model else None
            with self._model_lock:
                self._models[index] = model
            if self._stop.is_set():
                return
            if needs_model and not callable(getattr(model, "sample", None)):
                raise TypeError("Model factory must return a model with sample().")
            current = _instructions(index, self.settings[index],
                                    None if service is None else service.base_url,
                                    supervisor=self._supervising)
            tools_snapshot = Tools(environment.tool_specs)
            with self._changed:
                self._tool_snapshots[index] = tools_snapshot
            if self._resumed:
                context = self._contexts[index]
                self._renderers[index].display_ids.seed(context.items)
                recovered = []
                for call in context.pending_tool_calls():
                    recovered.append(ToolResult(
                        call.call_id,
                        "Result unavailable after restart. This call was not rerun and may already have produced side effects.",
                        success=False,
                    ))
                for call in context.pending_user_tool_calls():
                    recovered.append(UserToolResult(ToolResult(
                        call.call.call_id,
                        "User-tool outcome unavailable after restart. The command was not rerun and may already have produced side effects.",
                        success=False,
                    )))
                notice = Instructions(_RESTART_NOTICE if current is None
                                      else current.text + "\n\n" + _RESTART_NOTICE)
                if tools_snapshot != context.latest_tools():
                    recovered.append(tools_snapshot)
                context.extend((*recovered, notice))
                self._checkpoint(index, context)
            else:
                context = InteractionContext()
                context.extend((Init(model=args.model),
                                *(() if current is None else (current,)),
                                tools_snapshot))
                self._checkpoint(index, context)
            if index == 1 and not self.worker_board:
                self._note_main_tail(context)
            self._phase(index, "quiescent")
            self._ready[index].set()
            if index == -1:
                if self.worker_board:
                    self._watch()
                else:
                    self._supervise(model, environment, config, context)
                return
            cursor = self._baseline
            while not self._stop.is_set():
                source = self._wait_input(index, cursor)
                if source is None or self._stop.is_set():
                    break
                cursor = source.sequence
                if binding is None:
                    self._supervised_job(source, model, environment, config, context)
                else:
                    binding.source = source
                    self._job(index, source, model, environment, config, context, binding)
                    binding.source = None
                self._phase(index, "quiescent")
        except BaseException as exc:
            self._error(index, f"Auto context failed ({type(exc).__name__}); details withheld.", fatal=True)
            if index == 1 and self._channel is not None:
                # Main's loop halted outside a turn; the watcher still observes it.
                self._channel.signal(Yield(
                    context=1, job_id=None, job_text="", kind="failed", resumable=False,
                    reason=type(exc).__name__, revision=0 if context is None else len(context)))
        finally:
            self._ready[index].set()
            try:
                close_model(model)
            except Exception as exc:
                self._error(index, f"Model cleanup failed ({type(exc).__name__}).", fatal=True)
            with self._model_lock:
                self._models.pop(index, None)
            if environment is not None:
                close = getattr(environment, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception as exc:
                        self._error(index, f"Environment cleanup failed ({type(exc).__name__}).", fatal=True)
            self._phase(index, "closed")

    def _wait_input(self, index, cursor):
        """Block for this role's next source after cursor; None once stopping."""
        if self.service is not None:
            return self.service.board.wait_input("user" if index == 1 else "plan", cursor, self._stop)
        with self._changed:
            while not self._stop.is_set():
                if len(self._tasks) > cursor:
                    if index == 1:
                        self._open_task, self._steers = self._tasks[cursor], []
                    return self._tasks[cursor]
                self._changed.wait()
            return None

    def _watch(self):
        """Board-mode watcher: display main's end-of-turn condition only."""
        while True:
            completion = self._watch_queue.get()
            if completion is None:
                return
            with self._changed:
                if completion.record_id in self._watched:
                    continue
                self._emit(-1, (DisplayItem(
                    "[debug] main end-of-turn condition fired: "
                    f"#1 thread={completion.thread_id} source={completion.record_id}",
                    label="debug",
                ),), "debug")
                self._watched.add(completion.record_id)
                self._changed.notify_all()

    def _supervise(self, model, environment, config, context):
        """Watcher owner without the board: drive main as a supervised coroutine."""
        bridge = ThreadPoolExecutor(max_workers=1, thread_name_prefix="auto-yields")
        handle = self._watcher_tools.handle = SupervisedHandle(self._channel, bridge)

        async def decide(yield_):
            # Inline on this owner thread: the watcher's model, tools, and
            # checkpoints stay single-threaded, like every other context.
            return self._decide(yield_, model, environment, config, context)

        def on_fault(fault):
            self._emit(-1, (DisplayItem(_yield_debug(fault.yield_), label="debug"),), "debug")

        try:
            asyncio.run(supervise(handle, decide, on_fault=on_fault))
        except Fault:
            pass  # Propagated: main reports its failure and stops the session.
        finally:
            self._watcher_tools.handle = None
            bridge.shutdown(wait=False)  # No read is in flight once supervise returns.

    def _decide(self, yield_, model, environment, config, context):
        """One watcher decision: a follow-up message for main, or None to release it."""
        self._emit(-1, (DisplayItem(_yield_debug(yield_), label="debug"),), "debug")
        if model is not None and not self._stop.is_set():
            try:
                resume, error = decide(yield_, context, model, environment, config,
                                       _AutoHost(self, -1), self._watcher_tools)
                if error is not None:
                    # The watcher's own failure releases main; it is not main's error.
                    message = (f"Watcher decision failed ({type(error).__name__}); main "
                               "was released. Details withheld.")
                    if isinstance(error, SaveError) or context.pending_tool_calls():
                        self._error(-1, message, fatal=True)
                    else:
                        self._emit(-1, (DisplayItem(message),), "error")
            finally:
                self._phase(-1, "quiescent")
        else:
            resume = None
        if self._stop.is_set():
            resume = None
        verb = "released" if resume is None else "resumed"
        self._emit(-1, (DisplayItem(f"[debug] watcher {verb} main: #1 source={yield_.job_id}",
                                    label="debug"),), "debug")
        return resume

    def _note_main_tail(self, context):
        """Main's owner: record whether /continue applies to main's log now."""
        items = context.items
        tail = turn_tail(items)
        if YieldTool.recorded_in(items):
            refusal = _YIELD_CONTINUE_REFUSAL
        elif not tail.unfinished:
            refusal = (f"Nothing to continue for #1 ({self.names[1]}): {tail.refusal}. "
                       "Enter a new task instead.")
        else:
            refusal = None
        record = _MainTail(refusal, tail.description, _last_request(items) or _NO_REQUEST)
        with self._changed:
            self._main_tail = record

    def _supervised_job(self, source, model, environment, config, context):
        """One user task for main without the board: turns until the watcher releases it.

        The task loop is the supervision module's; auto supplies main's host,
        its yield tool, the follow-up header, steers, and the task's outcome. A
        continued task (/continue) starts with no user message.
        """
        def on_fault(yield_):
            with self._changed:
                self._accepting = False  # A faulted main admits no new tasks.

        if source.continued:
            self._emit(1, (DisplayItem(f"Task {source.record_id} continues main's unfinished "
                                       "turn, without a new message."),), "notice")
        # The chronologically first user message: the raw log keeps it across
        # compaction and restarts; before main's first task, it is this one.
        first = next((message_summary(item) for item in context
                      if isinstance(item, Message) and item.role == "user"), source.content)
        run_supervised_task(
            source.content, context, model, environment, config, _AutoHost(self, 1),
            self._channel, job_id=source.record_id, context_id=1,
            control=self._yield_tool if self._supervising else None,
            follow_up=lambda text: _FOLLOW_UP_HEADER + text,
            steers=self._steer_snapshot, stopping=self._stop.is_set, on_fault=on_fault,
            settle=lambda yield_: self._settle(source, yield_, context),
            waiting_phase="awaiting watcher",
            first_user_text=first, steer_target_text=source.steer_target,
            continued=source.continued, message=source.message,
            attachments=self._enable_experimental_media)

    def _settle(self, source, yield_, context):
        """Record a task's outcome from main's last yield; recovery counts as success."""
        success = yield_ is not None and yield_.kind == "ended"
        if yield_ is not None and yield_.kind == "yielded":
            # Released right after a handoff: not a success, and not an error.
            # Main still waits for a reply to its note: from the user, as a new
            # task (/continue is refused; see _note_main_tail).
            self._emit(1, (DisplayItem("Task incomplete: main handed off with yield and "
                                       "was released without a final answer. Enter a message "
                                       "to reply to main's handoff note (quoted in the "
                                       "watcher's report)."),), "notice")
        elif not success:
            if yield_ is not None and yield_.kind == "stopped":
                message = "Stopped before further effects; prior effects may have occurred."
            else:
                reason = "unknown" if yield_ is None else yield_.reason
                message = f"Task failed ({reason}); effects may have occurred. Details withheld."
            # As before, a fault (or unresolved calls at a stop) stops the session.
            fatal = yield_ is None or (not yield_.resumable and (
                yield_.kind == "failed" or bool(context.pending_tool_calls())))
            self._error(1, message, fatal=fatal)
        self._note_main_tail(context)
        with self._changed:
            self._done[source.record_id] = success
            # Steers main never received: on a release they become one new task
            # (they were additions to one request), in the same locked step, so
            # none is pending once main is quiescent.
            undelivered = [entry for entry in self._steers if not entry[1]]
            self._open_task, self._steers = None, []
            self._preemption[1].take()
            requeued = None
            if undelivered and self._accepting and not self._stop.is_set():
                sequence = len(self._tasks) + 1
                requeued = str(sequence)
                # The texts as typed, for reports; main gets their messages,
                # joined as one prompt's parts are.
                self._tasks.append(_Task(
                    sequence, requeued, "\n\n".join(entry[0] for entry in undelivered),
                    source.content, message=join_user_messages(entry[2] for entry in undelivered)))
            self._changed.notify_all()
        if undelivered:
            many = len(undelivered) > 1
            count = f"{len(undelivered)} steer{'s' if many else ''}"
            self._emit(1, (DisplayItem(
                f"Queued {count} that task {source.record_id} never received "
                f"{'together ' if many else ''}as new task {requeued}."
                if requeued is not None else
                f"Dropped {count} that task {source.record_id} never received."),), "notice")

    def _job(self, index, source, model, environment, config, context, binding):
        """Board-mode job for main or worker (one turn; outcome posted to the board)."""
        success = False
        try:
            if index == 2:
                binding.client.post(source.thread_id, "started", "Worker started this plan.", source.record_id)
            label = "User task" if index == 1 else "Assigned plan from main (#1)"
            user = UserInteraction((Message("user", f"{label}\nBoard thread: {source.thread_id}\nSource record: {source.record_id}\n\n{source.content}"),))
            self._checkpoint(index, context, user.context_items())
            self._emit(index, user.display_items())
            result = self._turn(index, model, environment, config, context)
            if result.kind == "stopped":
                raise _Stopping()  # reported and published below, as before
            final = result.final_text
            if index == 1:
                with self._changed:
                    self._expected_watches.add(source.record_id)
                    self._watch_queue.put(_Completion(source.record_id, source.thread_id))
            binding.client.post(source.thread_id, "answer" if index == 1 else "result",
                                final, source.record_id, success=True)
            success = True
        except Exception as exc:
            message = ("Stopped before further effects; prior effects may have occurred."
                       if isinstance(exc, _Stopping) else
                       f"Task failed ({type(exc).__name__}); effects may have occurred. Details withheld.")
            fatal = (isinstance(exc, SaveError) or self.board_failed or
                     bool(context.pending_tool_calls()))
            self._error(index, message, fatal=fatal)
            try:
                binding.client.post(source.thread_id, "answer" if index == 1 else "result",
                                    message, source.record_id, success=False)
            except BoardError:
                self._error(index, "Outcome could not be published; inspect the saved logs. No automatic retry will run.", fatal=True)
        finally:
            with self._changed:
                self._done[source.record_id] = success
                self._changed.notify_all()

    def _turn(self, index, model, environment, config, context, control=None):
        """One turn of the shared loop on this role's owner thread."""
        return run_turn(context, model, environment, config, _AutoHost(self, index),
                        control=control)

    def _check_running(self):
        if self.board_failed:
            raise BoardError("Board persistence failed; no further effects may start.", 503)
        if self._stop.is_set():
            raise _Stopping()

    def _take_steers(self):
        """Main's undelivered steers' user messages, now marked delivered
        (main's owner thread).

        Their urgency resets in the same step: flushed steers are delivered now.
        """
        with self._changed:
            messages = tuple(entry[2] for entry in self._steers if not entry[1])
            for entry in self._steers:
                entry[1] = True
            self._preemption[1].take()
            return messages

    def _steer_snapshot(self):
        """The open task's steers as typed, for reports: (text, delivered) pairs."""
        with self._changed:
            return tuple((text, delivered) for text, delivered, _ in self._steers)

    def read_submission(self, text):
        """Main's user message for submitted text.

        With --enable-experimental-media, its leading @ references are read
        now, as the CLI reads them, with main's cwd, workspace setting, and
        API; this raises AttachmentError for a bad one. Otherwise, and for
        text without references, it is the text as typed.
        """
        if not self._enable_experimental_media:
            return Message("user", text)
        settings, api = self.settings[1], self.bindings[1].api
        message = parse_user_prompt(
            text, cwd=Path(settings["cwd"]).expanduser().resolve(), enabled=True,
            enable_workspace=settings["enable_workspace"])
        require_media_api(message, api, subject=f"#1 ({self.names[1]}) uses {api}, which")
        return message

    def submit(self, text, *, request_id=None, new_task=False, flush=None, message=None):
        """Submit one user task for main; returns its handle for task_result().

        With the board this posts a fresh user thread (request_id makes an
        uncertain HTTP outcome retryable). Otherwise the task is queued in
        process, which has no uncertain outcome, so request_id is unused.

        While main has an open task, the text steers it instead. ``flush``
        (an Urgency, from /steer, /steer!, and /steer!!) also flushes that
        task's queued steers (see flush_steers); without an open task it
        queues a new task, as plain text does, and the handle says so
        (``unsteered``).

        ``message`` is main's user message for the text, if read already;
        otherwise its attachments are read here (read_submission), before
        anything is queued or flushed, so a bad reference raises
        AttachmentError and changes nothing. Reports quote the text as typed.
        """
        if self._stop.is_set():
            raise BoardError("Auto is not accepting new work.", 503)
        if self.worker_board:
            if self.service is None:
                raise BoardError("Auto is not accepting new work.", 503)
            return self.service.client("user").create_thread(text, request_id=request_id)
        del request_id
        if not isinstance(text, str) or not text.strip():
            raise BoardError("Nonempty content is required.")
        try:
            text.encode("utf-8")
        except UnicodeError:
            # Unencodable text would only fail later, as a fatal checkpoint.
            raise BoardError("Content must be valid UTF-8.") from None
        if message is None:
            message = self.read_submission(text)  # host file reads: not under the lock
        with self._changed:
            if self._stop.is_set() or not self._accepting:
                raise BoardError("Auto is not accepting new work.", 503)
            pending = (sum(task.record_id not in self._done for task in self._tasks)
                       + sum(not entry[1] for entry in self._steers))
            if pending >= _MAX_PENDING_TASKS:
                raise BoardError("Pending work limit reached; request was not accepted.", 429)
            if not new_task and self._open_task is not None:
                # Steer main's open task: delivered right before its next sample.
                self._steers.append([text, False, message])
                posted = {"record_id": self._open_task.record_id, "steer": True}
                if flush is not None:
                    posted["flush"] = self._flush_locked(flush)
                return posted
            sequence = len(self._tasks) + 1
            self._tasks.append(_Task(sequence, str(sequence), text, message=message))
            self._changed.notify_all()
        return {"record_id": str(sequence), **({"unsteered": True} if flush is not None else {})}

    def flush_steers(self, level):
        """/steer, /steer!, or /steer!! alone: have main take its open task's
        queued steers at ``level``; returns what was flushed, for the notice
        (_flush_notice)."""
        if self.worker_board:
            raise BoardError("Steering is not available with the experimental worker/board.")
        with self._changed:
            return self._flush_locked(level)

    def _flush_locked(self, level):
        """Flush main's undelivered steers (with _changed held).

        At Urgency.QUEUED nothing changes; at IMMEDIATE main starts no new
        sample or tool call before it takes them; at PREEMPT it also cancels
        the one in flight where possible. While main awaits the watcher it is
        not in a turn, so this changes nothing: the steers wait for the
        watcher's decision, as today. While main compacts, the steers arrive
        right after the compaction, whatever the level: a steer never skips
        or cancels compaction, since the sample it goes to needs it (the
        flush still applies, in case the compaction just ended). The returned
        level is the urgency in effect, which only rises until the steers are
        delivered.
        """
        level = Urgency(level)
        count = sum(not entry[1] for entry in self._steers)
        task = self._open_task
        if task is None or not count:
            return {"count": 0}
        phase = self._states[1][0]
        awaiting = phase == "awaiting watcher"
        if not awaiting:
            self._preemption[1].flush(level)
            level = max(level, self._preemption[1].level)
        return {"count": count, "record_id": task.record_id, "level": int(level),
                "awaiting": awaiting, "compacting": phase == "compacting"}

    def continue_main(self):
        """Queue a task that continues main's unfinished turn without a new message.

        Applies while main has no open or queued task and its saved log stopped
        inside a turn whose next step would be a sample (not after a final
        answer, and not after a yield, which needs a reply). Otherwise raises
        BoardError with the reason. Returns the task's handle for task_result().
        """
        if self.worker_board:
            raise BoardError("/continue is not available with the experimental worker/board.")
        with self._changed:
            if self._stop.is_set() or not self._accepting:
                raise BoardError("Auto is not accepting new work.", 503)
            if self._open_task is not None:
                raise BoardError(f"Cannot continue: #1 ({self.names[1]}) has an open task "
                                 f"({self._open_task.record_id}); plain text steers it.")
            if any(task.record_id not in self._done for task in self._tasks):
                raise BoardError("Cannot continue: tasks are queued for "
                                 f"#1 ({self.names[1]}).")
            tail = self._main_tail
            if tail is None:
                raise BoardError("Auto is not accepting new work.", 503)
            if tail.refusal is not None:
                raise BoardError(tail.refusal)
            sequence = len(self._tasks) + 1
            self._tasks.append(_Task(sequence, str(sequence), tail.request, continued=True))
            self._changed.notify_all()
        return {"record_id": str(sequence), "continued": True}

    def task_result(self, submitted):
        """None while a submit() handle's task is pending; then its bool outcome.

        With the board this is thread_result() for the posted thread. Without
        it, a task is one main job plus its applicable watch.
        """
        if self.worker_board:
            return self.thread_result(submitted["thread_id"])
        source = submitted["record_id"]
        with self._changed:
            if self._fatal:
                return False
            if not any(task.record_id == source for task in self._tasks):
                raise BoardError("Unknown task.", 404)
            if source not in self._done or (source in self._expected_watches
                                            and source not in self._watched):
                return None
            return self._done[source]

    def thread_result(self, thread_id):
        """None while pending; bool once all jobs and applicable watches settle."""
        if self.service is None:
            raise BoardError("Unknown task thread.", 404)
        # Snapshot done BEFORE records: once main is done its board answer is
        # committed and no further plans may be added. The later board snapshot
        # therefore cannot miss a plan just published by a finishing main.
        with self._changed:
            done = dict(self._done)
            expected, watched = set(self._expected_watches), set(self._watched)
            fatal = self._fatal
        if fatal or self.service.board.failed:
            return False
        sources = [r.record_id for r in self.service.board.records(thread_id) if r.kind in {"user", "plan"}]
        if not sources:
            raise BoardError("Unknown task thread.", 404)
        if not all(key in done for key in sources) or (expected.intersection(sources) - watched):
            return None
        return all(done[key] for key in sources)

    def request_stop(self, level=Urgency.IMMEDIATE, *, unless_stopping=False):
        """Stop the session at ``level``; a lower level than the current one
        does nothing, and so does any level with ``unless_stopping`` once a
        stop was requested (close() uses it, so that /exit stays gentle).

        At every level queued tasks are not run and pending steers are
        dropped. QUEUED (/exit): each context's turn finishes its tool batch
        and ends before its next sample. IMMEDIATE (/exit!, the first Ctrl-C):
        each context's sample or tool call in flight finishes and is saved,
        for every model, and nothing new starts. PREEMPT (/exit!!, a later
        Ctrl-C; see preempt): those operations are also cancelled where
        possible (a Claude relay sample, a command's wait), and every model is
        closed (see _close_models), which also cancels model work outside
        those operations, such as compaction. Outcomes are still saved. Never
        blocks: the cancels and closes run on helper threads.
        """
        level = Urgency(level)
        with self._changed:
            previous = self._stop_level
            if previous is not None and (unless_stopping or level <= previous):
                return
            self._stop_level = level
            self._accepting = False
        # Each context's level first: once _stop is set, the hosts read it.
        for preemption in self._preemption.values():
            preemption.stop(level)
        self._stop.set()
        with self._changed:
            self._changed.notify_all()  # Wakes an idle main waiting for a task.
        if self._channel is not None:
            self._channel.wake()  # Releases a main waiting for the watcher.
        if self.service is not None:
            with self.service.board.changed:
                self.service.board.accepting = False
                self.service.board.changed.notify_all()
        if level >= Urgency.PREEMPT:
            threading.Thread(target=self._close_models, name="auto-close-models",
                             daemon=True).start()

    @property
    def stop_level(self):
        """The stop's level as requested (an Urgency), or None."""
        with self._changed:
            return self._stop_level

    @property
    def preempting(self):
        """True once a stop at PREEMPT was requested."""
        with self._changed:
            return self._stop_level == Urgency.PREEMPT

    def preempt(self):
        """A stop at PREEMPT (see request_stop): /exit!!, a later Ctrl-C, a
        closed terminal, a fatal error, or a failed board."""
        self.request_stop(Urgency.PREEMPT)

    def _close_models(self):
        # Model-only cancellation: closing cancels each model's work in flight
        # (it wakes a parked sampler) and makes it refuse every later request,
        # so a compaction between its summary requests stops too; retiring
        # cancels only a request in flight. A stop at PREEMPT ends the session,
        # so no model is needed again. Host-side effects still finish and
        # checkpoint under their owners before environment cleanup; each owner
        # closes its model again as it exits (closing is idempotent).
        with self._model_lock:
            models = tuple(self._models.values())
        for model in models:
            try:
                close_model(model)
            except Exception:
                self._fatal = True
                self._emit(None, (DisplayItem("Closing a model failed; final cleanup will run."),), "error")

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            try:
                # A stop that waits for the operations in flight, unless one
                # was requested: a gentle /exit stays gentle.
                self.request_stop(unless_stopping=True)
                # Producers finish before the watcher sentinel and HTTP shutdown.
                for index in (1, 2):
                    thread = self._threads.get(index)
                    if thread is not None and thread.ident is not None:
                        thread.join()
                # The yield channel's transport: no yield can follow this sentinel.
                self._watch_queue.put(None)
                watcher = self._threads.get(-1)
                if watcher is not None and watcher.ident is not None:
                    watcher.join()
                if self.service is not None:
                    pending = sum(r.kind in {"user", "plan"} and r.record_id not in self._done
                                  for r in self.service.board.records())
                    if pending:
                        self._emit(None, (DisplayItem(
                            f"Stopped with {pending} queued/unresolved tasks in the saved board; they were not executed or replayed."),),
                            "notice")
                    self.service.close()
                else:
                    # Owners have exited, so every task without an outcome never started.
                    with self._changed:
                        queued = sum(task.record_id not in self._done for task in self._tasks)
                    if queued:
                        self._emit(None, (DisplayItem(
                            f"Stopped with {queued} queued user tasks that were not executed; "
                            "without the board, queued tasks are not saved or replayed."),),
                            "notice")
            finally:
                for index, trace in self._traces.items():
                    trace.close()
                    self._trace_warning(index)
                self._unlock()


def _display_events(session, events):
    # Assistant messages show as markdown, or as written (display.assistant).
    markdown = getattr(session, "display_assistant", DEFAULT_DISPLAY_ASSISTANT) == "markdown"
    items = []
    for event in events:
        if event.index is None:
            items.extend(event.items)
            continue
        context = f"#{event.index} ({session.names[event.index]})"
        for item in event.items:
            if item.label is not None:
                label = f"{context} - {item.label}"
                text = f"[{label}]{item.text[len(item.label) + 2:]}"
            else:
                # Keep raw payload lines intact, including diff headers and
                # code that starts with brackets. This is still one item.
                label = context
                text = f"[{label}]\n{item.text}"
            items.append(DisplayItem(text, is_diff=item.is_diff, label=label,
                                     is_markdown=item.is_markdown and markdown))
    return items


def _print_events(session):
    # Markdown tables fit a terminal's columns; elsewhere they keep their
    # natural widths.
    columns = shutil.get_terminal_size().columns if sys.stdout.isatty() else None
    for item in _display_events(session, session.drain_events()):
        print(safe_display_item(item).render(width=columns), flush=True)


# The event kinds that headless runs print, on stderr.
_NOTICE_KINDS = frozenset({"notice", "error"})


def _print_notices(session):
    """Headless runs: print host notices and errors on stderr, one line each
    with its context, as the CLI's headless mode does; drop the rest (the
    transcript is in the save)."""
    for event in session.drain_events():
        if event.kind not in _NOTICE_KINDS:
            continue
        prefix = "" if event.index is None else f"[#{event.index} ({session.names[event.index]})] "
        for item in event.items:
            print(safe_text(prefix + item.text), file=sys.stderr, flush=True)


def _one_prompt(session, prompt, *, display=True, message=None):
    """Submit one task and wait for its outcome; ``message`` is its user
    message, if read already (see _Session.read_submission)."""
    output = _print_events if display else _print_notices
    output(session)
    submitted = session.submit(prompt, message=message)
    while True:
        output(session)
        result = session.task_result(submitted)
        if result is not None:
            output(session)
            return 0 if result else 1
        time.sleep(0.01)


def _headless(session):
    board = session.service.board
    while not session._stop.is_set() and not board.failed:
        _print_notices(session)
        with board.changed:
            if not session._stop.is_set() and not board.failed:
                board.changed.wait()
    _print_notices(session)
    return 1 if session.has_errors else 0


def _local_command(text, selected, session):
    """Pure navigation/exit dispatch; never submit local slash commands.

    Returns (selected, notices, stop): stop is None, or the Urgency of /exit
    or /quit by its "!"s (see _Session.request_stop). QUEUED is falsy: test
    it with "is not None".
    """
    if "\n" in text or "\r" in text:
        raise ValueError("Local commands must be a single line.")
    words = text.split()
    stop = _exit_level(words)
    if stop is not None:
        return selected, (), stop
    if words == ["/contexts"]:
        summaries = "\n".join(
            ("* " if i == selected else "  ") + session.status(i) for i in session.roles
        )
        return selected, (DisplayItem(summaries),), None
    if words and words[0] == "/context" and len(words) in {1, 2}:
        target = selected
        if len(words) == 2:
            roles = {str(i): i for i in session.roles}
            target = roles.get(words[1].removeprefix("#"))
            if target is None:
                choices = [f"/context {i}" for i in session.roles]
                hint = (" or ".join(choices) if len(choices) == 2
                        else ", ".join(choices[:-1]) + ", or " + choices[-1])
                raise ValueError(f"Use {hint}.")
        return target, (DisplayItem(f"Selected #{target} ({session.names[target]})."),), None
    cancel = command_urgency(words[0], "/cancel") if words else None
    if cancel is not None:
        # The selected context's automatic retries (_Session.cancel_retry).
        if len(words) != 1:
            raise ValueError(f"Usage: /cancel{'!' * cancel} (no arguments; single line).")
        return selected, (DisplayItem(session.cancel_retry(selected, cancel)),), None
    raise ValueError("Use /contexts, /context N, /task, /steer, /continue, /cancel, /exit, or "
                     "/quit (/steer, /cancel, /exit, and /quit take ! or !! to act sooner).")


def _exit_level(words):
    """The level of a lone /exit or /quit, by its "!"s; None otherwise."""
    return command_urgency(words[0], "/exit", "/quit") if len(words) == 1 else None


# The status line while closing, by the stop's level: just its bangs.
_CLOSING_STATUS = {level: "closing" + urgency_marker(level) for level in Urgency}
# What the stop does, shown once when it's requested or raised, with how to
# stop sooner (_stop_hint).
_CLOSING_NOTICE = {
    Urgency.QUEUED: "Closing: stopping before the next sample.",
    Urgency.IMMEDIATE: "Closing (!): waiting for the current work.",
    Urgency.PREEMPT: "Closing (!!): cancelling the current work where possible.",
}


def _stop_hint(level):
    """What a stronger exit would do at ``level``, as a sentence (or nothing)."""
    if level is None or level < Urgency.IMMEDIATE:
        return (" Ctrl-C or /exit! stops sooner; /exit!! also cancels the current work where "
                "possible.")
    if level < Urgency.PREEMPT:
        return " Ctrl-C or /exit!! cancels the current work where possible."
    return ""


def _stop(session, level, notices):
    """Request a stop at ``level``, and say what it does if that raised it."""
    before = session.stop_level
    session.request_stop(level)
    after = session.stop_level
    if after is not None and (before is None or after > before):
        notices.append(DisplayItem(_CLOSING_NOTICE[after] + _stop_hint(after)))


class _InterruptStages:
    """SIGINT like Ctrl-C, for auto's non-interactive modes.

    The first signal stops at IMMEDIATE, like /exit! (the run exits 130), and
    a later one preempts, like /exit!!. The handler only starts a helper
    thread, so no session lock is taken inside a signal handler, and close()
    never sees a KeyboardInterrupt. Outside the main thread no handler can be
    installed, and nothing changes.
    """

    def __init__(self, session):
        self.session, self.count, self._previous = session, 0, None

    def install(self):
        if threading.current_thread() is threading.main_thread():
            self._previous = signal.signal(signal.SIGINT, self._handle)
        return self

    def restore(self):
        if self._previous is not None:
            signal.signal(signal.SIGINT, self._previous)
            self._previous = None

    def _handle(self, signum, frame):
        self.count += 1
        stage = self.session.request_stop if self.count == 1 else self.session.preempt
        threading.Thread(target=stage, name="auto-interrupt", daemon=True).start()


def _posted_notice(session, posted):
    if session.worker_board:
        return f"Posted user thread {posted['thread_id']}."
    if posted.get("continued"):
        return (f"Continuing #1 ({session.names[1]}) as task {posted['record_id']}, "
                "without a new message.")
    if posted.get("steer"):
        if "flush" in posted:
            return _flush_notice(session, posted["flush"])
        return (f"Steer for task {posted['record_id']} of #1 ({session.names[1]}), "
                "delivered before its next sample.")
    if posted.get("unsteered"):
        return ("No open task can take a steer now; queued user task "
                f"{posted['record_id']} for #1 ({session.names[1]}).")
    return f"Queued user task {posted['record_id']} for #1 ({session.names[1]})."


def _flush_notice(session, flushed):
    """The notice for /steer, /steer!, and /steer!! (see _Session._flush_locked)."""
    name = f"#1 ({session.names[1]})"
    if not flushed["count"]:
        return f"No queued steers to flush for {name}."
    task = flushed["record_id"]
    if flushed["awaiting"]:
        return (f"Steers for task {task} of {name} wait for the watcher: main gets them "
                "if the watcher resumes it, and as a new task otherwise.")
    count = flushed["count"]
    steers = f"{count} steer{'s' if count > 1 else ''} for task {task} of {name}"
    if flushed["compacting"]:
        return (f"{steers} queued for its next sample, right after the compaction in progress; "
                "steers never cancel compaction.")
    if flushed["level"] < Urgency.IMMEDIATE:
        them = "them" if count > 1 else "it"
        return (f"{steers} queued for its next sample, after the current tool batch; "
                f"/steer! or /steer!! delivers {them} sooner.")
    if flushed["level"] >= Urgency.PREEMPT:
        return (f"Flushing {steers}: delivered as soon as the current sample or tool call ends; "
                "a sample or command wait is cancelled where possible.")
    return f"Flushing {steers}: delivered once the current sample or tool call finishes."


def _shell_help(session):
    """The interactive shell's first line: its commands, as the CLI shows its own."""
    if session.worker_board:
        return ("pythia.interaction.auto — plain text or /task <text> posts a new user board "
                "thread for main; /contexts, /context N, /cancel, /exit or /quit. /exit waits "
                "for the current tool batch; with ! it waits only for the current operation, "
                "and with !! it also cancels it where possible. /cancel stops automatic retries, "
                "and /cancel!! also cancels the retried attempt in flight. Ctrl-C/Ctrl-D is "
                "/exit!, and a second press /exit!!.")
    return ("pythia.interaction.auto — plain text steers main's open task, or else queues a "
            "new one; /task <text>, /steer [text], /continue, /cancel, /contexts, /context N, "
            "/exit or /quit. /steer and /exit wait for the current tool batch; with ! they wait "
            "only for the current operation, and with !! they also cancel it where possible. "
            "/cancel stops automatic retries, and /cancel!! also cancels the retried attempt in "
            "flight. Ctrl-C/Ctrl-D is /exit!, and a second press /exit!!.")


async def _interactive(session, terminal):
    editor, selected = Editor(), 1
    frame = 0
    pending = None
    submitted_text = None
    retry = None
    closing = None
    notices = [DisplayItem(_shell_help(session))]
    board_failure_shown = False
    try:
        with terminal:
            while True:
                for key in terminal.read_keys():
                    if key.key in {"c-c", "c-d"}:
                        # The first press is /exit!; a later one also cancels
                        # what is in flight (/exit!!).
                        _stop(session, escalated_stop(session.stop_level), notices)
                        if closing is None:
                            closing = asyncio.create_task(asyncio.to_thread(session.close))
                    elif closing is not None:
                        # The editor stays usable, so that a stronger /exit can be typed.
                        if key.key != "c-m":
                            editor = editor.edit(key.key, key.data or "")
                        else:
                            words = editor.text.split()
                            level, current = _exit_level(words), session.stop_level
                            if level is not None and (current is None or level > current):
                                _stop(session, level, notices)
                                editor = Editor()
                            elif level is not None:
                                notices.append(DisplayItem(
                                    f"Already stopping.{_stop_hint(current)}"))
                            elif words:
                                notices.append(DisplayItem(
                                    f"Stopping; input is not accepted.{_stop_hint(current)}"))
                    else:
                        if key.key != "c-m":
                            editor = editor.edit(key.key, key.data or "")
                        elif editor.text.strip():
                            words = editor.text.split(maxsplit=1)
                            new_task = words[0] == "/task"
                            steer = command_urgency(words[0], "/steer")
                            if new_task and len(words) == 1:
                                notices.append(DisplayItem("Usage: /task <text> queues a new task "
                                                           "instead of steering the open one."))
                            elif words[0] == "/continue":
                                text = editor.text
                                if text.strip() != "/continue" or "\n" in text or "\r" in text:
                                    notices.append(DisplayItem(
                                        "Usage: /continue (no arguments; single line)."))
                                elif selected != 1:
                                    notices.append(DisplayItem(
                                        "Switch to /context 1 to continue main. Draft preserved."))
                                elif pending is not None:
                                    notices.append(DisplayItem(
                                        "A submission is still pending. Draft preserved."))
                                else:
                                    try:
                                        posted = session.continue_main()
                                    except BoardError as exc:
                                        notices.append(DisplayItem(str(exc)))
                                    else:
                                        notices.append(DisplayItem(_posted_notice(session, posted)))
                                        editor = Editor()
                            elif steer is not None:
                                # /steer [text] at its level: QUEUED queues the
                                # text as plain text would, and only reports.
                                if selected != 1:
                                    notices.append(DisplayItem(
                                        "Switch to /context 1 to steer main. Draft preserved."))
                                elif session.worker_board:
                                    notices.append(DisplayItem("Steering is not available with "
                                                               "the experimental worker/board."))
                                elif pending is not None:
                                    notices.append(DisplayItem(
                                        "A submission is still pending. Draft preserved."))
                                elif len(words) == 1:
                                    notices.append(DisplayItem(_flush_notice(
                                        session, session.flush_steers(steer))))
                                    editor = Editor()
                                else:
                                    submitted_text, retry = editor.text, None
                                    pending = asyncio.create_task(asyncio.to_thread(
                                        session.submit, words[1], flush=steer))
                            elif editor.text.lstrip().startswith("/") and not new_task:
                                try:
                                    selected, result, quit_ = _local_command(editor.text, selected, session)
                                    notices.extend(result)
                                    editor = Editor()
                                    if quit_ is not None:  # QUEUED (/exit) is falsy
                                        _stop(session, quit_, notices)
                                        closing = asyncio.create_task(asyncio.to_thread(session.close))
                                except ValueError as exc:
                                    notices.append(DisplayItem(str(exc)))
                            elif selected != 1:
                                kind = "user board thread" if session.worker_board else "user task"
                                notices.append(DisplayItem(f"Switch to /context 1 to submit a new {kind}. Draft preserved."))
                            elif pending is not None:
                                notices.append(DisplayItem("A submission is still pending. Draft preserved."))
                            else:
                                submitted_text = editor.text
                                request_id = retry[1] if retry and retry[0] == submitted_text else uuid.uuid4().hex
                                retry = (submitted_text, request_id)
                                text = words[1] if new_task else submitted_text
                                options = {"new_task": True} if new_task else {}
                                pending = asyncio.create_task(asyncio.to_thread(
                                    session.submit, text, request_id=request_id, **options))
                if terminal.closed:
                    # No one is left to press again: stop and cancel at once.
                    if not session.preempting:
                        session.preempt()
                    if closing is None:
                        closing = asyncio.create_task(asyncio.to_thread(session.close))
                if pending is not None and pending.done():
                    try:
                        posted = pending.result()
                        notices.append(DisplayItem(_posted_notice(session, posted)))
                        retry = None
                        if editor.text == submitted_text:
                            editor = Editor()
                    except Exception as exc:
                        if session.worker_board:
                            notice = "Board submission failed or is uncertain. Retry the unchanged draft to reuse its request ID."
                        else:
                            # An in-process rejection is certain; its reason is host
                            # text (an attachment's names the reference, never content).
                            reason = (str(exc) if isinstance(exc, (BoardError, AttachmentError))
                                      else "Submission failed.")
                            notice = f"Task was not queued: {reason.rstrip('.')}. Draft preserved."
                        notices.append(DisplayItem(notice))
                    pending = None
                notices.extend(_display_events(session, session.drain_events()))
                if session.board_failed and not board_failure_shown:
                    session.preempt()
                    notices.append(DisplayItem("Use /quit to close the failed session."))
                    board_failure_shown = True
                if closing is None:
                    status = session.status(selected)
                else:
                    level = session.stop_level
                    status = _CLOSING_STATUS[Urgency.IMMEDIATE if level is None else level]
                busy = (session._is_busy(selected) or pending is not None
                        or (closing is not None and not closing.done()))
                prompt = f"{_SPINNER[(frame // 16) % len(_SPINNER)]}> " if busy else ":> "
                terminal.render(editor, status, tuple(notices), prompt)
                notices.clear()
                if closing is not None and closing.done():
                    closing.result()
                    break
                frame += 1
                await asyncio.sleep(_FRAME_INTERVAL)
    finally:
        session.request_stop()
        try:
            if pending is not None:
                try:
                    await asyncio.shield(pending)
                except Exception:
                    pass
        finally:
            await asyncio.shield(asyncio.to_thread(session.close))
    return 1 if session.has_errors else 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    session = None
    interrupts = None
    exit_code = 1
    try:
        catalog = frontend_catalog(args)
        if args.list_models:
            print(render_model_catalog(catalog))
            return 0
        args.prompt = load_prompt(args)
        if not 0 <= args.board_port <= 65535:
            raise ValueError("board-port must be between 0 and 65535.")
        if not args.enable_experimental_worker_board:
            # Non-default board options would otherwise be silently ignored.
            if args.board_port != 0 or not args.enable_board_auth:
                raise ValueError("--board-port and --enable-board-auth require "
                                 "--enable-experimental-worker-board.")
            if args.headless and args.prompt is None:
                raise ValueError("--headless without --prompt or --prompt-file requires "
                                 "--enable-experimental-worker-board, whose board accepts tasks.")
        if args.watcher_observe_only and args.enable_experimental_worker_board:
            raise ValueError("--watcher-observe-only does not apply with "
                             "--enable-experimental-worker-board.")
        if args.enable_experimental_media and args.enable_experimental_worker_board:
            # Board threads are text, and other local clients post tasks over
            # HTTP: the host never reads files that their text names.
            raise ValueError("--enable-experimental-media does not apply with "
                             "--enable-experimental-worker-board.")
        board = args.enable_experimental_worker_board
        if args.worker_model is not None and not board:
            raise ValueError("--worker-model requires --enable-experimental-worker-board.")
        if args.watcher_model is not None and (board or args.watcher_observe_only):
            raise ValueError("--watcher-model has no effect: the watcher runs no model with "
                             "--enable-experimental-worker-board or --watcher-observe-only.")
        if args.prompt is not None and not args.prompt.strip():
            raise ValueError("prompt must not be empty.")
        if (not args.headless and args.prompt is None and not args.print_config
                and (os.name != "posix" or not sys.stdin.isatty() or not sys.stdout.isatty())):
            raise ValueError(
                "Interactive auto requires a POSIX terminal; use --prompt for one-shot mode "
                "or --headless to run without a TTY."
            )
        overrides = {k: v for k, v in vars(args).items() if k in DEFAULTS}
        roles = (1, 2, -1) if board else (1, -1)
        # Only roles that run a model take catalog defaults and need credentials.
        sampling = (1, 2) if board else (1,) if args.watcher_observe_only else (1, -1)
        role_models = {index: name for index, name in (
            (1, args.main_model), (-1, args.watcher_model), (2, args.worker_model),
        ) if name is not None}
        role_defaults = {ROLE_INDEX[role]: name for role, name in catalog.auto_models.items()
                         if ROLE_INDEX[role] in sampling}
        if catalog.default_model is not None:
            role_defaults.setdefault(ROLE_INDEX["main"], catalog.default_model)
        save_path = Path(args.save).expanduser().absolute()
        saved = None
        if args.resume and save_path.exists():
            saved = load_saved_config(save_path / "config.json")
        settings = resolve_config(args.context_config, overrides, saved=saved, catalog=catalog,
                                  role_models=role_models, role_defaults=role_defaults,
                                  roles=roles)
        settings.relay_options = {name: getattr(args, name) for name in CLAUDE_RELAY_FIELDS
                                  if getattr(args, name, None) is not None}
        settings.messages_options = {name: getattr(args, name) for name in MESSAGES_FIELDS
                                     if getattr(args, name, None) is not None}
        settings.http_options = {name: getattr(args, name) for name in HTTP_FIELDS
                                 if getattr(args, name, None) is not None}
        settings.error_retry_options = {name: getattr(args, name)
                                        for name in ERROR_RETRY_OPTION_FIELDS
                                        if getattr(args, name, None) is not None}
        settings.chat_completions_options = {name: getattr(args, name)
                                             for name in CHAT_COMPLETIONS_FIELDS
                                             if getattr(args, name, None) is not None}
        settings.gemini_interactions_options = {name: getattr(args, name)
                                                for name in GEMINI_INTERACTIONS_FIELDS
                                                if getattr(args, name, None) is not None}
        if args.print_config:
            for index in roles:
                binding = namespace(settings[index], catalog).model_binding
                line = _role_summary(index, settings[index], binding,
                                     settings.sources.get(index), index in sampling)
                if index in sampling:
                    line += "; " + _timeout_summary(settings[index], binding,
                                                    settings.relay_options)
                    line += "; " + _compaction_summary(index, settings[index], catalog,
                                                       args.enable_default_tools)
                print(line)
            print(json.dumps(saved_document({i: settings[i] for i in roles}, settings.sources),
                             indent=2, ensure_ascii=False))
            return 0
        _check_credentials(settings, sampling, catalog)
        session = _Session(save_path, settings, board_port=args.board_port,
                           resume=args.resume, enable_board_auth=args.enable_board_auth,
                           debug_save_model_binding=args.debug_save_model_binding,
                           debug_raw_tool_call_ids=args.debug_raw_tool_call_ids,
                           debug_trace=args.debug_trace,
                           enable_experimental_worker_board=args.enable_experimental_worker_board,
                           watcher_observe_only=args.watcher_observe_only,
                           enable_default_tools=args.enable_default_tools,
                           enable_experimental_media=args.enable_experimental_media,
                           display_assistant=(args.display_assistant or catalog.display.assistant
                                              or DEFAULT_DISPLAY_ASSISTANT))
        # The prompt's attachments, before start() creates the save: a bad @
        # reference fails here and leaves no save directory behind, which a
        # corrected command would then refuse without --resume.
        prepared = (session.read_submission(args.prompt)
                    if args.prompt is not None and args.enable_experimental_media else None)
        session.start()
        session._trace_to_events = not args.headless and args.prompt is None
        if args.enable_experimental_worker_board:
            if not args.enable_board_auth:
                print("Warning: board authentication is disabled; local clients can read board data "
                      "and submit tasks that may run unsandboxed tools.", file=sys.stderr, flush=True)
            print(f"Board: {session.service.base_url}/README.md", flush=True)
        if args.prompt is not None or args.headless:
            interrupts = _InterruptStages(session).install()
        if args.prompt is not None:
            exit_code = _one_prompt(session, args.prompt, display=not args.headless,
                                    message=prepared)
        elif args.headless:
            exit_code = _headless(session)
        else:
            exit_code = asyncio.run(_interactive(session, PosixTerminal(sys.stdin, sys.stdout)))
    except KeyboardInterrupt:
        exit_code = 130
    except Exception as exc:
        # Config errors contain no credential values; unexpected provider/runtime
        # exceptions are deliberately not stringified here.
        detail = (str(exc) if isinstance(exc, (ValueError, BoardError, FileExistsError, _StartupError))
                  else type(exc).__name__)
        print(safe_text(f"auto failed: {detail}"), file=sys.stderr)
    finally:
        try:
            if session is not None:
                session.close()
                try:
                    # Headless runs print only notices and errors, on stderr.
                    (_print_notices if args.headless else _print_events)(session)
                except (OSError, ValueError):
                    exit_code = 1 if exit_code == 0 else exit_code
        finally:
            if interrupts is not None:
                interrupts.restore()
                if interrupts.count:
                    exit_code = 130
    return 1 if exit_code == 0 and session.has_errors else exit_code


if __name__ == "__main__":
    raise SystemExit(main())
