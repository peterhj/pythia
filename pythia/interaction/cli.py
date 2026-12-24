"""Caller-owned interaction loop with a scrollback POSIX terminal shell.

Run with ``python3 -m pythia.interaction.cli``. ``--headless`` runs one explicit
task without a terminal. Line-shell input and active-effect interruption are
deliberately deferred.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextvars
import functools
from collections import deque
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextlib import nullcontext
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from datetime import datetime
from datetime import time as day_time
from datetime import timedelta
import importlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import uuid
import warnings
from typing import Callable
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

from ._account_http import default_account_opener
from ._cli_afk import Afk
from ._cli_afk import RULE_COMMANDS
from ._cli_afk import SOURCES as AFK_SOURCES
from ._cli_auto import Auto
from ._cli_editor import Editor
from ._cli_editor import safe_text
from ._cli_save import CliSave
from ._cli_save import CliSaveWriter
from ._cli_save import NO_MIGRATION_OPTION
from ._cli_save import check_cli_save
from ._cli_save import cli_save_exists
from ._cli_save import prepare_cli_save
from ._cli_save import private_dir as cli_save_private_dir
from ._cli_save import resume_cli_save
from ._cli_save import save_prefix as cli_save_prefix
from ._cli_terminal import PosixTerminal
from ._debug_trace import DebugTrace
from ._oauth_login import LoginUnavailable
from ._prompt import load_prompt
from ._save_lock import SaveLock
from ._save_lock import adopt as adopt_save_lock
from ._save_lock import describe as describe_save_holder
from ._save_lock import holder as save_lock_holder
from ._save_lock import take as take_save_lock
from ._screen import AUTO_SEED_PROMPT
from ._screen import DETACH_ERROR_ENV
from ._screen import ScreenError
from ._screen import attach_screen
from ._screen import find_screen
from ._screen import format_interaction_screens
from ._screen import list_screens
from ._screen import parser_value_options
from ._screen import screen_name_for
from ._screen import start_detached
from ._screen import strip_detach_flags
from .codex_auth import CodexAuthUnavailable
from .compaction import CompactionError
from .compaction import CompactionResult
from .compaction import NothingToCompact
from .compaction import coldstart_unavailable
from .compaction import compaction_log
from .compaction import create_default_compactor
from .compaction import run_compaction
from .context import InteractionContext
from .default_environment import DefaultEnvironment
from .display import DisplayItem
from .display import InteractionItemRenderer
from .display import ToolCallDisplayIds
from .display import message_summary
from .display import render_interaction_items
from .environment import Environment
from .items import CompactionMetadata
from .items import ContextPrefix
from .items import Init
from .items import Instructions
from .items import Tools
from .items import InteractionItem
from .items import Message
from .items import ModelFailure
from .items import ModelSampleBoundary
from .items import OpaqueCompaction
from .items import Reasoning
from .items import ToolCall
from .items import ToolResult
from .items import SampleMetadata
from .items import TurnSummary
from .items import UserInteractionBoundary
from .items import UserToolCall
from .items import UserToolResult
from .media import AttachmentError
from .media import MEDIA_APIS
from .media import parse_user_prompt
from .media import require_media_api
from .media import split_leading_references
from .media_tool import MediaTool
from .media_tool import Outbox
from .loop import Interrupt
from .loop import Icron
from .loop import IcronError
from .loop import IcronLimits
from .loop.icron import code_origin
from .loop import auto_retry_policy
from .loop import Preemption
from .loop import Steer
from .loop import TurnHost
from .loop import Urgency
from .loop import command_urgency
from .loop import escalated_stop
from .loop import run_turn
from .loop import urgency_marker
from .loop import turn_yield
from .loop.icron import Job as IcronJob
from .loop.icron import log_state as icron_log_state
from .loop.tail import describe_tail
from .loop.tail import turn_tail
from .model import Model
from .model import ModelAuthenticationError
from .model import ModelError
from .model import ModelTimeoutError
from .model import RetryState
from .model import SampleParams
from .model import close_model
from .model_config import DEFAULT_SAVE_PREFIX
from .model_config import _boolean_argument
from .model_config import build_model
from .model_config import build_parser
from .model_config import google_search_warning
from .model_config import initial_model_name
from .model_config import resolve_save_path
from .model_config import supports_account_services
from .model_config import supports_login
from .model_config import frontend_catalog, prepare_namespace, render_model_catalog
from .model_catalog import AfkDefaults
from .model_catalog import afk_rules_error
from .model_catalog import parse_afk_when
from ._model_binding_debug import save_debug_model_bindings
from .registry import Registry
from .registry import RegistryError
from .registry import default_registry_path
from .registry import ensure_registry_dir
from .registry import key_of
from .registry import registry_path
from .registry import render_roots
from .registry import save_prefix_of
from .registry import validate_session_name
from .runtime_config import ConfigError
from .runtime_config import DEFAULT_TOOL_APPROVAL_UI_COUNTDOWN_SECONDS
from .runtime_config import InteractionConfig
from .runtime_config import MAX_TOOL_APPROVAL_AUTO_SECONDS
from .runtime_config import MAX_TOOL_APPROVAL_UI_COUNTDOWN_SECONDS
from .runtime_config import MIN_TOOL_APPROVAL_AUTO_SECONDS
from .runtime_config import MIN_TOOL_APPROVAL_UI_COUNTDOWN_SECONDS
from .runtime_config import RENAMED_CONFIG_KEYS
from .runtime_config import parse_config_literal
from .runtime_config import tool_approval_auto_applies
from .runtime_config import tool_approval_ui_countdown_applies
from .save import interaction_item_from_dict
from .save import interaction_item_to_dict
from .save import InteractionSaveWriter
from .save import PUBLIC_LOG_REASONING
from .user import UserInteraction
from .user_tools import UserToolIntent
from .user_tools import create_user_environment
from .user_tools import parse_user_tool
from .user_tools import run_config
from .aci import ACI_VERSION
from .hydrogen_google_search import HELIUM_MODEL_SELECTOR
from .hydrogen_google_search import HELIUM_NAME as HELIUM_GOOGLE_SEARCH_NAME
from .hydrogen_google_search import HELIUM_OPTION as HELIUM_GOOGLE_SEARCH_OPTION
from .hydrogen_google_search import NAME as HYDROGEN_GOOGLE_SEARCH_NAME
from .hydrogen_google_search import HydrogenGoogleSearch
from .hydrogen_google_search import HydrogenGoogleSearchConfig
from .hydrogen_google_search import hydrogen_google_search_help
from .hydrogen_google_search import prepare_hydrogen_google_search
from .mail import MailService
from .mail import mail_help
from .mail import mail_path
from .migrate_home import maybe_migrate as maybe_migrate_home
from .services import SERVICES_NAME
from .services import SERVICES_SENTENCE
from .services import Service
from .services import ServiceContext
from .services import Services
from .services import build_motd
from .services import motd_path
from .toolsets import TOOLSET_NAMES
from .toolsets import resolve_toolset
from .toolsets import toolset_argument
from .ui_tool import TOOL_NAME as UI_TOOL_NAME
from .ui_tool import UiPlugin
from .ui_tool import UiTool
from .ui_tool import load_ui_plugin
from .wiki import Wiki
from .wiki import wiki_help
from .wiki import wiki_path


FRAME_INTERVAL = 1 / 128
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_MAX_PENDING_QUERIES = 8
# The status line while closing, by the stop's level: just its bangs.
_CLOSING_STATUS = {level: "closing" + urgency_marker(level) for level in Urgency}
# What the stop does, shown once when the user asks for it or raises it while
# work runs, with how to stop sooner (_UIState._stop_hint).
_CLOSING_NOTICE = {
    Urgency.QUEUED: "Closing: stopping before the next sample.",
    Urgency.IMMEDIATE: "Closing (!): waiting for the current operation.",
    Urgency.PREEMPT: "Closing (!!): cancelling the current operation where possible.",
}
# The result of a tool call that /reboot! or /reboot!! kept from starting.
REBOOT_SKIPPED_OUTPUT = "Not executed: the user rebooted the CLI before this call started."
# The label of a steer's queue item (_steer_item).
_STEER_LABEL = "user (steer)"
_APPROVAL_YES = frozenset(("/yes", "/y"))
_APPROVAL_NO = frozenset(("/no", "/n"))
# /hold stops a call's auto-approval timer (tool_approval_auto_seconds).
_APPROVAL_HOLD = "/hold"
_TOOL_NOT_APPROVED_OUTPUT = "Tool call not approved."
_TOOL_APPROVAL_REFUSAL = (
    "Only /yes or /no is accepted while a tool call awaits approval."
)
_TOOL_APPROVAL_TIMER_REFUSAL = (
    "Only /yes, /no or /hold is accepted while a tool call awaits approval."
)
_TOOL_APPROVAL_STOPPED_OUTPUT = (
    "Not executed: the stop arrived before the tool call was approved."
)
_TOOL_APPROVAL_STEER_OUTPUT = (
    "Not executed: a steer arrived before the tool call was approved."
)
_TOOL_APPROVAL_REBOOT_OUTPUT = (
    "Not executed: a reboot was requested before the tool call was approved."
)
# The countdown after a ui call's approval (tool_approval_ui_countdown_seconds),
# which is modal too, and ends without the call as approval does.
_TOOL_COUNTDOWN_REFUSAL = (
    "Only /yes or /no is accepted while an approved tool call counts down."
)
_TOOL_COUNTDOWN_STOPPED_OUTPUT = (
    "Not executed: the stop arrived during the countdown after the tool call's approval."
)
_TOOL_COUNTDOWN_STEER_OUTPUT = (
    "Not executed: a steer arrived during the countdown after the tool call's approval."
)
_TOOL_COUNTDOWN_REBOOT_OUTPUT = (
    "Not executed: a reboot was requested during the countdown after the tool call's "
    "approval."
)
_TOOL_APPROVAL_AUTO_LAUNCH_ERROR = (
    "--tool-approval-auto-seconds applies only with --require-tool-approval."
)
# --icron-timing chose how repeats met a running turn, for a day: now they
# always reach it at each firing. A restart reruns its command line, so the
# option is still read, and ignored.
_ICRON_TIMING_GONE = ("Note: --icron-timing is gone, and ignored: repeating messages reach a "
                      "running turn at each firing.")
_TOOL_APPROVAL_UI_COUNTDOWN_LAUNCH_ERROR = (
    "--tool-approval-ui-countdown-seconds applies only with "
    "--enable-experimental-ui-plugin and --require-tool-approval."
)
_TOOL_APPROVAL_HEADLESS_ERROR = (
    "--require-tool-approval requires the interactive CLI; "
    "headless has no /yes or /no input."
)
# --require-tool-approval=exec: approval for every model tool call but those of
# these tools, which act only on the conversation (update_plan records a plan).
_APPROVAL_EXEC = "exec"
_APPROVAL_EXEMPT_IN_EXEC = frozenset(("update_plan",))


@dataclass(frozen=True, eq=False)
class _RetryIntent:
    """Identity ticket for one live sampling failure, never model input."""


@dataclass(frozen=True, eq=False)
class _ContinueIntent:
    """/continue: sample the saved context without a user message; never model input.

    It also samples when the log ends with /compact's coldstart pointer, even
    after a finished turn (_ends_with_coldstart_compact): the model then
    follows the pointer. /compact queues one for that itself (_follow_pointer),
    as does a cancelled reboot that was to follow it (_reboot_ready).

    ``by_user`` is true for the user's /continue, which is recorded when it
    starts its turn; the CLI's own continuations are not.
    """

    by_user: bool = False


@dataclass(frozen=True, eq=False)
class _WakeIntent:
    """icron's due wake-ups, queued as text the user typed then would be.

    One marker stands for every due wake-up: a running turn takes it as a
    steer, and otherwise it starts a turn, both with icron's message (see
    _take_interrupt and the outer loop). It isn't the user's input: it never
    counts toward the queue's limit or its counts (_queued_input).
    """


@dataclass(frozen=True, eq=False)
class _Submission:
    """Submitted text and its user message, read when Enter accepted the text.

    ``steers`` is false for ``/task <text>``: a running turn never takes it as
    a steer, so it becomes the next query, and text typed after it queues
    behind it (a steer never overtakes input queued before it). ``was_steer``
    records actual acceptance as a steer, not just eligibility: if the turn
    ends first, its undelivered steers start one follow-up together.
    """

    text: str
    message: Message
    steers: bool = True
    was_steer: bool = False


def _steer_item(submission: _Submission) -> DisplayItem:
    """A steer's queue item, shown when the steer is accepted: its text as
    typed, under ``[user (steer)]``. Display only: the steer's ``[user]``
    message shows, and is logged, when the running turn takes it."""
    text = submission.text.rstrip("\r\n")
    return DisplayItem(f"[{_STEER_LABEL}] {text}", label=_STEER_LABEL)


@dataclass(frozen=True, eq=False)
class _RecordEntry:
    """A command's record, waiting for a safe point to log it: a running
    turn's next interrupt point (_take_interrupt), the end of a turn
    (_write_leading_records), or at once between turns. Records stay ahead of
    the rest of the queue, in the order they came (_queue_front). An exit
    drops it. It isn't the user's input: it never counts toward the queue's
    limit or its counts (_queued_input).

    A /steer's record (``flushed``) stands in front of the steers it flushed:
    its call and result show when it's logged, where its steers take effect,
    and its result says whether the turn took them. A /config change's record,
    or a /cancel's, has its ``result`` already, and showed when it was typed:
    the command took effect then (_UIState._config_command, _cancel_command).
    """

    call: UserToolCall
    flushed: int = 0  # a /steer's: the steers queued when the command was accepted
    result: Optional[UserToolResult] = None  # a /config change's or a /cancel's

    def record(self, *, delivered: bool) -> tuple:
        """Its ``(call, result)``; a /steer's says whether its steers were delivered."""
        if self.result is not None:
            return (self.call, self.result)
        return _steer_record(self, delivered=delivered)


@dataclass
class _Reboot:
    """A requested reboot: the CLI restarts on the current code (see _reboot_ready).

    ``cause`` is "/reboot", or "coldstart" for a coldstart compaction with
    compaction_coldstart_reboot. ``continues`` is set once the reboot ends a
    running turn, which the restarted CLI then continues. ``pointer`` is set
    for /compact's coldstart compaction: the restarted CLI then has the model
    follow the pointer at once (_rebooted_goes_on). ``ready`` is set once the
    session shuts down for it.
    """

    cause: str
    continues: bool = False
    pointer: bool = False
    ready: bool = False
    # /reboot! and /reboot!! (Urgency.IMMEDIATE, PREEMPT) end a running turn
    # sooner, as /exit! and /exit!! would; a coldstart reboot is QUEUED.
    urgency: Urgency = Urgency.QUEUED
    # The calls of the /reboot commands that requested it or raised its
    # level, logged and shown with its outcome (_reboot_ready). An exit drops
    # them. A coldstart reboot that no command asked for has none.
    calls: list = field(default_factory=list, compare=False)


@dataclass(frozen=True)
class _Rebooted:
    """What a restarted CLI (--rebooted) carries over from the process it replaced.

    ``cause`` is that process's _Reboot.cause, and None when the state was
    lost (``warning`` says why): then nothing else carries over. The restarted
    CLI works out _Reboot.pointer from the cause and the save.
    """

    cause: Optional[str] = None
    continues: bool = False
    config: dict = field(default_factory=dict)  # the /config changes: key -> value
    draft: Editor = field(default_factory=Editor)
    queue: tuple = ()  # queued input, as _Submission, UserToolIntent, and _ContinueIntent
    exit_code: int = 0
    warning: Optional[str] = None
    # AFK, as Afk.freeze carried it: if it was on, since, due, and until, and
    # its text; the trigger's state; and what couldn't be read, if anything.
    afk: Optional[dict] = None
    afk_text: Optional[str] = None
    autoafk: Optional[dict] = None
    auto: Optional[dict] = None  # auto mode, if it was on (Auto.freeze)
    afk_warning: Optional[str] = None


def _plain_message(text: str) -> Message:
    return Message("user", text)


# The clock of tool approval's timers (_ToolApproval); tests replace it.
_approval_clock = time.monotonic


class _ToolApproval:
    """One tool call awaiting its interactive approval decision, with tool
    approval's two timers, in seconds (_CliHost._approval_timers):

    - ``auto``: a call that gets no answer is approved when it ends, as /yes
      would approve it (``auto_approve``). /hold stops it (``hold``), and so
      does an answer.
    - ``countdown``: an approved call then waits before it runs. It runs
      when the countdown ends, or at a second /yes, and /no withdraws the
      approval.

    The event loop thread answers (``answer``, ``hold``); the context thread
    waits (``wait``), approves at the timer's end, and reads where the call
    stands (``stage``). The timers read ``_approval_clock``.
    """

    def __init__(self, call: ToolCall, auto: Optional[int] = None,
                 countdown: Optional[int] = None) -> None:
        self.call = call
        self.auto = auto
        self.countdown = countdown
        self._changed = threading.Event()  # an answer since the last wait
        self._lock = threading.Lock()
        self._approved: Optional[bool] = None
        self._automatic = False  # approved by the timer, not by /yes
        self._reason: Optional[str] = None
        # When the call is approved without an answer: the prompt's time plus
        # auto, until an answer or /hold.
        self._auto_deadline: Optional[float] = (
            None if auto is None else _approval_clock() + auto)
        # When the countdown ends, once an approval started it.
        self._deadline: Optional[float] = None

    def answer(self, approved: bool, reason: Optional[str] = None) -> Optional[str]:
        """Record an answer, and say what it did: "approved", "denied",
        "counting" (/yes started the countdown), "now" (/yes during the
        countdown: the call runs now) or "withdrawn" (/no during it); None
        when the call was already decided."""
        with self._lock:
            stage = self._stage_locked()
            if stage in ("approved", "denied"):
                return None
            self._approved = approved
            self._reason = None if approved or not reason else reason
            self._auto_deadline = None
            if stage == "counting":
                done = "now" if approved else "withdrawn"
                if approved:
                    self._deadline = _approval_clock()  # the countdown ends now
                else:
                    self._automatic = False
            elif approved and self.countdown is not None:
                self._deadline = _approval_clock() + self.countdown
                done = "counting"
            else:
                done = "approved" if approved else "denied"
        self._changed.set()
        return done

    def auto_approve(self) -> Optional[str]:
        """Once the auto-approval timer has ended, approve the call as /yes
        would, and say what that did: "approved", or "counting" for a call
        that counts down. None while the timer runs, and without one: no
        timer, an answer, or /hold."""
        with self._lock:
            now = _approval_clock()
            if (self._approved is not None or self._auto_deadline is None
                    or now < self._auto_deadline):
                return None
            self._approved, self._automatic, self._auto_deadline = True, True, None
            if self.countdown is None:
                done = "approved"
            else:
                self._deadline = now + self.countdown
                done = "counting"
        self._changed.set()
        return done

    def hold(self) -> Optional[str]:
        """/hold: stop the auto-approval timer, so that the call waits for an
        answer. Say what that did: "held"; "untimed" when no timer runs (none,
        or held already); "counting" during the countdown, which can't be
        held; None when the call was decided."""
        with self._lock:
            stage = self._stage_locked()
            if stage == "counting":
                return "counting"
            if stage != "awaiting":
                return None
            if self._auto_deadline is None:
                return "untimed"
            self._auto_deadline = None
        self._changed.set()
        return "held"

    def _stage_locked(self) -> str:
        if self._approved is None:
            return "awaiting"
        if not self._approved:
            return "denied"
        if self._deadline is not None and _approval_clock() < self._deadline:
            return "counting"
        return "approved"

    def stage(self) -> str:
        """Where the call stands: "awaiting" an answer, "counting" down after
        its approval, "approved" (it runs), or "denied"."""
        with self._lock:
            return self._stage_locked()

    def seconds_left(self) -> Optional[int]:
        """The countdown's whole seconds left, rounded up, from the approval
        until the call runs (0 once it ended); None without a countdown under
        way."""
        with self._lock:
            if self._approved is not True or self._deadline is None:
                return None
            return max(0, math.ceil(self._deadline - _approval_clock()))

    def auto_seconds_left(self) -> Optional[int]:
        """The auto-approval timer's whole seconds left, rounded up (0 once it
        ended); None while no timer runs."""
        with self._lock:
            if self._approved is not None or self._auto_deadline is None:
                return None
            return max(0, math.ceil(self._auto_deadline - _approval_clock()))

    @property
    def automatic(self) -> bool:
        """Whether the timer approved the call, rather than /yes."""
        with self._lock:
            return self._approved is True and self._automatic

    @property
    def answered(self) -> bool:
        with self._lock:
            return self._approved is not None

    @property
    def approved(self) -> bool:
        """The recorded decision, which a countdown keeps; read only after
        ``answered``."""
        with self._lock:
            return self._approved is True

    @property
    def denial_reason(self) -> Optional[str]:
        """The optional ``/no`` reason; read only after ``answered``."""
        with self._lock:
            return self._reason

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait up to ``timeout`` seconds, and no later than the running
        timer's end, for an answer since the last wait; True if one came."""
        with self._lock:
            end = (self._auto_deadline if self._approved is None
                   else self._deadline if self._approved else None)
            if end is not None and timeout is not None:
                timeout = max(0.0, min(timeout, end - _approval_clock()))
        if not self._changed.wait(timeout):
            return False
        self._changed.clear()
        return True


def _already_decided(approval: _ToolApproval) -> str:
    """The answer to /yes, /no or /hold for a call that was decided."""
    if approval.automatic:
        return f"Tool call {approval.call.name!r} was already approved automatically."
    return "This tool call already has an approval decision."


def _reads_no_files(text: str) -> bool:
    return False


@dataclass
class _UIState:
    editor: Editor = field(default_factory=Editor)
    pending: deque[Union[_Submission, UserToolIntent, _RetryIntent, _ContinueIntent,
                         _WakeIntent, _RecordEntry]] = field(default_factory=deque)
    retry: Optional[_RetryIntent] = None
    headless: bool = False
    displays: deque[DisplayItem] = field(default_factory=deque)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    closing: bool = False
    ready: bool = False
    persistence_failed: bool = False
    phase: str = "starting"
    phase_started: float = field(default_factory=time.monotonic)
    exit_code: int = 0
    auth_required: bool = False
    auth_notice: str = "Model authentication needed; use /login."
    bound_account_id: Optional[str] = None
    login_cancel: threading.Event = field(default_factory=threading.Event)
    transient: queue.Queue[tuple[str, str]] = field(default_factory=lambda: queue.Queue(maxsize=8))
    active_user_call: Optional[str] = None
    require_tool_approval: Union[bool, str] = False  # False, True, or _APPROVAL_EXEC
    pending_tool_approval: Optional[_ToolApproval] = None
    # How the model's items show (_cli_renderer).
    renderer: InteractionItemRenderer = field(
        default_factory=lambda: InteractionItemRenderer(display_ids=ToolCallDisplayIds()),
        repr=False,
    )
    trace: Optional[DebugTrace] = None
    active_model: object = field(default=None, repr=False)
    # True while a model turn runs that started with nothing queued: plain text
    # submitted then steers it. Otherwise it queues behind the older input.
    turn_active: bool = False
    # Submitted text -> its user message, raising AttachmentError; the outer
    # loop sets it from the launch options. reads_files tells whether that
    # reads files (leading @ references with experimental media).
    read_query: Callable[[str], Message] = field(default=_plain_message, repr=False)
    reads_files: Callable[[str], bool] = field(default=_reads_no_files, repr=False)
    # A draft whose files are being read, on a helper thread: it stays in the
    # editor, and Enter queues nothing else until it is queued or rejected.
    reading: Optional[str] = None
    # Flushed steers (/steer!, /steer!!) and stops reach the running turn
    # here, from the event loop; the context thread checks it.
    preemption: Preemption = field(default_factory=Preemption, repr=False)
    # The stop's level once one is requested (closing is then true): QUEUED
    # for /exit, IMMEDIATE for /exit! or a first Ctrl-C, PREEMPT for /exit!!
    # or a later one. It is the context's level, which steers flushed before
    # the stop raise to IMMEDIATE (see Preemption.stop). It only rises.
    stop_level: Optional[Urgency] = None
    # The context thread: this context's model, tools, and saves run here, so
    # the event loop thread (terminal, redraw, exit keys) never blocks.
    context_executor: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="interaction-context"),
        repr=False,
    )
    # icron (--enable-icron), or None. icron_resumes counts the turns that
    # icron started since the user's last input; icron_auth_noticed is true
    # once the notice that due wake-ups wait for a model has been shown.
    icron: Optional[Icron] = field(default=None, repr=False)
    icron_resumes: int = 0
    icron_auth_noticed: bool = False
    # /afk (_cli_afk), in an interactive CLI with icron; otherwise None.
    afk: Optional[Afk] = field(default=None, repr=False)
    # /auto and /noauto (_cli_auto), with /afk; pending_auto is an /auto that
    # waits for /yes or /no, as it would turn tool-call approval off.
    auto: Optional[Auto] = field(default=None, repr=False)
    pending_auto: Optional[str] = None
    # The experimental media tool (--enable-experimental-media) and ui tool
    # (--enable-experimental-ui-plugin), or None: the messages that they queue
    # in their shared outbox (outbox) reach the running turn at its interrupt
    # points (_CliHost.interrupt).
    media: Optional[MediaTool] = field(default=None, repr=False)
    ui: Optional[UiTool] = field(default=None, repr=False)
    # A requested reboot (/reboot, compaction_coldstart_reboot), or None; set
    # on the event loop thread, and read by the context thread at a turn's
    # interrupt point. rebooted is what this process carries over from the
    # one it replaced, when it is a restarted CLI.
    reboot: Optional[_Reboot] = None
    rebooted: Optional[_Rebooted] = field(default=None, repr=False)
    # What /config, /config.json and /quota run with at once, even while a
    # turn runs (_config_command, _quota_command): the live config, the
    # launch options, and the context's length, for --debug-trace's tags.
    # _drive_interaction_body sets them before the session is ready.
    config: Optional[InteractionConfig] = field(default=None, repr=False)
    args: Optional[argparse.Namespace] = field(default=None, repr=False)
    context_revision: Callable[[], int] = field(default=lambda: 0, repr=False)
    # The /quota query running on its own thread, or None: one runs at a
    # time. A stop abandons it: quota_cancel keeps it from sending its
    # request if it hasn't yet, and its answer is dropped.
    quota: Optional[object] = None
    quota_cancel: threading.Event = field(default_factory=threading.Event)
    # An automatic retry in progress: from the turn loop's first "retrying"
    # wait of a sample until the sample succeeds or the turn ends. /cancel
    # stops it (retry_cancel, which the turn's host reports).
    auto_retrying: bool = False
    retry_cancel: threading.Event = field(default_factory=threading.Event)
    # The level of the /cancel that stopped it, once one did: a /cancel!!
    # after a /cancel still cancels the attempt in flight. On the event loop,
    # reset with auto_retrying.
    retry_cancel_level: Optional[Urgency] = None
    # Its latest (failed, attempts), as its notice says (attempts None:
    # unbounded), shown with the status while it waits and while the retried
    # sample runs (TurnHost.retry_progress); None once it is over.
    retry_progress: Optional[Tuple[int, Optional[int]]] = None
    # The config snapshot of the turn running, or the last one (_turn): the
    # one its automatic retries followed, which a failure's notice names.
    turn_config: Optional[object] = None
    # The save's lifetime lock, which this CLI holds (_save_lock), or None:
    # its line says what the CLI is doing, for the node server's view
    # (note_activity).
    lock: Optional[SaveLock] = field(default=None, repr=False)

    @property
    def outbox(self) -> Optional[Outbox]:
        """The outbox that the media and ui tools share, or None without
        them."""
        tool = self.media if self.media is not None else self.ui
        return None if tool is None else tool.outbox

    def set_phase(self, phase: str) -> None:
        self.phase, self.phase_started = phase, time.monotonic()
        if phase == "retrying":
            self.auto_retrying = True
        elif phase in {"idle", "failed", "auth needed"}:
            self.auto_retrying = False
            self.retry_cancel_level = None
            self.retry_progress = None
        self.note_activity()

    def note_activity(self) -> None:
        """Say in the save's lock, if this CLI holds it, what the CLI is doing: its
        phase, whether an automatic retry is under way, and since when the user is
        away (AFK), or 0."""
        if self.lock is not None:
            away = None if self.afk is None else self.afk.since
            self.lock.note(phase=self.phase, retrying=self.auto_retrying,
                           afk=0 if away is None else away)

    def notice(self, text: str) -> None:
        text = text.rstrip("\r\n")
        if self.headless:
            print(safe_text(f"[cli] {text}"), file=sys.stderr, flush=True)
        else:
            self.displays.append(DisplayItem(f"[cli] {text}"))

    def request_stop(self, level: Urgency = Urgency.IMMEDIATE) -> None:
        """Exit at ``level``; a lower level than the current one does nothing.

        Every level drops queued input, cancels a login wait, abandons a
        /quota query, and starts no new query. QUEUED (/exit): the turn
        finishes its tool batch and ends before its next sample. IMMEDIATE
        (/exit!, the first Ctrl-C): the sample or tool call in flight finishes
        and is saved, for every model, and nothing new starts. PREEMPT
        (/exit!!, a later Ctrl-C): that operation is also cancelled where
        possible (a Claude relay sample, a command's wait), and the model is
        closed. Closing cancels the model's work in flight, also outside the
        turn's operations, such as a compaction (automatic or /compact), and
        the model then refuses every request, so a compaction between its
        summary requests stops too. Retiring would not do: it cancels only a
        request in flight. Nothing uses the model after a stop. Outcomes are
        still saved.
        """
        level = Urgency(level)
        if self.stop_level is not None and level <= self.stop_level:
            return
        self.closing = True
        self.preemption.stop(level)
        # The context's level: steers flushed before the stop raise it.
        self.stop_level = self.preemption.stop_level
        self.retry = None
        self.pending.clear()
        self.login_cancel.set()
        self.quota = None  # its answer is dropped; nothing waits for its thread
        self.quota_cancel.set()
        if self.icron is not None:
            self.icron.stop()  # every stop cancels running code
        self.changed.set()
        if self.stop_level >= Urgency.PREEMPT and callable(
                getattr(self.active_model, "close", None)):
            model = self.active_model

            def close():
                try:
                    close_model(model)
                except Exception:
                    self.notice("Closing the model failed; final cleanup will run.")
            threading.Thread(target=close, name="interaction-model-close", daemon=True).start()

    def escalate_stop(self) -> None:
        """Ctrl-C, Ctrl-D, or SIGINT: /exit! the first time, then /exit!!."""
        self._user_stop(escalated_stop(self.stop_level))

    def _user_stop(self, level: Urgency) -> None:
        """A stop the user asked for (/exit, /quit, Ctrl-C). Interactively, a
        notice says what it dropped, and while work runs, what it does and how
        to stop sooner; the status line shows only its bangs."""
        before, dropped = self.stop_level, _queued_input(self)
        self.request_stop(level)
        if self.headless or self.stop_level is None or (
                before is not None and self.stop_level <= before):
            return
        if dropped:
            self.notice(f"Dropped {dropped} queued input{'s' if dropped != 1 else ''}; "
                        f"{'they were' if dropped != 1 else 'it was'} not sent.")
        if self.phase not in {"idle", "failed", "auth needed"}:
            self.notice(_CLOSING_NOTICE[self.stop_level] + self._stop_hint())

    def _stop_hint(self) -> str:
        """What a stronger exit would do now, as a sentence (or nothing)."""
        if self.stop_level is None or self.stop_level < Urgency.IMMEDIATE:
            return (" Ctrl-C or /exit! stops sooner; /exit!! also cancels the current operation "
                    "where possible.")
        if self.stop_level < Urgency.PREEMPT:
            return " Ctrl-C or /exit!! cancels the current operation where possible."
        return ""

    def handle_key(self, key: str, data: str) -> None:
        if key in {"c-c", "c-d"}:
            # The first press is /exit!; a later one also cancels (/exit!!).
            self.escalate_stop()
        elif self.closing or self.ready:
            if key != "c-m":
                # While closing too, so that a stronger /exit can be typed.
                self.editor = self.editor.edit(key, data)
                return
            text = self.editor.text
            head = text.split(maxsplit=1)[0] if text.strip() else ""
            level = command_urgency(head, "/exit", "/quit")
            if level is not None:
                if self.stop_level is not None and level <= self.stop_level:
                    self.notice(f"Already stopping.{self._stop_hint()}")
                else:
                    self.editor = Editor()
                    self._user_stop(level)
                return
            if self.closing:
                if text.strip():
                    self.notice(f"Stopping; input is not accepted.{self._stop_hint()}")
                return
            if not text.strip():
                self.editor = Editor()
                return
            if self.persistence_failed:
                self.notice("Checkpoint failed; no further work will run. Use /quit.")
                return
            if self.reading is not None:
                self.notice("A submission is still pending. Draft preserved.")
                return
            approval = self.pending_tool_approval
            if approval is not None and head == _APPROVAL_HOLD:
                self.editor = Editor()
                name = approval.call.name
                done = approval.hold() if text.strip() == head else "usage"
                if done == "usage":
                    self.notice("Usage: /hold (no arguments).")
                elif done == "held":
                    self.set_phase(f"approval: {name}")
                    self.notice(f"Tool call {name!r} held: it waits for /yes or /no.")
                elif done == "counting":
                    self.notice("The countdown can't be held; /yes runs the call now, /no "
                                "[reason] withdraws it.")
                elif done == "untimed":
                    self.notice("This tool call has no auto-approval to hold.")
                else:
                    self.notice(_already_decided(approval))
                return
            if approval is not None and head in (*_APPROVAL_YES, *_APPROVAL_NO):
                error = done = None
                reason = text.lstrip()[len(head):].strip() if head in _APPROVAL_NO else None
                if "\n" in text or "\r" in text or (
                        head in _APPROVAL_YES and text.strip() != head):
                    error = ("Usage: /yes (no arguments) or /no [reason] "
                             "(single line).")
                else:
                    done = approval.answer(head in _APPROVAL_YES, reason)
                    if done is None:
                        error = _already_decided(approval)
                if error is not None:
                    self.notice(error)
                    self.editor = Editor()
                    return
                self.editor = Editor()
                name = approval.call.name
                if done == "counting":
                    self.set_phase(f"countdown: {name}")
                    self.notice(f"Tool call {name!r} approved; it runs in "
                                f"{approval.countdown}s. /yes runs it now, /no [reason] "
                                "withdraws it.")
                elif done == "now":
                    self.notice(f"Tool call {name!r} runs now.")
                else:  # approved, denied, or withdrawn during the countdown
                    self.notice(f"Tool call {name!r} "
                                + ("approved." if done == "approved" else "not approved."))
                return
            if approval is not None and text.strip():
                # Approval is modal, and so is the countdown after it: no
                # steering, commands, or queued queries until this call is
                # answered and runs. /exit and Ctrl-C remain global.
                if approval.auto_seconds_left() is not None:
                    refusal = _TOOL_APPROVAL_TIMER_REFUSAL
                elif approval.seconds_left() is not None:
                    refusal = _TOOL_COUNTDOWN_REFUSAL
                else:
                    refusal = _TOOL_APPROVAL_REFUSAL
                self.notice(f"{refusal} Draft preserved.")
                return
            if self.pending_auto is not None and text.strip():
                # /auto's confirmation is modal too, behind a tool call's.
                if head in (*_APPROVAL_YES, *_APPROVAL_NO) and text.strip() == head:
                    draft, self.pending_auto = self.pending_auto, None
                    self.editor = Editor(draft, len(draft))
                    if head in _APPROVAL_YES:
                        self._auto_go(draft)
                    else:
                        self.notice("auto: not entered; your /auto is back in the input line.")
                else:
                    self.notice("auto: /yes enters auto mode, and /no doesn't; answer first. "
                                "Draft preserved.")
                return
            intent = text
            steer = command_urgency(head, "/steer")
            if head == "/retry":
                error = None
                if text.strip() != "/retry" or "\n" in text or "\r" in text:
                    error = "Usage: /retry (no arguments; single line)."
                elif self.phase not in {"idle", "failed", "auth needed"}:
                    error = "Cannot retry while work is in progress."
                elif self.retry is None:
                    error = "No retryable sampling failure in this session."
                elif any(isinstance(item, _RetryIntent) for item in self.pending):
                    error = "A retry is already queued."
                elif any(isinstance(item, _ContinueIntent) for item in self.pending):
                    error = "A continuation is already queued."
                if error is not None:
                    self.notice(error)
                    self.editor = Editor()
                    return
                intent = self.retry
            elif head == "/continue":
                # Like /retry: no arguments, idle, and not auth-gated (the
                # owner reloads credentials). The owner checks the saved log.
                error = None
                if text.strip() != "/continue" or "\n" in text or "\r" in text:
                    error = "Usage: /continue (no arguments; single line)."
                elif self.phase not in {"idle", "failed", "auth needed"}:
                    error = "Cannot continue while work is in progress."
                elif any(isinstance(item, _ContinueIntent) for item in self.pending):
                    error = "A continuation is already queued."
                elif any(isinstance(item, _RetryIntent) for item in self.pending):
                    error = "A retry is already queued."
                if error is not None:
                    self.notice(error)
                    self.editor = Editor()
                    return
                intent = _ContinueIntent(by_user=True)
            elif head == "/task":
                # The next query, never a steer: it waits for the running turn
                # to end, as plain text does when no turn can take a steer.
                parts = text.split(maxsplit=1)
                if len(parts) == 1:
                    self.notice("Usage: /task <text> queues the text as the next query "
                                "instead of steering the running turn.")
                elif self.auth_required:
                    self.notice(f"{self.auth_notice} Draft was not submitted.")
                else:
                    self._submit_text(parts[1], draft=text, steers=False)
                return
            elif steer is not None:
                # Queue the text (if any) like plain text, then flush every
                # queued steer at the command's level: /steer waits for the
                # interrupt point, as plain text does (the notice only reports
                # the queued steers); /steer! starts nothing new before them;
                # /steer!! also cancels the sample or command wait in flight,
                # where possible.
                parts = text.split(maxsplit=1)
                if len(parts) == 1:
                    self.editor = Editor()
                    self._flush_steers(steer)
                elif self.auth_required:
                    self.notice(f"{self.auth_notice} Draft was not submitted.")
                else:
                    self._submit_text(parts[1], draft=text, flush=steer)
                return
            elif command_urgency(head, "/reboot") is not None:
                self._request_reboot(text)
                return
            elif command_urgency(head, "/cancel") is not None:
                self._cancel_command(text)
                return
            elif head in ("/config", "/config.json"):
                self._config_command(text)
                return
            elif head == "/quota":
                self._quota_command(text)
                return
            elif self.icron is not None and head in ("/cron", "/icron", "/crontab", "/py"):
                self._icron_command(head, text)
                return
            elif self.afk is not None and head in ("/afk", "/noauto", *RULE_COMMANDS):
                self._icron_command(head, text)
                return
            elif self.afk is not None and head == "/auto":
                self._auto_command(text)
                return
            elif head.startswith("/"):
                try:
                    intent = parse_user_tool(text)
                except ValueError as exc:
                    # Never echo an arbitrary slash argument (possibly a secret).
                    self.notice(str(exc))
                    self.editor = Editor()
                    return
            elif self.auth_required:
                self.notice(f"{self.auth_notice} Draft was not submitted.")
                return
            else:
                self._submit_text(text)
                return
            if _queued_input(self) >= _MAX_PENDING_QUERIES:
                self.notice("Query queue is full; the draft has not been submitted.")
            else:
                # It shows when it runs (a /compact's call), as it takes
                # effect; the status line counts it meanwhile (queued=N).
                self.pending.append(intent)
                self.editor = Editor()
                self.changed.set()
                if isinstance(intent, UserToolIntent) and intent.notice is not None:
                    self.notice(intent.notice)
                if (isinstance(intent, UserToolIntent)
                        and self.phase not in {"idle", "failed", "auth needed"}):
                    # It may wait long (a retried attempt runs to its end), and
                    # a failure keeps it (_kept_after_failure): say both.
                    self.notice(f"/{intent.name} is queued: it runs when the work in progress "
                                "ends, even if that fails.")

    def _submit_text(self, text: str, *, draft: Optional[str] = None,
                     flush: Optional[Urgency] = None, steers: bool = True,
                     auto: bool = False) -> None:
        """Read a draft's attachments now, then queue its message.

        A bad reference rejects only this draft: it stays in the editor with
        the error, and nothing is queued. A draft with files to read is read
        on a helper thread, as auto submits tasks; meanwhile it stays in the
        editor, and Enter queues nothing else, so the queue keeps its order.
        ``draft`` is the editor text (``/steer <text>``, ``/task <text>``),
        ``flush`` the urgency to flush the queued steers with once the text is
        queued, ``steers`` false for ``/task <text>`` (see _Submission), and
        ``auto`` true for ``/auto <text>``, which turns auto mode on once the
        text is queued.
        """
        draft = text if draft is None else draft
        if _queued_input(self) >= _MAX_PENDING_QUERIES:
            self.notice("Query queue is full; the draft has not been submitted.")
            return
        if self.reads_files(text):
            self.reading = draft
            future = asyncio.get_running_loop().run_in_executor(None, self.read_query, text)
            future.add_done_callback(
                functools.partial(self._read_done, text, draft, flush, steers, auto))
            return
        try:
            message = self.read_query(text)
        except AttachmentError as exc:
            self.notice(str(exc))
            return
        self._queue_submission(_Submission(text, message, steers), draft, flush, auto=auto)

    def _read_done(self, text: str, draft: str, flush: Optional[Urgency], steers: bool,
                   auto: bool, future) -> None:
        self.reading = None
        if future.cancelled() or self.closing:
            return
        error = future.exception()
        if isinstance(error, AttachmentError):
            self.notice(str(error))
        elif error is not None:
            # Never reflect an unexpected error's text (it may quote content).
            self.notice(f"Reading attachments failed ({type(error).__name__}); "
                        "the draft has not been submitted.")
        else:
            self._queue_submission(_Submission(text, future.result(), steers), draft, flush,
                                   auto=auto)

    def _queue_submission(self, submission: _Submission, draft: str,
                          flush: Optional[Urgency] = None, *, auto: bool = False) -> None:
        if _queued_input(self) >= _MAX_PENDING_QUERIES:
            self.notice("Query queue is full; the draft has not been submitted.")
            return
        steered = submission.steers and self.turn_active and all(_steers(e) for e in self.pending)
        self.pending.append(replace(submission, was_steer=True) if steered else submission)
        # A steer shows its queue item now, and its [user] message when the
        # running turn takes it. Text that waits as the next query, or starts
        # a turn at once, shows only its [user] message, as its turn starts.
        # The status line counts what waits (steers=N, queued=N).
        if steered:
            self.displays.append(_steer_item(submission))
        if self.editor.text == draft:
            self.editor = Editor()
        self.changed.set()
        if auto and self.auto is not None:
            self.auto.sent()  # /auto's message: auto mode and AFK on, after it
        elif self.afk is not None:
            # Typed input, for main: only the user's own text comes here, not
            # icron's wake-ups or the tools' messages.
            self.afk.message(paired=steered or not self.turn_active)
        if not submission.steers and self.phase not in {"idle", "failed", "auth needed"}:
            self.notice("Queued as the next query; it waits for the current turn to end.")
        if flush is not None:
            if not steered:
                # Older input is queued ahead of it, or no turn is running.
                self.notice("No running turn can take a steer now; queued as the next query.")
            # A flush speeds up the steers queued before it; at QUEUED there is
            # nothing to report if the text itself could not steer.
            if _steer_count(self) and (steered or flush > Urgency.QUEUED):
                self._flush_steers(flush)

    def _flush_steers(self, level: Urgency) -> None:
        """Have the running turn take the queued steers at ``level`` (see
        Preemption), and say when they arrive: the urgency only rises, so that
        may be sooner than ``level`` (and at QUEUED nothing changes).

        During a compaction they arrive right after it, whatever the level: a
        steer never skips or cancels compaction, since the sample it goes to
        needs it. The flush still applies, in case the compaction just ended.
        """
        count = _steer_count(self)
        if not count:
            self.notice("No queued steers to flush.")
            return
        # Its record goes in front of the steers it flushes, after the records
        # already there, and is written, and shown, right before them
        # (_RecordEntry); the status line shows the level meanwhile.
        call = _user_call("steer", {"urgency": int(Urgency(level))})
        self._queue_record(_RecordEntry(call, count))
        self.preemption.flush(level)
        level = max(Urgency(level), self.preemption.level)
        steers, them = (f"{count} steers", "them") if count > 1 else ("1 steer", "it")
        if self.phase == "compacting":
            self.notice(f"{steers} queued for the next sample, right after the compaction in "
                        "progress; steers never cancel compaction.")
        elif level < Urgency.IMMEDIATE:
            self.notice(f"{steers} queued for the next sample, after the current tool batch; "
                        f"/steer! or /steer!! delivers {them} sooner.")
        elif level < Urgency.PREEMPT:
            self.notice(f"Flushing {steers}: delivered once the current sample or tool call "
                        "finishes.")
        else:
            self.notice(f"Flushing {steers}: delivered as soon as the current sample or tool "
                        "call ends; a sample or command wait is cancelled where possible.")

    def _request_reboot(self, text: str) -> None:
        """/reboot, /reboot!, /reboot!!: restart the CLI on the current code,
        at once while idle.

        A running turn ends before its next sample, once it takes the steers
        queued so far, and the restarted CLI continues it. As with /exit at the
        same level, /reboot lets its tool batch finish; /reboot! only the
        sample or tool call in flight, and the calls that haven't started are
        closed as not executed (REBOOT_SKIPPED_OUTPUT); /reboot!! also cancels
        that operation where possible. A compaction, or a command such as
        /compact, finishes first. A stronger /reboot raises a pending one.
        Handled at once, like /exit: it is never queued.
        """
        self.editor = Editor()
        level = command_urgency(text.split(maxsplit=1)[0], "/reboot")
        if len(text.split()) != 1 or "\n" in text or "\r" in text:
            self.notice(f"Usage: /reboot{'!' * level} (no arguments; single line).")
            return
        reboot = self.reboot
        if reboot is not None and level <= reboot.urgency:
            self.notice("A reboot is already pending.")
            return
        if reboot is None:
            refusal = _reboot_refusal(self)
            if refusal is not None:
                self.notice(f"Cannot reboot: {refusal}.")
                return
            self.reboot = reboot = _Reboot("/reboot")
        reboot.urgency = level
        # Logged and shown with the reboot's outcome (_reboot_ready); the
        # status line shows it meanwhile (rebooting).
        call = _user_call("reboot", {"urgency": int(level)})
        reboot.calls.append(call)
        if self.phase not in {"idle", "failed", "auth needed"}:
            if level > Urgency.QUEUED:
                # As a flush of steers does: the turn starts nothing new before
                # its interrupt point, and at PREEMPT it also cancels the
                # operation in flight. _reboot_ready resets it if the reboot
                # is cancelled.
                self.preemption.flush(level)
            self.notice(_reboot_notice(level, self.phase))
        self.changed.set()

    def _queue_record(self, entry: _RecordEntry) -> None:
        """Queue a command's record behind the records already at the front of
        the queue, and before everything else (_RecordEntry)."""
        _queue_front(self, entry)
        self.changed.set()

    def _cancel_command(self, text: str) -> None:
        """/cancel, /cancel! and /cancel!!: stop the running turn's automatic
        retries (the turn loop's, after a failure that it may sample again;
        TurnHost.retry_cancelled).

        Accepted while one is in progress, from the sample's first "retrying"
        wait until the sample succeeds or the turn ends: a wait ends at once.
        /cancel, and /cancel! alike, let a retried attempt in flight finish,
        but no retry follows it. /cancel!! also cancels that attempt, as
        /steer!! cancels a sample (Preemption.cancel_retry), and the turn
        ends at once, with the failure that the attempt retried. Either way
        the failure ends the turn, with /retry offered, and the input queued
        meanwhile still goes on (_kept_after_failure). A /cancel!! after a
        /cancel still cancels. It takes effect at once, so its record shows
        now, and is logged at the next safe point (_RecordEntry), like a
        /config change's.
        """
        self.editor = Editor()
        level = command_urgency(text.split(maxsplit=1)[0], "/cancel")
        if len(text.split()) != 1 or "\n" in text or "\r" in text:
            self.notice(f"Usage: /cancel{'!' * level} (no arguments; single line).")
            return
        if not self.auto_retrying or self.phase in {"idle", "failed", "auth needed"}:
            self.notice("No automatic retry to cancel.")
            return
        previous = self.retry_cancel_level
        if previous is None and self.retry_cancel.is_set():
            previous = Urgency.QUEUED
        if previous is not None and (previous >= Urgency.PREEMPT or level < Urgency.PREEMPT):
            self.notice("The automatic retries are already cancelled.")
            return
        self.retry_cancel_level = level
        # First, so that no retry starts after the attempt that /cancel!! finds.
        self.retry_cancel.set()
        in_flight = self.phase == "sampling"  # a retried attempt, not the wait
        if level >= Urgency.PREEMPT and self.preemption.cancel_retry() and in_flight:
            output = "Stopped the automatic retries and cancelled the attempt in flight."
        elif in_flight and level < Urgency.PREEMPT:
            seconds = int(time.monotonic() - self.phase_started)
            output = (f"Stopped the automatic retries; the attempt in flight ({seconds} s so "
                      "far) finishes first. /cancel!! cancels it too.")
        else:
            output = "Stopped the automatic retries."
        call, result = _record(
            _user_call("cancel", {"urgency": int(level)} if level else {}), output)
        self.displays.extend(self.renderer.render_items((call, result)))
        self._queue_record(_RecordEntry(call, result=result))

    def _config_command(self, text: str) -> None:
        """/config and /config.json, at once, even while a turn runs.

        A read answers with a notice. A change applies at once: a running
        turn, which keeps the config it started with (_turn), sees it from
        its next turn on; but tool approval's timers from its next approval
        prompt, and the compaction settings, such as
        auto_compaction_context_tokens, from its next compaction point
        (_CliHost.compaction_config). It shows with its result, and its
        record is logged at the next safe point (_RecordEntry), before what's
        queued after it. Usage errors are notices, which never quote the
        argument.
        """
        self.editor = Editor()
        if self.config is None:
            self.notice("Config isn't available yet.")
            return
        try:
            intent = parse_user_tool(text)
        except ValueError as exc:
            self.notice(str(exc))
            return
        call = _intent_call(intent)
        outcome = run_config(self.config, json.loads(intent.arguments_json))
        result = ToolResult(call.call.call_id, outcome.output, success=outcome.success)
        if not _recorded(intent):  # a read
            if intent.notice is not None:
                self.notice(intent.notice)
            self.notice(_command_notice("config", result))
            return
        record = _RecordEntry(call, result=UserToolResult(result))
        self.displays.extend(self.renderer.render_items((call,)))
        if intent.notice is not None:
            self.notice(intent.notice)
        self.displays.extend(self.renderer.render_items((record.result,), source_user_calls=(call,)))
        self._queue_record(record)

    def _quota_command(self, text: str) -> None:
        """/quota, at once, even while a turn runs: the account's usage, from a
        request on its own thread (_quota_query), as a notice. One runs at a
        time, and the status line shows it; a stop abandons it. It keeps the
        user tool's safeguards (create_user_environment): errors withhold
        credentials, the account must be the session's, and the request has
        the fixed account timeout.
        """
        self.editor = Editor()
        if self.config is None or self.args is None:
            self.notice("Quota isn't available yet.")
            return
        try:
            intent = parse_user_tool(text)
        except ValueError as exc:
            self.notice(str(exc))
            return
        if self.quota is not None:
            self.notice("A quota query is already running.")
            return
        environment = create_user_environment(
            self.args, notify=lambda text: None, cancel=self.quota_cancel, config=self.config,
            expected_account=self.bound_account_id,
            **({} if self.trace is None else {
                "opener": self.trace.opener(default_account_opener()),
            }),
        )
        token = self.quota = object()
        worker = functools.partial(_quota_query, self, asyncio.get_running_loop(), token,
                                   environment, _intent_call(intent).call,
                                   self.context_revision())
        # A daemon thread: an exit never waits for its request.
        threading.Thread(target=contextvars.copy_context().run, args=(worker,),
                         name="interaction-quota", daemon=True).start()

    def _icron_command(self, head: str, text: str) -> None:
        """/cron (or /icron), /py, /crontab's hint, and AFK's commands (--enable-icron): /afk,
        /autoafk, /noautoafk, /autonoafk, /noautonoafk, /auto alone, and
        /noauto. Handled at once, on the event loop, even while main is busy
        or needs authentication; never queued or saved. A command that fails
        leaves its draft in the editor. AFK follows its job, which /cron
        cancel may have ended."""
        afk = head in ("/afk", "/auto", "/noauto", *RULE_COMMANDS)
        if head == "/afk":
            command = self.afk.command
        elif head == "/auto":
            command = self.auto.command
        elif head == "/noauto":
            command = self.auto.noauto_command
        elif afk:
            command = functools.partial(self.afk.rules_command, head)
        else:
            command = {"/cron": self._cron, "/icron": self._cron, "/crontab": self._crontab,
                       "/py": self._py}[head]
        try:
            used = command(text)
        except IcronError as exc:
            self.notice(f"{exc} Draft preserved.")
            return
        if self.afk is not None and not afk:
            self.afk.sync()
        if used:
            self.editor = Editor()

    def _auto_command(self, text: str) -> None:
        """/auto [text] (_cli_auto). While tool calls need approval, which auto
        mode turns off, it waits for /yes (pending_auto) first."""
        if self.auto.needs_confirmation():
            self.pending_auto, self.editor = text, Editor()
            self.notice(self.auto.confirmation())
            return
        self._auto_go(text)

    def _auto_go(self, text: str) -> None:
        """/auto alone at once; /auto <text>'s text as typed text goes, which
        turns auto mode on once it's queued (_queue_submission)."""
        parts = text.split(maxsplit=1)
        if len(parts) == 1:
            self._icron_command("/auto", text)
        elif self.auth_required:
            self.notice(f"{self.auth_notice} Draft was not submitted.")
        else:
            self._submit_text(parts[1], draft=text, auto=True)

    def _cron(self, text: str) -> bool:
        """/cron, or its alias /icron: schedule the user's message, list the jobs,
        clear the user's /cron jobs, or cancel jobs (_cron_cancel). Its jobs say
        /cron either way (via)."""
        icron, words = self.icron, text.split(maxsplit=3)
        if len(words) == 1:
            self.notice(_cron_list(icron))
            return True
        form = words[1]
        if form == "clear" and len(words) == 2:
            return self._cron_clear()
        level = command_urgency(form, "cancel")
        if level is not None and len(words) == 3:
            return self._cron_cancel(words[2], level)
        seconds = at = None
        if form in ("in", "every") and len(words) == 4:
            seconds = _parse_duration(words[2])
        elif form == "at" and len(words) == 4:
            at = _next_clock_time(words[2], icron.clock())
        if (seconds is None and at is None) or not words[3].strip():
            self.notice(f"{_CRON_USAGE} Draft preserved.")
            return False
        when, message, now = words[2], words[3].rstrip(), icron.clock()
        if form == "in":
            job = icron.schedule(message, after=seconds, by="user", via="/cron")
            text = f"at {_hms(job.due)} (in {_span(job.due - now)})"
        elif form == "every":
            job = icron.schedule(message, every=seconds, by="user", via="/cron")
            text = f"every {when}, first at {_hms(job.due)}"
        else:
            job = icron.schedule(message, at=at, by="user", via="/cron")
            tomorrow = " tomorrow" if at.date() != datetime.fromtimestamp(now).date() else ""
            text = f"at {_hms(job.due)}{tomorrow} (in {_span(job.due - now)})"
        self.notice(f"cron: job {job.job_id} sends your message {text}.")
        return True

    def _cron_cancel(self, target: str, level: Urgency) -> bool:
        """/cron cancel <job-id>: one of the user's jobs (theirs: /cron's, and
        AFK's). Main's, and all of them, take cancel! or cancel!!: one ! lets
        running code finish its run, and !! also stops it (Icron.cancel's
        finish). A message still waiting is withdrawn, unless it comes from
        code that one ! lets finish."""
        icron = self.icron
        suspended = icron.main.state == "suspended"
        finish = level < Urgency.PREEMPT
        pending = [job for job in icron.jobs(by="user") if job.pending]
        if target == "all":
            if not level:
                self.notice(f"{_CRON_CANCEL_ALL_HINT} Draft preserved.")
                return False
            cancelled = code = 0  # code: the jobs whose code was running
            for job in pending:
                with suppress(IcronError):  # it ended, or was cancelled, meanwhile
                    icron.cancel(job.job_id, by="user", finish=finish)
                    cancelled += 1
                    code += _runs_code(job)
            text = (f"cron: cancelled {cancelled} job{'s' if cancelled != 1 else ''}"
                    if cancelled else "cron: no pending jobs to cancel")
            if code:
                text += f"; code running in {code} of them {_CANCELLED_CODE[finish]}"
        else:
            job = next((job for job in pending if job.job_id == target), None)
            if job is not None and job.origin != "user" and not level:
                self.notice(f"cron: job {target} is {_OWNER[job.origin]}: /cron cancel! {target} "
                            "cancels it and lets its running code finish its run, and /cron "
                            f"cancel!! {target} stops that code too. Draft preserved.")
                return False
            ended = icron.cancel(target, by="user", finish=finish)
            text = f"cron: cancelled job {ended.job_id} ({_OWNER[ended.origin]})"
            if job is not None and _runs_code(job):
                text += f"; its running code {_CANCELLED_CODE[finish]}"
        if suspended and icron.main.state != "suspended":
            text += "; main now waits for your message"
        self.notice(text + ".")
        return True

    def _cron_clear(self) -> bool:
        """/cron clear: cancel the user's /cron jobs; AFK's and main's go on."""
        icron = self.icron
        suspended, cancelled = icron.main.state == "suspended", 0
        for job in icron.jobs(by="user"):
            if job.pending and job.origin == "user" and job.via == "/cron":
                with suppress(IcronError):  # it ended meanwhile
                    icron.cancel(job.job_id, by="user")
                    cancelled += 1
        text = (f"cron: cancelled {cancelled} job{'s' if cancelled != 1 else ''} of yours"
                if cancelled else "cron: no /cron jobs of yours to clear")
        if suspended and icron.main.state != "suspended":
            text += "; main now waits for your message"
        self.notice(text + ".")
        return True

    def _crontab(self, text: str) -> bool:
        """/crontab, which /cron replaced: a hint."""
        self.notice(f"{_CRONTAB_GONE} Draft preserved.")
        return False

    def _py(self, text: str) -> bool:
        """/py <code>: run the user's code on icron's watcher thread, without
        waiting; its output, value, and traceback come as notices. Off unless
        _PY_ENABLED."""
        if not _PY_ENABLED:
            self.notice(f"{_PY_DISABLED} Draft preserved.")
            return False
        code = _command_body(text, "/py")
        if not code.strip():
            self.notice(f"{_PY_USAGE} Draft preserved.")
            return False
        result = self.icron.exec(code, wait=0, by="user")
        if result.job is None:  # it didn't compile
            self.notice(f"py: failed:\n{textwrap.indent(result.error or '', '  ')}\n"
                        "Draft preserved.")
            return False
        return True


def _build_model(args: argparse.Namespace, trace: Optional[DebugTrace]) -> Model:
    """Build with backend-aware tracing; account user tools retain their opener."""
    if trace is None:
        return build_model(args)
    return build_model(args, trace=trace)


@contextmanager
def _traced_operation(state: _UIState, op: str, **tags):
    """Tag the enclosed worker call's HTTP exchanges; report trace failures."""
    if state.trace is None:
        yield
        return
    try:
        with state.trace.operation(op, **tags):
            yield
    finally:
        warning = state.trace.take_warning()
        if warning is not None:
            with suppress(OSError, ValueError):
                state.notice(warning)


async def _checkpoint(
    context: InteractionContext, state: _UIState, writer: InteractionSaveWriter,
) -> None:
    state.set_phase("saving")
    try:
        await _on_context_thread(state, writer.save, context.copy())
    except Exception:
        state.persistence_failed = True
        raise


async def _append(
    context: InteractionContext,
    items: Iterable[InteractionItem],
    state: _UIState,
    writer: InteractionSaveWriter,
) -> None:
    context.extend(items)
    await _checkpoint(context, state, writer)


def _compaction_log(writer, environment):
    """The log that coldstart points to: a CLI save's, or else the file that ``writer`` saves."""
    own = getattr(writer, "compaction_log", None)
    return own(environment) if callable(own) else compaction_log(writer.path, environment)


def _drift_note(writer) -> Optional[str]:
    """A note when a coldstart pointer names a public log known to differ from the full log."""
    note = getattr(writer, "drift_note", None)
    return note() if callable(note) else None


async def _fail_pending_tools(
    context: InteractionContext, state: _UIState, writer: InteractionSaveWriter,
    *, reason: str,
) -> None:
    """Close missing outcomes without claiming that their effects did not happen."""
    for call in context.pending_tool_calls():
        if state.closing:
            return
        result = ToolResult(
            call_id=call.call_id,
            success=False,
            output=(
                f"Result unavailable after {reason}. "
                "This call cannot be resumed and was not rerun. "
                "It may already have produced side effects."
            ),
        )
        await _append(context, (result,), state, writer)
        state.displays.extend(
            state.renderer.render_items((result,), source_calls=(call,))
        )


async def _fail_pending_user_tools(
    context: InteractionContext, state: _UIState, writer: InteractionSaveWriter,
) -> None:
    for call in context.pending_user_tool_calls():
        if state.closing:
            return
        if call.call.name == "compact":
            output = (
                "Compaction outcome unavailable after interruption. The command "
                "was not rerun; no durable compaction checkpoint was installed."
            )
        elif call.call.name == "config":
            output = (
                "Config outcome unavailable after interruption. The command "
                "was not rerun; in-memory configuration was initialized from "
                "the current launch arguments."
            )
        else:
            output = (
                "User-tool outcome unavailable after interruption. The command "
                "was not rerun; credential side effects may already have occurred."
            )
        result = UserToolResult(ToolResult(
            call.call.call_id,
            output,
            success=False,
        ))
        await _append(context, (result,), state, writer)
        state.displays.extend(state.renderer.render_items((result,), source_user_calls=(call,)))


def _has_provider_history(context: InteractionContext) -> bool:
    return any(
        (
            isinstance(i, (SampleMetadata, CompactionMetadata))
            and (
                i.provider_turn_id
                or i.provider_turn_state
                or i.provider_session_id
            )
        )
        or (isinstance(i, Reasoning) and i.encrypted_content)
        or (isinstance(i, OpaqueCompaction) and i.protocol == "responses")
        for i in (*context.items, *context.model_items())
    )


def _mark_auth_required(
    state: _UIState,
    exc: ModelAuthenticationError,
) -> None:
    state.auth_required = True
    if exc.failure is not None and exc.failure.auth_source == "runtime":
        state.auth_notice = "Authenticate as the broker account through the sandbox wrapper, then /retry; /login is not Claude login."
    elif exc.failure is not None and exc.failure.auth_source == "environment":
        state.auth_notice = (
            "Environment credential rejected; update it and restart the process."
        )
    elif exc.failure is not None and exc.failure.auth_source == "static":
        state.auth_notice = (
            "Configured static credential rejected; restart with updated credentials."
        )
    elif exc.failure is not None and exc.failure.auth_source == "none":
        # /login cannot help an anonymous non-Codex endpoint.
        state.auth_notice = (
            "Endpoint rejected anonymous access; restart with "
            "--endpoint-auth env:NAME or supplied."
        )
    else:
        state.auth_notice = "Model authentication needed; use /login."


def _compaction_failure_output(exc: BaseException) -> str:
    if isinstance(exc, ModelAuthenticationError):
        if exc.failure is not None:
            return f"Compaction failed: {exc.failure.message}"
        return "Model authentication needed; use /login."
    if isinstance(exc, CompactionError):
        detail = str(exc).replace("\r", " ").replace("\n", " ").strip()
        if detail:
            return f"Compaction failed: {detail[:512]}"
    if isinstance(exc, ModelError) and exc.failure is not None:
        return f"Compaction failed: {exc.failure.message}"
    return "Compaction failed; provider and response details were withheld."


# Host methods, whose checkpoints may carry an earlier remote checkpoint.
_HOST_COMPACTION_PROTOCOLS = frozenset(("pi", "warmpi", "coldstart"))


def _compaction_success_output(result: CompactionResult, *,
                               log_lines: Optional[int] = None) -> str:
    """The /compact result text, by the checkpoint's protocol.

    ``log_lines`` is how many lines of the save a coldstart pointer names.
    """
    checkpoint = result.items[0]
    assert isinstance(checkpoint, ContextPrefix)
    if result.protocol == "coldstart":
        lines = "" if log_lines is None else f" (lines 1\u2013{log_lines})"
        return (f"Context compacted using a coldstart pointer to the log{lines}; "
                "no model request was made.")
    # A host checkpoint can carry an earlier Responses checkpoint verbatim.
    remote = result.protocol == "responses_compaction_v2" or (
        result.protocol not in _HOST_COMPACTION_PROTOCOLS
        and any(isinstance(item, OpaqueCompaction) for item in checkpoint.prefix_items)
    )
    mode = (
        "a remote opaque checkpoint" if remote
        else "a warmpi summary checkpoint" if result.protocol == "warmpi"
        else "a pi summary checkpoint"
    )
    return f"Context compacted using {mode}."


def _with_failed_attempts(failures, output: str, error=None) -> str:
    """Prefix /compact's result with its failed attempts, one line each.

    They go in the result rather than in ModelFailure items: nothing may come
    between the user-tool call and its result, and a failure item after the
    result would make a finished turn look unfinished to /continue.
    """
    lines = [report.notice() for report in failures if report.error is not error]
    return "\n".join((*lines, output))


def _compact_focus(intent: UserToolIntent) -> Optional[str]:
    """The optional focus text of ``/compact [focus]``."""
    try:
        arguments = json.loads(intent.arguments_json)
    except ValueError:
        return None
    focus = arguments.get("instructions") if isinstance(arguments, dict) else None
    return focus if isinstance(focus, str) else None


async def _compact_user_tool(
    intent: UserToolIntent,
    model: Optional[Model],
    context: InteractionContext,
    model_environment: Environment,
    state: _UIState,
    writer: InteractionSaveWriter,
    config: InteractionConfig,
) -> Optional[Model]:
    # A pending UserToolCall deliberately makes a context non-sampleable. Take
    # the immutable compaction source first, then durably record authorization
    # for the effect before starting it.
    source_context = context.copy()
    snapshot = config.snapshot()
    call = _intent_call(intent)
    await _append(context, (call,), state, writer)
    state.displays.extend(state.renderer.render_items((call,)))
    state.active_user_call = call.call.call_id

    if state.closing:
        result_item = UserToolResult(
            ToolResult(
                call.call.call_id,
                "Compaction cancelled before execution.",
                success=False,
            )
        )
        await _append(context, (result_item,), state, writer)
        state.displays.extend(
            state.renderer.render_items(
                (result_item,),
                source_user_calls=(call,),
            )
        )
        state.active_user_call = None
        return model

    state.set_phase("compacting")
    rebooting = False  # a coldstart compaction with compaction_coldstart_reboot
    coldstart = False  # a coldstart compaction that succeeded
    try:
        if model is None:
            result_item = UserToolResult(
                ToolResult(
                    call.call.call_id,
                    state.auth_notice,
                    success=False,
                )
            )
            contribution: tuple[InteractionItem, ...] = (result_item,)
        else:
            failures = []
            try:
                with _traced_operation(state, "compact", context_revision=len(source_context)):
                    compaction = await _on_context_thread(
                        state, run_compaction, source_context, model,
                        snapshot.compaction_settings(),
                        factory=create_default_compactor,
                        tools=model_environment.tool_specs,
                        sample_params=snapshot.sample_params(),
                        instructions=_compact_focus(intent),
                        reason="manual",
                        log=_compaction_log(writer, model_environment),
                        stop_requested=lambda: (state.closing
                                                or state.stop_level is not None),
                        on_failure=failures.append,
                    )
                if not isinstance(compaction, CompactionResult):
                    raise TypeError(
                        "compactor must return CompactionResult, got "
                        f"{type(compaction).__name__}"
                    )
            except NothingToCompact as exc:
                result_item = UserToolResult(
                    ToolResult(
                        call.call.call_id,
                        _with_failed_attempts(failures, f"Nothing to compact: {exc}.", exc),
                        success=False,
                    )
                )
                contribution = (result_item,)
            except Exception as exc:
                if isinstance(exc, ModelAuthenticationError):
                    _mark_auth_required(state, exc)
                    model = None
                # A preempting stop closes the model, which fails the
                # compaction: that is a cancel, not a failure. A stop at a
                # lower level cancels nothing, so its failures are real.
                cancelled = (state.stop_level is not None
                             and state.stop_level >= Urgency.PREEMPT)
                result_item = UserToolResult(
                    ToolResult(
                        call.call.call_id,
                        _with_failed_attempts(failures, (
                            "Compaction cancelled during execution by the stop; no "
                            "compaction checkpoint was installed." if cancelled
                            else _compaction_failure_output(exc)), exc),
                        success=False,
                    )
                )
                contribution = (result_item,)
            else:
                result_item = UserToolResult(
                    ToolResult(
                        call.call.call_id,
                        _with_failed_attempts(failures, _compaction_success_output(
                            compaction, log_lines=len(source_context))),
                    )
                )
                # Validate and save these together: a durable success result
                # must never exist without the checkpoint it describes.
                contribution = (
                    result_item,
                    *compaction.context_items(),
                )
                coldstart = compaction.protocol == "coldstart"
                rebooting = (compaction.protocol == "coldstart"
                             and snapshot.compaction_coldstart_reboot)

        await _append(context, contribution, state, writer)
        state.displays.extend(
            state.renderer.render_items(
                contribution,
                source_user_calls=(call,),
            )
        )
        note = _drift_note(writer) if coldstart else None
        if note is not None:
            state.notice(note)
        if rebooting:
            _coldstart_reboot(state, pointer=True)
        if coldstart:
            _follow_pointer(state, context)
    finally:
        state.active_user_call = None
    return model


async def _user_tool(
    intent: UserToolIntent, model: Optional[Model], context: InteractionContext,
    state: _UIState, writer: InteractionSaveWriter, args: argparse.Namespace,
    model_environment: Environment, config: InteractionConfig,
) -> Optional[Model]:
    if intent.name == "compact":
        return await _compact_user_tool(
            intent,
            model,
            context,
            model_environment,
            state,
            writer,
            config,
        )
    expected_account = state.bound_account_id
    # The queued commands: /login, which answers with a notice. /config and
    # /quota run at once (_UIState), but a restarted CLI may carry them over
    # queued from older code: a /config change is then recorded, with its
    # call before the change, as for every effect; a read and /quota answer
    # with a notice.
    recorded = _recorded(intent)
    call = _intent_call(intent)
    if recorded:
        await _append(context, (call,), state, writer)
        state.displays.extend(state.renderer.render_items((call,)))
    if state.closing:
        return model
    state.login_cancel.clear()
    state.active_user_call = call.call.call_id

    def notify(text):
        try:
            state.transient.put_nowait((call.call.call_id, text))
        except queue.Full:
            pass

    try:
        environment = create_user_environment(
            args, notify=notify, cancel=state.login_cancel,
            config=config,
            expected_account=expected_account,
            provider_history=_has_provider_history(context),
            **({} if state.trace is None else {
                "opener": state.trace.opener(default_account_opener()),
            }),
        )
        state.set_phase(f"user tool: {intent.name}")
        with _traced_operation(state, intent.name, context_revision=len(context)):
            outcome = await _on_context_thread(state, 
                environment.execute_tool_calls, (call.call,),
            )
        result = outcome.items[0]
        if recorded:
            await _append(context, (UserToolResult(result),), state, writer)
            state.displays.extend(state.renderer.render_items((UserToolResult(result),),
                                                              source_user_calls=(call,)))
        else:
            state.notice(_command_notice(intent.name, result))
    finally:
        state.active_user_call = None
    if intent.name == "login" and result.success and not state.closing:
        state.set_phase("loading model")
        candidate = None
        try:
            candidate = await _on_context_thread(state, _build_model, args, state.trace)
            model = candidate
            if (expected_account is not None and
                    getattr(getattr(model, "endpoint", None), "account_id", None) != expected_account):
                raise ValueError("credential account changed during activation")
        except Exception:
            await _on_context_thread(state, close_model, candidate)
            model = None
            state.exit_code = 1
            state.pending.clear()
            state.notice("Credentials were saved, but model activation failed. No model request was started.")
        else:
            state.bound_account_id = getattr(getattr(model, "endpoint", None), "account_id", None)
            state.notice(
                "Model ready with reloaded credentials. Backend authorization "
                "will be verified by the next model request; blocked drafts were not "
                "automatically submitted."
            )
        state.auth_required = model is None
        if model is not None:
            state.auth_notice = "Model authentication needed; use /login."
    return model


async def _on_context_thread(state: _UIState, function, /, *args, **kwargs):
    """Run blocking work on the context thread, like ``asyncio.to_thread``."""
    call = functools.partial(contextvars.copy_context().run, function, *args, **kwargs)
    return await asyncio.get_running_loop().run_in_executor(state.context_executor, call)


def _mark_persistence_failed(state: _UIState) -> None:
    state.persistence_failed = True


def _arm_retry(state: _UIState) -> None:
    state.retry = _RetryIntent()


def _end_auto_retry(state: _UIState) -> None:
    """A sample succeeded: its automatic retries, if any, are over (/cancel)."""
    state.auto_retrying = False
    state.retry_cancel_level = None
    state.retry_progress = None
    state.note_activity()


def _set_retry_progress(state: _UIState, progress) -> None:
    state.retry_progress = progress


def _bind_account(state: _UIState, account_id: str) -> None:
    if state.bound_account_id is None:
        state.bound_account_id = account_id


def _query_message(query: str, args, cwd: Path,
                   config: Optional[InteractionConfig] = None) -> Message:
    """The user message for submitted text; raises AttachmentError.

    Local paths follow ``config``'s current enable_workspace, as /config
    last set it, even while a turn runs whose tools keep the policy they
    started with (_turn): these are the user's own files, read when Enter
    accepts the text. Without ``config``, the launch option.
    """
    message = parse_user_prompt(
        query,
        cwd=cwd,
        enabled=args.enable_experimental_media,
        enable_workspace=(args.enable_workspace if config is None
                          else config.get("enable_workspace")),
    )
    require_media_api(message, args.model_api, subject=f"--endpoint-api {args.model_api}")
    return message


def _reads_files(text: str, args) -> bool:
    """Whether _query_message reads files for this text (leading @ references)."""
    return bool(args.enable_experimental_media and split_leading_references(text)[0])


def _reboot_notice(level: Urgency, phase: str) -> str:
    """What a /reboot at ``level`` does to the work in progress; while idle, it
    reboots at once."""
    if phase == "compacting":
        return ("Rebooting right after the compaction in progress, which a reboot never "
                "cancels. /exit exits instead.")
    if level >= Urgency.PREEMPT:
        return ("Rebooting once the current sample or tool call is cancelled, where possible: "
                "a running turn skips the tool calls it hasn't started and continues after "
                "the restart. /exit exits instead.")
    if level >= Urgency.IMMEDIATE:
        return ("Rebooting once the current sample or tool call finishes: a running turn "
                "skips the tool calls it hasn't started and continues after the restart. "
                "/exit exits instead.")
    return ("Rebooting once the current operation allows: a running turn finishes its tool "
            "batch and continues after the restart. /exit exits instead.")


def _has_steers(state: _UIState) -> bool:
    """Whether a running turn has steers to take at its interrupt point. The
    records in front of them aren't steers: a /config change's record alone
    doesn't keep a turn going after its final answer."""
    if not state.turn_active:
        return False
    entry = next((entry for entry in state.pending if not isinstance(entry, _RecordEntry)),
                 None)
    return entry is not None and _steers(entry)


def _steer_count(state: _UIState) -> int:
    """Leading steering submissions in the queue: a running turn takes them as
    steers. A command, or a /task submission, ends the run (see _Submission).
    A wake-up marker in the run is taken with them, but isn't counted."""
    if not state.turn_active:
        return 0
    count = 0
    for entry in state.pending:
        if not _steers(entry):
            break
        count += isinstance(entry, _Submission)
    return count


def _steers(entry) -> bool:
    # A record entry stands in front of the steers it flushed, so a turn takes
    # it with them.
    return (isinstance(entry, (_WakeIntent, _RecordEntry))
            or (isinstance(entry, _Submission) and entry.steers))


def _queued_input(state: _UIState) -> int:
    """The user's queued entries: a wake-up marker or a record entry isn't one."""
    return sum(not isinstance(entry, (_WakeIntent, _RecordEntry)) for entry in state.pending)


def _kept_after_failure(entry, *, cancelled: bool, runs: bool = True) -> bool:
    """Whether a queued entry outlives a turn that failed.

    A record stays, a /config change's or a /cancel's: the command took
    effect when it was typed. After a failure that the user's /cancel settled
    (``cancelled``: RetryState.CANCELLED), everything else stays too, since
    the user chose that ending and queued what comes next: steers wait as
    one follow-up, behind their /steer records, as at any turn's end. After
    any other failure, queued commands stay (/compact, /login: the usual ways
    to recover), but queued text goes, since it may presume the turn's
    outcome. icron's due wake-ups are queued again (_queue_wake). When nothing
    more ``runs`` (a failed checkpoint), only the records with results stay.
    """
    if isinstance(entry, _WakeIntent):
        return False
    if isinstance(entry, _RecordEntry):
        return entry.result is not None or (cancelled and runs)
    return runs and (cancelled or isinstance(entry, UserToolIntent))


def _queued_names(entries) -> list:
    """The user's entries among ``entries``, as a notice names them: each
    command, then the number of messages."""
    names, messages = [], 0
    for entry in entries:
        if isinstance(entry, (_WakeIntent, _RecordEntry)):
            continue
        if isinstance(entry, UserToolIntent):
            names.append(f"/{entry.name}")
        elif isinstance(entry, _ContinueIntent):
            names.append("/continue")
        elif isinstance(entry, _RetryIntent):
            names.append("/retry")
        else:
            messages += 1
    if messages:
        names.append(f"{messages} queued message{'s' if messages != 1 else ''}")
    return names


def _queue_after_failure_notice(kept, dropped) -> Optional[str]:
    """What a failed turn did with the input queued meanwhile (_kept_after_failure):
    what it discarded, and what runs next; None if nothing was queued."""
    def joined(names):
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    def single(names):
        # One command ("/compact"), or one message ("1 queued message").
        return len(names) == 1 and names[0].startswith(("/", "1 "))
    parts = []
    gone, going = _queued_names(dropped), _queued_names(kept)
    if gone:
        parts.append(f"Discarded after the failure, not sent: {joined(gone)}; submit "
                     f"{'it' if single(gone) else 'them'} again explicitly.")
    if going:
        parts.append(f"{joined(going)} {'runs' if single(going) else 'run'} next.")
    return " ".join(parts) or None


def _queue_front(state: _UIState, entry) -> None:
    """Put ``entry`` first in the queue, behind only the records there: they
    go before everything else (_RecordEntry), and keep their order."""
    index = 0
    while index < len(state.pending) and isinstance(state.pending[index], _RecordEntry):
        index += 1
    state.pending.insert(index, entry)


def _take_steers(state: _UIState) -> tuple:
    """What a running turn takes at its interrupt point: the records at the
    front of the queue, at every interrupt point (a record isn't input, so
    input queued before the turn started doesn't hold it back), then the
    steers, if the turn takes steers; this also resets their urgency
    (flushed steers are delivered now)."""
    taken = []
    while state.pending and isinstance(state.pending[0], _RecordEntry):
        taken.append(state.pending.popleft())
    while state.turn_active and state.pending and _steers(state.pending[0]):
        taken.append(state.pending.popleft())
    state.preemption.take()
    return tuple(taken)


@dataclass(frozen=True)
class _Interrupt:
    """What a running turn takes at its interrupt point (_take_interrupt)."""

    records: tuple = ()  # _RecordEntry: written right before the messages
    messages: tuple = ()  # user messages: the steers, and icron's wake-ups


def _take_interrupt(state: _UIState) -> _Interrupt:
    """What a running turn takes at its interrupt point: its steers, with
    icron's message in a wake-up marker's place among them, and the records
    in front of them (_RecordEntry)."""
    records, messages = [], []
    for entry in _take_steers(state):
        if isinstance(entry, _RecordEntry):
            records.append(entry)
        elif not isinstance(entry, _WakeIntent):
            messages.append(entry.message)
        else:
            wakeup = None if state.icron is None else state.icron.take_wakes()
            if wakeup is not None:  # None: withdrawn since it was queued
                messages.append(Message("user", wakeup.text()))
    if messages and state.afk is not None:
        off = state.afk.take_off_message()
        if off is not None:
            messages.insert(0, Message("user", off))
    return _Interrupt(tuple(records), tuple(messages))


def _take_query(state: _UIState, first: _Submission, *, model_ready: bool) -> Tuple[str, UserInteraction]:
    """Between turns: one queued query, including the rest of its late steers.

    A turn starts taking steers only if no older input is pending, so adjacent
    accepted steers necessarily belong to the same turn. Leave other queries
    alone, including plain text accepted between turns or behind a /task.
    A wake *between* two steers keeps its position and can still be withdrawn.
    """
    batch = [first]
    end = 0
    if first.was_steer:
        for index, entry in enumerate(state.pending, 1):
            if isinstance(entry, _Submission) and entry.was_steer:
                end = index
            elif not isinstance(entry, _WakeIntent):
                break
    for _ in range(end):
        entry = state.pending.popleft()
        if isinstance(entry, _WakeIntent):
            entry = _wake_submission(state, model_ready)
        if entry is not None:
            batch.append(entry)
    items = [s.message for s in batch]
    if state.afk is not None:
        off = state.afk.take_off_message()
        if off is not None:
            items.insert(0, Message("user", off))
    return ("\n\n".join(s.text for s in batch), UserInteraction(tuple(items)))


# Records of the user's commands (doc/cli-slash-commands-plan.md): a
# UserToolCall and its UserToolResult, never model input. Their calls name a
# command without its bangs, and a command that takes bangs records their
# number as its ``urgency``.

def _user_call(name: str, arguments: dict) -> UserToolCall:
    return UserToolCall(ToolCall(name, _user_call_id(),
                                 json.dumps(arguments, separators=(",", ":"))))


def _user_call_id() -> str:
    return "user_" + uuid.uuid4().hex


def _record(call: UserToolCall, output: str, *, success: bool = True) -> tuple:
    """A command's record: its call, and its result."""
    return (call, UserToolResult(ToolResult(call.call.call_id, output, success=success)))


def _steer_record(entry: _RecordEntry, *, delivered: bool) -> tuple:
    """A /steer's record: delivered with the steers that follow it, or not,
    when the turn ended before it took them."""
    steers = f"{entry.flushed} steer{'s' if entry.flushed != 1 else ''}"
    return _record(entry.call, f"Delivered {steers} before the next sample." if delivered
                   else "Not delivered as steers: the turn ended first; queued for a follow-up.")


def _recorded(intent: UserToolIntent) -> bool:
    """Whether a command is recorded: /compact, and a /config change (a
    /config read, /login and /quota answer with notices)."""
    if intent.name == "compact":
        return True
    if intent.name != "config":
        return False
    try:
        return "value" in json.loads(intent.arguments_json)
    except ValueError:
        return False


def _command_notice(name: str, result: ToolResult) -> str:
    """The notice of a command that isn't recorded (/login, /quota, a /config
    read): its result, after its name."""
    output = result.output.rstrip()
    head = name if result.success else f"{name} failed"
    return f"{head}:{chr(10) if chr(10) in output else ' '}{output}"


def _quota_query(state: _UIState, loop, token, environment: Environment,
                 call: ToolCall, revision: int) -> None:
    """/quota's thread: run the user tool, tagged for --debug-trace, then post
    its answer to the event loop (_quota_done)."""
    trace = state.trace
    try:
        with (nullcontext() if trace is None
              else trace.operation("quota", context_revision=revision)):
            result = environment.execute_tool_calls((call,)).items[0]
    except Exception:  # not expected: the user tool's guard catches its errors
        result = ToolResult(call.call_id, "User tool failed; provider and credential "
                            "details were withheld.", success=False)
    warning = None if trace is None else trace.take_warning()
    with suppress(RuntimeError):  # the event loop closed: nothing waits for it
        loop.call_soon_threadsafe(_quota_done, state, token, result, warning)


def _quota_done(state: _UIState, token, result: ToolResult, warning: Optional[str]) -> None:
    """/quota's answer, on the event loop: dropped if a stop abandoned it."""
    if warning is not None:
        _safe_notice(state, warning)
    if state.quota is not token:
        return
    state.quota = None
    state.notice(_command_notice("quota", result))


def _intent_call(intent: UserToolIntent) -> UserToolCall:
    """A command's call, as the log records it and the transcript shows it."""
    return UserToolCall(ToolCall(intent.name, _user_call_id(), intent.arguments_json))


def _entry_records(
    entries, *, delivered: bool, renderer: Optional[InteractionItemRenderer] = None,
) -> tuple:
    """The records of record entries (``(call, result)`` pairs), and what to
    show as they're logged: each /steer's call and result, since its steers
    take effect there (a /config change showed its record when it was typed,
    as it took effect then)."""
    records = [entry.record(delivered=delivered) for entry in entries]
    to_show = tuple(
        item for entry, record in zip(entries, records) if entry.result is None
        for item in record
    )
    shown = (
        render_interaction_items(to_show)
        if renderer is None
        else renderer.render_items(to_show)
    )
    return records, shown


async def _log_records(context, state, writer, records, *, display=None) -> None:
    """Log commands' records (``(call, result)`` pairs) and show them, each
    call with its result, as their commands take effect; or else show
    ``display``. Records are audit-only: none is written after a failed
    checkpoint, or where it would come between tool calls and their results."""
    if not records or state.persistence_failed:
        return
    if context.pending_tool_calls() or context.pending_user_tool_calls():
        return
    items = tuple(item for record in records for item in record)
    # A side write: the status line keeps the phase it had (_checkpoint sets
    # "saving"), with its timer.
    phase, started = state.phase, state.phase_started
    try:
        await _append(context, items, state, writer)
    finally:
        state.phase, state.phase_started = phase, started
    state.displays.extend(state.renderer.render_items(items) if display is None else display)


async def _write_leading_records(context, state, writer) -> None:
    """Log the record entries at the front of the queue (_RecordEntry): a
    turn ended before it took them (its steers wait as a follow-up now),
    or they came between turns."""
    entries = []
    while state.pending and isinstance(state.pending[0], _RecordEntry):
        entries.append(state.pending.popleft())
    if entries and not state.closing:
        records, shown = _entry_records(entries, delivered=False, renderer=state.renderer)
        await _log_records(context, state, writer, records, display=shown)


# icron (--enable-icron): its wake-ups, its commands, and its notices.

_CRON_USAGE = ("Usage: /cron in 10m <text>, /cron at 14:30 <text>, /cron every 1h <text>, "
               "/cron clear (your /cron jobs), /cron cancel <job-id>, or /cron alone to list "
               "jobs (units: s, m, h, d). Main's jobs, and all, take cancel! (running code "
               "finishes its run) or cancel!! (it stops). /icron is the same command.")
_CRON_CANCEL_ALL_HINT = ("cron: cancelling every job takes a bang: /cron cancel! all lets "
                         "running code finish its run, and /cron cancel!! all stops it too; "
                         "/cron clear cancels only your /cron jobs.")
# What a cancel does to running code: one ! lets it finish (finish), !! stops it.
_CANCELLED_CODE = {True: "finishes its run", False: "stops at its next await"}
_CRONTAB_GONE = "crontab: /crontab is gone: /cron lists the jobs, and /cron clear cancels yours."
_PY_USAGE = ("Usage: /py <code> runs Python in this process, on icron's watcher thread, with "
             "icron, main, asyncio, and print.")
# /py, the user's Python, is off for now: nobody has used it. True turns it
# back on: the command, and its mentions at startup and in --help.
_PY_ENABLED = False
_PY_DISABLED = "py: /py is disabled."
_DURATION = re.compile(r"([1-9][0-9]*)([smhd])")
_CLOCK_TIME = re.compile(r"([01]?[0-9]|2[0-3]):([0-5][0-9])")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_OWNER = {"main": "main's", "user": "yours", "host": "the host's"}
_ICRON_YIELD_NOTICE = ("Note: the save ends with main yielded to icron. Jobs are not saved, so no "
                       "wake-up will resume it; enter a message to continue.")
_ICRON_RESTART_NOTICE = ("Note: icron jobs, running code, and Python state from before the "
                         "restart were not restored.")
_ICRON_CONTINUE_REFUSAL = ("Nothing to continue: main's last turn yielded to icron, which still "
                           "needs a wake-up. Enter a message instead.")


def _hms(seconds: float) -> str:
    return datetime.fromtimestamp(seconds).strftime("%H:%M:%S")


def _span(seconds: float) -> str:
    """A duration such as 10m, 1h 30m, or 23h 59m 10s."""
    seconds = max(0, int(round(seconds)))
    parts = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        if seconds >= size:
            parts.append(f"{seconds // size}{unit}")
            seconds %= size
    return " ".join(parts[:3]) or "0s"


def _one_line(text: str, limit: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _parse_duration(word: str) -> Optional[int]:
    """/cron's <duration>: a positive whole number and one unit (s, m, h, d)."""
    match = _DURATION.fullmatch(word)
    return None if match is None else int(match.group(1)) * _UNIT_SECONDS[match.group(2)]


def _next_clock_time(word: str, now: float) -> Optional[datetime]:
    """/cron's <HH:MM>: the next such local time, tomorrow once it has passed today."""
    match = _CLOCK_TIME.fullmatch(word)
    if match is None:
        return None
    clock = day_time(int(match.group(1)), int(match.group(2)))
    today = datetime.fromtimestamp(now).date()
    when = datetime.combine(today, clock).astimezone()
    if when.timestamp() <= now:
        when = datetime.combine(today + timedelta(days=1), clock).astimezone()
    return when


def _command_body(text: str, head: str) -> str:
    """What follows a command's word, dedented: /py's code."""
    body = text.lstrip()[len(head):].lstrip(" \t")
    if body.startswith("\n"):
        body = body[1:]
    return textwrap.dedent(body)


def _job_timing(job: IcronJob, now: float) -> str:
    repeat = "once" if job.every is None else f"every {_span(job.every)}"
    if job.state != "running":
        return f"{_hms(job.due)}, in {_span(job.due - now)}, {repeat}"
    if job.kind == "message":
        text = "sent" if job.started is None else f"sent at {_hms(job.started)}"
    else:
        text = ("code waiting to start" if job.started is None
                else f"running code since {_hms(job.started)}")
    return text if job.due is None else f"{text}, next {_hms(job.due)}"


def _job_line(job: IcronJob, now: float) -> str:
    """One pending job, as /cron lists it and /crontab's comments show it:
    whose it is, and the command it came from but /cron, such as /afk."""
    what = job.message if job.message is not None else job.code or ""
    whose = _OWNER[job.origin] + (f", {job.via}" if job.via not in (None, "/cron") else "")
    return f"{job.job_id} ({whose}) {_job_timing(job, now)}: {_one_line(what)}"


def _runs_code(job: IcronJob) -> bool:
    """Whether a job's code is running now: a message job's run is no code."""
    return job.state == "running" and job.kind != "message"


def _cron_list(icron: Icron) -> str:
    now = icron.clock()
    jobs = [job for job in icron.jobs(by="user") if job.pending]
    if not jobs:
        return "cron: no pending jobs."
    lines = [f"cron: {len(jobs)} pending job{'s' if len(jobs) != 1 else ''} (now {_hms(now)}):"]
    lines += [f"  {_job_line(job, now)}" for job in jobs]
    return "\n".join(lines)


def _icron_status(icron: Icron) -> str:
    """icron's part of the status line, or nothing."""
    status = icron.status()
    if status.stalled is not None:
        job_id, seconds = status.stalled
        return f"icron: {job_id} has held the watcher for {int(seconds)}s"
    if status.main_state == "suspended" and not status.undelivered:
        job = status.suspended_on
        if job is None:
            return "icron: main waits for a wake-up"
        if job.due is None or job.state == "running":
            return f"icron: main waits for {job.job_id} (running)"
        return f"icron: main waits for {job.job_id} at {_hms(job.due)}"
    if status.undelivered:
        return f"icron: {status.undelivered} due"
    running = sum(job.state == "running" and job.kind != "message" for job in status.jobs)
    dues = [job.due for job in status.jobs if job.due is not None]
    parts = [f"{running} running"] if running else []
    if dues:
        parts.append(f"{len(dues)} job{'s' if len(dues) != 1 else ''}, next {_hms(min(dues))}")
    return f"icron: {', '.join(parts)}" if parts else ""


def _yield_notice(job: Optional[IcronJob], now: float) -> str:
    if job is None:
        return ("main yielded to icron, but nothing that could resume it is pending; it waits "
                "for your message.")
    if job.due is None or job.state == "running":
        return (f"main yielded to icron; it waits for job {job.job_id} (running code), unless "
                "you write first.")
    if job.kind != "message":
        # Code resumes main with its message (main.resume) or its end, not by firing.
        return (f"main yielded to icron; it waits for job {job.job_id}'s code, next run at "
                f"{_hms(job.due)} (in {_span(job.due - now)}), to message it or end, unless you "
                "write first.")
    return (f"main yielded to icron; job {job.job_id} resumes it at {_hms(job.due)} "
            f"(in {_span(job.due - now)}), unless you write first.")


def _queue_wake(state: _UIState) -> None:
    """On the event loop: queue the delivery of icron's due wake-ups, as text
    the user typed now would be. One marker stands for all of them. While
    the CLI needs authentication they wait in icron, with one notice."""
    icron = state.icron
    if icron is None or state.closing or state.persistence_failed:
        return
    count = icron.undelivered()
    if not count or any(isinstance(entry, _WakeIntent) for entry in state.pending):
        return
    if state.auth_required:
        if not state.icron_auth_noticed:
            state.icron_auth_noticed = True
            due = "1 wake-up is" if count == 1 else f"{count} wake-ups are"
            state.notice(f"icron: {due} due; delivered once the model is ready (/login).")
        return
    state.icron_auth_noticed = False
    state.pending.append(_WakeIntent())
    state.changed.set()


def _wake_submission(state: _UIState, model_ready: bool) -> Optional[_Submission]:
    wake = state.icron.take_wakes() if model_ready and state.icron is not None else None
    if wake is None:  # withdrawn, or still waiting for a model
        return None
    text = wake.text()
    return _Submission(text, Message("user", text))


def _waits_for_icron(state: _UIState) -> bool:
    """True while main is suspended: its last turn yielded to icron."""
    return state.icron is not None and state.icron.main.state == "suspended"


def _afk_may_enable(state: _UIState) -> bool:
    """Whether AFK's trigger ([afk] auto_enable, /autoafk) may turn it on now:
    once the session is ready, and not while it stops or reboots, or after a
    failed checkpoint."""
    return (state.ready and state.stop_level is None and state.reboot is None
            and not state.persistence_failed)


def _post(loop, function, *args) -> None:
    """Run function on the event loop thread, from any thread."""
    try:
        loop.call_soon_threadsafe(function, *args)
    except RuntimeError:
        pass  # the event loop has closed


def _last_user_text(context: InteractionContext) -> str:
    """The raw log's last user message, as the report of a turn without one."""
    for item in reversed(context.items):
        if isinstance(item, Message) and item.role == "user":
            return message_summary(item)
    return ""


def _safe_notice(state: _UIState, text: str) -> None:
    with suppress(OSError, ValueError):
        state.notice(text)


# Reboots (/reboot, compaction_coldstart_reboot): the CLI shuts down as on
# exit, then runs its own command line again, with --rebooted. The restarted
# CLI resumes the save on the code as it is now, and goes on where this one
# stopped (see _Rebooted).

# Ends a restarted CLI's command line. With "=check", the CLI only loads its
# code and parses its options, then exits: the start check (_check_reboot).
_REBOOTED_OPTION = "--rebooted"
# Names the descriptor of an unlinked file that holds what a restarted CLI
# carries over (_reboot_state): it survives exec and leaves nothing behind.
_REBOOT_STATE_FD = "PYTHIA_INTERACTION_REBOOT_FD"
# Names the descriptor of the save's lifetime lock (_save_lock), which the
# restarted CLI goes on holding (_locked_save).
_REBOOT_LOCK_FD = "PYTHIA_INTERACTION_REBOOT_LOCK_FD"
_REBOOT_STATE_VERSION = 1
_REBOOT_CHECK_SECONDS = 60
_REBOOT_CAUSES = ("/reboot", "coldstart")
# This process's command line (_command_line), set by main() when it parses
# the process's own arguments; otherwise None, and the CLI can't reboot.
_reboot_argv: Optional[list] = None


def _command_line() -> Optional[list]:
    """This process's command line, interpreter options included, without
    the --rebooted that a reboot appended; None if it can't be known.

    Python 3.9 has no ``sys.orig_argv``: there, only a module run with -m or
    a script runs again, without interpreter options.
    """
    if not sys.executable:
        return None
    original = getattr(sys, "orig_argv", None)
    if original:
        argv = [sys.executable, *original[1:]]
    else:
        spec = getattr(sys.modules.get("__main__"), "__spec__", None)
        if spec is not None and spec.name:
            argv = [sys.executable, "-m", spec.name, *sys.argv[1:]]
        elif sys.argv and sys.argv[0] not in ("", "-c"):
            argv = [sys.executable, *sys.argv]
        else:
            return None
    if len(argv) > 1 and argv[-1] == _REBOOTED_OPTION:
        argv.pop()
    return argv


def _reboot_command() -> Optional[list]:
    """The restarted CLI's command line, or None (see _reboot_argv)."""
    return None if _reboot_argv is None else [*_reboot_argv, _REBOOTED_OPTION]


def _reboot_refusal(state: _UIState) -> Optional[str]:
    """Why the CLI can't reboot now, as a clause, or None.

    It never reboots while icron has jobs or wake-ups: they live only in this
    process. (icron's Python state goes, as on any restart.) AFK's job is the
    exception: the restarted CLI schedules it again (Afk.freeze, Afk.restore).
    """
    if _reboot_command() is None:
        return "this process's command line isn't known, so it can't be run again"
    if state.persistence_failed:
        return "a checkpoint failed, and unsaved state remains in memory"
    if state.icron is not None:
        status = state.icron.status()
        afk_job = None if state.afk is None else state.afk.job_id
        jobs = [job for job in status.jobs if job.job_id != afk_job]
        if jobs:
            count = len(jobs)
            return (f"icron has {count} pending job{'s' if count != 1 else ''}, and jobs "
                    "live only in this process (/cron lists them)")
        if status.undelivered or status.main_state == "suspended":
            return "main waits for an icron wake-up, which lives only in this process"
    return None


def _coldstart_reboot(state: _UIState, *, pointer: bool = False) -> None:
    """compaction_coldstart_reboot, after a coldstart compaction: request a
    reboot, unless an exit is pending or _reboot_refusal objects.

    ``pointer`` is for /compact's compaction, which runs between turns: the
    restarted CLI then has the model follow its pointer at once, as the turn
    of an automatic compaction continues. A /reboot typed during /compact
    becomes this reboot; otherwise a pending reboot stays as it is.
    """
    if state.closing:
        return
    if state.reboot is not None:
        if pointer:
            state.reboot.cause, state.reboot.pointer = "coldstart", True
        return
    refusal = _reboot_refusal(state)
    if refusal is not None:
        state.notice(f"compaction_coldstart_reboot: not rebooting, since {refusal}.")
        return
    state.reboot = _Reboot("coldstart", pointer=pointer)


_POINTER_RESUME_NOTICE = (
    "Note: resumed save ends with /compact's coldstart pointer, which the model hasn't "
    "followed yet. No model request was started; enter /continue to have the model "
    "follow it, or a query to continue with a new message.")


def _follow_pointer(state: _UIState, context: InteractionContext) -> None:
    """After /compact's coldstart compaction: the model follows the pointer at
    once, as within the turn of an automatic compaction. The pointer is a user
    message that asks the model to update the summary and pick up where the
    log left off, so a continuation (/continue) goes first in the queue,
    behind only the records of /config changes made meanwhile, which are
    logged first (_queue_front). Input typed meanwhile waits for that turn to
    end, as input queued before any turn does (a steer never overtakes older
    input).

    An exit wins, and a reboot that is to follow the pointer does so itself
    (_coldstart_reboot). Even after an icron yield, /compact's coldstart
    pointer runs at once so the model updates the summary on the fresh prefix
    and picks up where it left off (any live icron jobs stay intact).
    """
    if state.closing or (state.reboot is not None and state.reboot.pointer):
        return
    _queue_front(state, _ContinueIntent())
    state.changed.set()


def _check_reboot() -> Optional[str]:
    """The start check: the restarted CLI's command line with --rebooted=check,
    which loads the current code and parses the options. None if it passes,
    else why not, as a clause. It blocks: run it off the event loop."""
    command = _reboot_command()
    if command is None:
        return "this process's command line isn't known"
    try:
        check = subprocess.run([*command[:-1], f"{_REBOOTED_OPTION}=check"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, timeout=_REBOOT_CHECK_SECONDS)
    except subprocess.TimeoutExpired:
        return f"the restarted CLI's start check didn't finish within {_REBOOT_CHECK_SECONDS} s"
    except OSError as exc:
        return f"the restarted CLI's start check couldn't run ({exc.strerror or type(exc).__name__})"
    if check.returncode == 0:
        return None
    lines = [line for line in check.stderr.decode("utf-8", "replace").splitlines()
             if line.strip()]
    detail = f": {_one_line(lines[-1], 240)}" if lines else ""
    return (f"the restarted CLI would fail to start (its start check exited with status "
            f"{check.returncode}{detail})")


async def _reboot_ready(state: _UIState, context: InteractionContext,
                        writer: InteractionSaveWriter) -> bool:
    """Whether the session shuts down now for its requested reboot.

    The reboot is dropped, with a notice, if _reboot_refusal now objects (as
    when main scheduled an icron job meanwhile), or if the start check fails.
    A turn that it ended then continues here, and a pointer it was to follow
    is followed here. Either way, the records of the /reboot commands that
    asked for it are logged with its outcome, where it ended the turn, after
    the records of commands since then, such as a /config change.
    """
    reboot, phase = state.reboot, state.phase
    refusal = _reboot_refusal(state)
    if refusal is None:
        state.set_phase("rebooting")
        try:
            refusal = await asyncio.get_running_loop().run_in_executor(None, _check_reboot)
        except Exception as exc:  # dropped below, so that the loop never retries it
            refusal = f"the restarted CLI's start check failed ({type(exc).__name__})"
    if state.closing:
        return False  # an exit came meanwhile: it wins, and drops the records
    await _write_leading_records(context, state, writer)
    if refusal is None:
        # Before ``ready``: a reboot whose records can't be saved doesn't happen.
        await _log_records(context, state, writer, [
            _record(call, "The CLI restarts on the current code"
                    + (", and the model follows the coldstart pointer." if reboot.pointer
                       else "; the turn continues after the restart." if reboot.continues
                       else "."))
            for call in reboot.calls])
        reboot.ready = True
        state.notice("Rebooting: the CLI restarts on the current code"
                     + (", and the model follows the coldstart pointer." if reboot.pointer
                        else " and continues the turn." if reboot.continues else "."))
        return True
    state.reboot = None
    await _log_records(context, state, writer, [
        _record(call, f"Reboot cancelled: {refusal}.", success=False) for call in reboot.calls])
    state.set_phase(phase)
    state.preemption.take()  # a /reboot! or /reboot!! flush: nothing waits for it now
    state.notice(f"Reboot cancelled: {refusal}."
                 + (" The model follows the coldstart pointer here." if reboot.pointer
                    else " The turn continues here." if reboot.continues else ""))
    if reboot.continues or reboot.pointer:
        _queue_front(state, _ContinueIntent())
    if state.pending:
        state.changed.set()  # run the queue: the continuation first, if any
    return False


def _reboot_state(state: _UIState, config: InteractionConfig, queued=None) -> dict:
    """What the restarted CLI carries over (_Rebooted), as JSON. ``queued`` is
    the queue as it was before the session's last stop, by default the queue."""
    initial = config.initial_values()
    changes = {key: value for key, value in config.values().items() if value != initial[key]}
    queue = []
    for entry in (state.pending if queued is None else queued):
        if isinstance(entry, _Submission):
            queue.append({"kind": "text", "text": entry.text, "steers": entry.steers,
                          "message": interaction_item_to_dict(entry.message),
                          **({"was_steer": True} if entry.was_steer else {})})
        elif isinstance(entry, UserToolIntent):
            queue.append({"kind": "command", "name": entry.name,
                          "arguments_json": entry.arguments_json})
        elif isinstance(entry, (_ContinueIntent, _RetryIntent)):
            # A retry's ticket belongs to this process; /continue reads the
            # log, which has the failure too.
            queue.append({"kind": "continue"})
        # icron has no wake-ups to carry (_reboot_refusal), and a record entry
        # was logged when its turn ended, or before the reboot's own records
        # (_write_leading_records); a /config change carries over in "config".
    carried = {
        "version": _REBOOT_STATE_VERSION, "cause": state.reboot.cause,
        "continues": state.reboot.continues, "config": changes,
        "draft": {"text": state.editor.text, "cursor": state.editor.cursor},
        "queue": queue, "exit_code": state.exit_code,
    }
    if state.afk is not None and state.afk.carried is not None:
        # Optional keys, so the version stays: older code ignores "afk_text"
        # and "autoafk", and reads "afk" in the shape it always had.
        carried.update(json.loads(json.dumps(state.afk.carried)))
    if state.auto is not None and state.auto.on:
        carried["auto"] = json.loads(json.dumps(state.auto.freeze()))
    return carried


def _parse_reboot_state(data) -> _Rebooted:
    """The _Rebooted of _reboot_state's JSON. Raises KeyError, TypeError, or
    ValueError for anything else. The ``shown`` and ``call_id`` fields that
    the code of 2d1d5d5 to ee11c6a wrote, for items it showed when queued, are
    ignored: the restarted CLI shows each item when it takes effect."""
    if not isinstance(data, dict) or data.get("version") != _REBOOT_STATE_VERSION:
        raise ValueError("unknown reboot state")
    cause, config, draft, queued = data["cause"], data["config"], data["draft"], []
    text, cursor, exit_code = draft["text"], draft["cursor"], data["exit_code"]
    if (cause not in _REBOOT_CAUSES or not isinstance(config, dict)
            or not isinstance(text, str) or not _is_int(cursor) or not _is_int(exit_code)):
        raise ValueError("invalid reboot state")
    for entry in data["queue"]:
        kind = entry["kind"]
        if kind == "text":
            message = interaction_item_from_dict(entry["message"])
            if not (isinstance(entry["text"], str) and isinstance(message, Message)
                    and message.role == "user"):
                raise ValueError("invalid queued text")
            steers = entry["steers"] is True
            queued.append(_Submission(entry["text"], message, steers,
                                      was_steer=steers and entry.get("was_steer") is True))
        elif kind == "command":
            if not (isinstance(entry["name"], str) and isinstance(entry["arguments_json"], str)):
                raise ValueError("invalid queued command")
            queued.append(UserToolIntent(entry["name"], entry["arguments_json"]))
        elif kind == "continue":
            queued.append(_ContinueIntent())
        else:
            raise ValueError("invalid queued input")
    return _Rebooted(cause=cause, continues=data["continues"] is True, config=config,
                     draft=Editor(text, min(max(cursor, 0), len(text))),
                     queue=tuple(queued), exit_code=exit_code, **_parse_afk_state(data))


def _parse_afk_state(data: dict) -> dict:
    """_Rebooted's AFK fields from the reboot state's "afk", "afk_text" (or
    "afk_note", as 33b31af wrote it), "autoafk", and "auto". What can't be
    read goes, with afk_warning, never the rest of the state, which a
    coldstart reboot's pointer needs."""
    afk, autoafk, auto, lost = data.get("afk"), data.get("autoafk"), data.get("auto"), []
    text = data.get("afk_text", data.get("afk_note"))
    if afk is not None and not (_is_afk_state(afk) and (text is None or _is_afk_text(text))):
        afk = None
        lost.append("AFK")
    if autoafk is not None and not _is_autoafk_state(autoafk):
        autoafk = None
        lost.append("AFK's rules")
    if auto is not None and not _is_auto_state(auto):
        auto = None
        lost.append("auto mode")
    warning = ", ".join(lost[:-1]) + (" or " if len(lost) > 1 else "") + (lost[-1] if lost else "")
    return {"afk": afk, "afk_text": None if afk is None else text, "autoafk": autoafk,
            "auto": auto, "afk_warning": warning or None}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_afk_state(afk) -> bool:
    """Afk.freeze's state: since, a time; due and until, times or null."""
    return (isinstance(afk, dict) and set(afk) == {"since", "due", "until"}
            and _is_time(afk["since"])
            and all(afk[key] is None or _is_time(afk[key]) for key in ("due", "until")))


def _is_afk_text(text) -> bool:
    """Afk.freeze's text: what /afk added to its reminders."""
    return isinstance(text, str) and bool(text.strip()) and len(text) <= IcronLimits().max_chars


def _is_autoafk_state(state) -> bool:
    """Afk.freeze's rules state: seen and count_from, times; armed, a boolean;
    on_at, a time, while AFK is on; and enable and disable, the rules that
    commands or auto mode changed (_is_rules). Or when, in 33b31af's shape:
    the one rule that turned AFK on, or null."""
    required = {"seen", "count_from", "armed"}
    optional = {"on_at", "enable", "disable", "when", "announced", "pending_off"}
    if not (isinstance(state, dict) and required <= set(state) <= required | optional
            and _is_time(state["seen"]) and _is_time(state["count_from"])
            and isinstance(state["armed"], bool)
            and ("on_at" not in state or _is_time(state["on_at"]))
            and ("announced" not in state or isinstance(state["announced"], bool))
            and ("pending_off" not in state or _is_afk_text(state["pending_off"]))):
        return False
    if "when" in state and not (state["when"] is None or _is_rule(state["when"])):
        return False
    return all(_is_rules(state[key]) for key in ("enable", "disable") if key in state)


def _is_rules(rules) -> bool:
    """One kind's rules as Afk carries them: [rule, source] pairs, a rule as
    parse_afk_when reads it, at most one per class."""
    if not (isinstance(rules, list) and all(
            isinstance(pair, list) and len(pair) == 2 and _is_rule(pair[0])
            and pair[1] in AFK_SOURCES for pair in rules)):
        return False
    return afk_rules_error([parse_afk_when(rule) for rule, _source in rules]) is None


def _is_rule(text) -> bool:
    try:
        return isinstance(text, str) and parse_afk_when(text) is not None
    except ValueError:
        return False


def _is_auto_state(auto) -> bool:
    """Auto.freeze's state: since, a time; and saved, Afk.save's state with
    the approval mode."""
    if not (isinstance(auto, dict) and set(auto) == {"since", "saved"}
            and _is_time(auto["since"]) and isinstance(auto["saved"], dict)):
        return False
    saved = auto["saved"]
    if not (set(saved) == {"enable", "disable", "enable_changed", "disable_changed", "afk",
                           "approval"}
            and _is_rules(saved["enable"]) and _is_rules(saved["disable"])
            and isinstance(saved["enable_changed"], bool)
            and isinstance(saved["disable_changed"], bool)
            and (isinstance(saved["approval"], bool) or saved["approval"] == _APPROVAL_EXEC)):
        return False
    afk = saved["afk"]
    return afk is None or (
        isinstance(afk, dict) and set(afk) == {"since", "text", "on_at", "until"}
        and _is_time(afk["since"]) and (afk["text"] is None or _is_afk_text(afk["text"]))
        and all(afk[key] is None or _is_time(afk[key]) for key in ("on_at", "until")))


def _is_time(value) -> bool:
    """Seconds since the epoch, as JSON carries them."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _take_reboot_state() -> _Rebooted:
    """What the replaced process left this restarted CLI (_reboot_exec). It
    closes the descriptor that the state came in, and never raises."""
    name = os.environ.pop(_REBOOT_STATE_FD, None)  # command sessions don't inherit it
    if name is None:
        return _Rebooted(warning="it got no state from the process it replaced")
    try:
        descriptor = int(name)
        if descriptor < 3:
            raise ValueError("not a state file's descriptor")
        with os.fdopen(descriptor, "rb") as file:
            file.seek(0)
            return _parse_reboot_state(json.loads(file.read().decode("utf-8")))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return _Rebooted(warning=f"its state couldn't be read ({type(exc).__name__})")


def _rebooted_goes_on(rebooted: Optional[_Rebooted],
                      context: InteractionContext) -> Optional[str]:
    """How a restarted CLI goes on at once, without a new message, or None.

    "turn": it continues the turn that the reboot ended, as /continue would.
    "pointer": the save ends with the coldstart pointer of the /compact that
    caused the reboot, and the model follows it: it updates the summary and
    picks up where the log left off, as after an automatic compaction. The
    cause and the save decide this, not _Reboot.pointer, so that a process on
    older code, which doesn't mark it, gets the same. A plain /reboot never
    continues an uncompacted icron yield, while a coldstart checkpoint replaces
    the prior yield and proceeds with its pointer.
    """
    if rebooted is None or Icron.yield_recorded_in(context.items):
        return None
    if rebooted.cause == "coldstart" and _ends_with_coldstart_compact(context):
        return "pointer"
    if rebooted.continues and turn_tail(context.items).unfinished:
        return "turn"
    return None


def _rebooted_notice(rebooted: _Rebooted, goes_on: Optional[str]) -> str:
    """The restarted CLI's startup line; ``goes_on`` as _rebooted_goes_on,
    if the CLI samples."""
    if rebooted.cause is None:
        return (f"Note: this CLI restarted for a reboot, but {rebooted.warning}: the draft, "
                "queued input, and /config changes were not carried over.")
    cause = ("/reboot" if rebooted.cause == "/reboot"
             else "a coldstart compaction (compaction_coldstart_reboot)")
    return (f"Rebooted after {cause}: this is the current code"
            + {"turn": "; the turn continues.",
               "pointer": "; the model follows the coldstart pointer."}.get(goes_on, "."))


class _Rebooting(Exception):
    """Raised by _run and _run_headless once the session has shut down for a
    reboot, with what the restarted CLI carries over; main() then runs it."""

    def __init__(self, state: dict) -> None:
        super().__init__("rebooting")
        self.state = state


def _reboot_exec(state: dict, lock: Optional[SaveLock] = None) -> int:
    """Replace this process with the restarted CLI, which goes on holding the save's
    ``lock``, if it's held; returns only on failure."""
    command = _reboot_command()
    if command is None:  # _reboot_refusal checked it
        print("interaction CLI failed: the reboot can't run this process's command line "
              "again; rerun it with --resume to continue from the save.", file=sys.stderr)
        return 1
    with tempfile.TemporaryFile() as file:
        file.write(json.dumps(state, ensure_ascii=False).encode("utf-8"))
        file.flush()
        os.set_inheritable(file.fileno(), True)
        environment = {**os.environ, _REBOOT_STATE_FD: str(file.fileno())}
        if lock is not None:
            os.set_inheritable(lock.fileno(), True)
            environment[_REBOOT_LOCK_FD] = str(lock.fileno())
        with suppress(OSError, ValueError):
            sys.stdout.flush()
            sys.stderr.flush()
        try:
            os.execve(command[0], command, environment)
        except OSError as exc:
            print(f"interaction CLI failed: the reboot couldn't run {command[0]} "
                  f"({exc.strerror or type(exc).__name__}); rerun the command with --resume "
                  "to continue from the save.", file=sys.stderr)
            return 1


def _requires_approval(mode: Union[bool, str], name: str) -> bool:
    """Whether --require-tool-approval's ``mode`` has the user approve a model
    call of the tool ``name`` before it runs: every call (True), every one but
    those of _APPROVAL_EXEMPT_IN_EXEC (exec), or none (False)."""
    if mode == _APPROVAL_EXEC:
        return name not in _APPROVAL_EXEMPT_IN_EXEC
    return mode is True


def _tool_approval_argument(value: str) -> Union[bool, str]:
    """--require-tool-approval's value: True or False, as _boolean_argument
    reads them, or exec (_APPROVAL_EXEC)."""
    if isinstance(value, str) and value.casefold() == _APPROVAL_EXEC:
        return _APPROVAL_EXEC
    try:
        return _boolean_argument(value)
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError("expected True, False, or exec") from None


def _approval_seconds_argument(key: str, low: int, high: int):
    """The type of a tool-approval timer's option: a whole number of seconds,
    from ``low`` to ``high``, as /config ``key`` reads it, but not null."""
    def seconds(value: str) -> int:
        try:
            parsed = parse_config_literal(key, value)
        except ConfigError:
            parsed = None
        if parsed is None:
            raise argparse.ArgumentTypeError(
                f"expected a whole number of seconds from {low} to {high}")
        return parsed
    return seconds


def _shown_items(state: _UIState, config) -> Tuple[DisplayItem, ...]:
    """The items to show now: as rendered, or with assistant messages as
    written while display_assistant is plain. It is read live, so that a
    /config change applies from the next item shown."""
    items = tuple(state.displays)
    if config.get("display_assistant") != "plain":
        return items
    return tuple(replace(item, is_markdown=False) if item.is_markdown else item for item in items)


def _cli_renderer(args, approval: Union[bool, str] = False) -> InteractionItemRenderer:
    """How the CLI shows the model's tool calls: exec_command's workdir when
    it isn't --cwd, and a call that awaits approval in full."""
    return InteractionItemRenderer(
        cwd=str(Path(getattr(args, "cwd", ".")).expanduser().resolve()),
        awaits_approval=functools.partial(_requires_approval, approval),
        show_raw_tool_call_ids=bool(getattr(args, "debug_raw_tool_call_ids", False)),
        display_ids=ToolCallDisplayIds(),
    )


def _call_arguments(call: ToolCall) -> object:
    """A tool call's arguments as they decode, or None if they don't."""
    try:
        return json.loads(call.arguments_json)
    except ValueError:
        return None


def _begin_tool_approval(state: _UIState, request: _ToolApproval) -> None:
    """Publish an approval request and its slash-command affordance. The call
    ID tells a batch's calls of one tool apart. The prompt names the timers
    that apply: auto-approval, which has a phase of its own, and a ui call's
    countdown."""
    call = request.call
    state.pending_tool_approval = request
    state.set_phase(f"{'approval' if request.auto is None else 'auto-approval'}: {call.name}")
    shown_id = state.renderer.display_call_id("tool", call.call_id)
    text = f"Approve tool call {call.name!r} ({shown_id})? /yes or /no [reason]."
    if request.auto is not None:
        text += (f" Without an answer, it's approved in {request.auto}s; /hold keeps it "
                 "waiting.")
    if request.countdown is not None:
        text += (f" After {'/yes' if request.auto is None else 'approval'}, it waits "
                 f"{request.countdown}s before it runs, so that you can bring another window "
                 "to the front.")
    state.notice(text)


def _auto_approved(state: _UIState, request: _ToolApproval) -> None:
    """On the event loop: say that the timer approved ``request``'s call, and
    show the countdown of a call that counts down."""
    name = request.call.name
    text = f"Tool call {name!r} approved automatically: no answer in {request.auto}s."
    if request.countdown is not None:
        text += (f" It runs in {request.countdown}s; /yes runs it now, /no [reason] "
                 "withdraws it.")
        if state.pending_tool_approval is request:
            state.set_phase(f"countdown: {name}")
    state.notice(text)


def _end_tool_approval(state: _UIState, request: _ToolApproval) -> None:
    if state.pending_tool_approval is request:
        state.pending_tool_approval = None
        state.set_phase(f"tool: {request.call.name}")


def _not_approved_output(reason: Optional[str] = None) -> str:
    """The tool result for a denial, with the user's optional reason."""
    if reason is None:
        return _TOOL_NOT_APPROVED_OUTPUT
    return f"Tool call not approved: {_one_line(reason, 512)}"


class _CliHost(TurnHost):
    """The CLI's side of the shared turn loop.

    Its methods run on the context thread. Every change to terminal state is
    posted to the event loop thread, in order, so the redraw (which copies and
    clears ``state.displays``) never races an update. Posted changes run
    before the turn's outcome reaches ``_drive_interaction``.
    """

    def __init__(self, state: _UIState, writer: InteractionSaveWriter, loop,
                 steering=False, config=None, context=None) -> None:
        self._state, self._writer, self._loop = state, writer, loop
        self._steering = steering
        self._config = config  # the turn's InteractionConfigSnapshot
        self._context = context  # the turn's context, for records at its interrupt points

    def _post(self, function, *args) -> None:
        self._loop.call_soon_threadsafe(function, *args)

    def _on_loop(self, function, *args):
        """Run function on the event loop thread and wait for its result."""
        future = concurrent.futures.Future()

        def run():
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(function(*args))
                except BaseException as exc:
                    future.set_exception(exc)
        self._loop.call_soon_threadsafe(run)
        return future.result()

    def interrupt(self):
        """Right before a sample: text submitted since becomes steers.

        Queued commands (/compact, /login) wait for the turn to end, and a
        steer never overtakes one queued before it. Each steer's attachments
        were read when Enter accepted it. icron's due wake-ups among the
        steers come as its message (_take_interrupt). The records waiting at
        the front of the queue (of /config changes, and of the /steer
        commands that flushed the steers) are logged first, steers or not;
        a /steer's record shows there, as it takes effect, and the turn loop
        shows the steers' [user] messages after it (a steer showed only its
        queue item when it was accepted, _steer_item). The messages that the
        media and ui tools queued come before the steers (Outbox.take).
        """
        if not self._steering or self._state.closing:
            return super().interrupt()
        taken = self._on_loop(_take_interrupt, self._state)
        if self._state.closing:
            return Interrupt.STOP
        if taken.records and self._context is not None:
            records, shown = _entry_records(taken.records, delivered=True, renderer=self._state.renderer)
            self.append(self._context, tuple(item for record in records for item in record))
            if shown:
                self.show(shown)
        # The model's own attachments and screenshots, queued by this turn's
        # tool calls (or by a turn that ended before an interrupt point took
        # them), then what the user typed meanwhile.
        outbox = self._state.outbox
        messages = (*(() if outbox is None else outbox.take()), *taken.messages)
        if not messages:
            return Interrupt.CONTINUE
        return Steer(messages)

    def append(self, context, items) -> None:
        context.extend(items)
        self.phase("saving")
        try:
            self._writer.save(context.copy())
        except Exception:
            self._post(_mark_persistence_failed, self._state)
            raise

    def show(self, items) -> None:
        self._post(self._state.displays.extend, tuple(items))

    def phase(self, phase: str) -> None:
        self._post(self._state.set_phase, phase)

    def tool_phase(self, call) -> None:
        self.phase(f"tool: {call.name}")

    @property
    def renderer(self) -> InteractionItemRenderer:
        return self._state.renderer

    def tool_approval(self, call) -> Optional[ToolResult]:
        """Ask the terminal for /yes or /no before one model tool call, with
        the timers that apply (_approval_timers). A call that gets no answer
        is approved when the auto-approval timer ends, unless /hold stopped
        it. A call that counts down then waits before it runs; meanwhile /yes
        runs it at once, and /no withdraws the approval. A stop, a reboot or
        a steer ends each wait, and the call doesn't run."""
        if not _requires_approval(self._state.require_tool_approval, call.name):
            return None
        request = _ToolApproval(call, *self._approval_timers(call))
        self._post(_begin_tool_approval, self._state, request)
        try:
            while True:
                request.wait(0.1)
                stage = request.stage()
                # After the approval: the countdown runs, or it has just ended.
                counted = (stage == "counting"
                           or (stage == "approved" and request.countdown is not None))
                if self._state.closing or self._state.stop_level is not None:
                    return ToolResult(
                        call.call_id, _TOOL_COUNTDOWN_STOPPED_OUTPUT if counted
                        else _TOOL_APPROVAL_STOPPED_OUTPUT, success=False,
                    )
                if self.reboot_requested():
                    return ToolResult(
                        call.call_id, _TOOL_COUNTDOWN_REBOOT_OUTPUT if counted
                        else _TOOL_APPROVAL_REBOOT_OUTPUT, success=False,
                    )
                if self.should_steer():
                    return ToolResult(
                        call.call_id, _TOOL_COUNTDOWN_STEER_OUTPUT if counted
                        else _TOOL_APPROVAL_STEER_OUTPUT, success=False,
                    )
                # After the checks above: a stop, a reboot or a steer that came
                # by the timer's end wins over it.
                if request.auto_approve() is not None:
                    self._post(_auto_approved, self._state, request)
                    stage = request.stage()
                if stage == "approved":
                    return None
                if stage == "denied":
                    return ToolResult(
                        call.call_id,
                        _not_approved_output(request.denial_reason),
                        success=False,
                    )
        finally:
            self._post(_end_tool_approval, self._state, request)

    def _approval_timers(self, call) -> Tuple[Optional[int], Optional[int]]:
        """``call``'s timers, in seconds, or None where one doesn't apply: how
        long it waits for an answer before it's approved on its own
        (tool_approval_auto_seconds), and how long it then waits before it
        runs (tool_approval_ui_countdown_seconds), for a call of the ui tool
        that the tool would run (UiTool.counts_down).

        Both come from the live config, as it is at the prompt, not from the
        turn's: a /config change applies at the next prompt, even within a
        turn, so that turning auto-approval off takes effect at once. A host
        without the session's config (in tests) takes the turn's.
        """
        config = self._state.config
        snapshot = self._config if config is None else config.snapshot()
        auto = getattr(snapshot, "tool_approval_auto_seconds", None)
        countdown = getattr(snapshot, "tool_approval_ui_countdown_seconds", None)
        ui = self._state.ui
        if countdown is not None and (ui is None or call.name != UI_TOOL_NAME
                                      or not ui.counts_down(_call_arguments(call))):
            countdown = None
        return auto, countdown

    def should_stop(self) -> bool:
        # A stop at IMMEDIATE or above: start no new sample or tool call.
        level = self._state.preemption.stop_level
        return level is not None and level >= Urgency.IMMEDIATE

    def stop_requested(self) -> bool:
        # A stop at any level: sample no more (/exit lets the batch finish).
        return self._state.closing or self._state.preemption.stop_level is not None

    def should_steer(self) -> bool:
        # Flushed steers wait for the interrupt point. A flush for /reboot! or
        # /reboot!! alone skips operations but has no steers to deliver, so a
        # final answer still ends the turn.
        return (self._steering and self._state.preemption.due()
                and self._on_loop(_has_steers, self._state))

    def skipped_output(self) -> str:
        reboot = self._state.reboot
        if reboot is not None and reboot.urgency >= Urgency.IMMEDIATE:
            return REBOOT_SKIPPED_OUTPUT
        return super().skipped_output()

    def reboot_requested(self) -> bool:
        return self._state.reboot is not None

    def compacted(self, result) -> None:
        note = _drift_note(self._writer) if result.protocol == "coldstart" else None
        if note is not None:
            self.notice(note)
        # Whether to reboot, as the live config says now: a /config change
        # during the turn counts, as for the compaction itself (compaction_config).
        live = self._state.config
        snapshot = self._config if live is None else live.snapshot()
        if (result.protocol == "coldstart" and snapshot is not None
                and snapshot.compaction_coldstart_reboot):
            # Synchronously: the interrupt point that follows must see it.
            self._on_loop(_coldstart_reboot, self._state)

    def compaction_config(self, config):
        """The turn's config, ``config``, with the live config's compaction
        settings as they are at this compaction point: a /config change to
        one, such as auto_compaction_context_tokens, reaches the turn's next
        compaction point, as tool approval's timers reach its next prompt,
        while the rest of the config stays the turn's. A host without the
        session's config (in tests) takes the turn's."""
        live = self._state.config
        merge = getattr(config, "with_compaction", None)
        return config if live is None or merge is None else merge(live.snapshot())

    def preemptible(self, cancel, *, retry=False):
        return self._state.preemption.operation(cancel, retry=retry)

    def log_path(self):
        save = getattr(self._writer, "cli_save", None)
        return self._writer.path if save is None else save.shown

    def compaction_log(self, environment):
        return _compaction_log(self._writer, environment)

    @contextmanager
    def trace(self, op: str, **tags):
        trace = self._state.trace
        if trace is None:
            yield
            return
        try:
            with trace.operation(op, **tags):
                yield
        finally:
            warning = trace.take_warning()
            if warning is not None:
                self.notice(warning)

    def notice(self, text: str) -> None:
        self._post(_safe_notice, self._state, text)

    def after_sample(self, model, sample) -> None:
        account_id = getattr(getattr(model, "endpoint", None), "account_id", None)
        if account_id is not None:
            self._post(_bind_account, self._state, account_id)
        # The sample succeeded: no automatic retry is in progress, and a
        # /cancel that came during it has nothing left to stop.
        self._state.retry_cancel.clear()
        self._post(_end_auto_retry, self._state)

    def retryable_failure(self) -> None:
        self._post(_arm_retry, self._state)

    def retry_cancelled(self) -> bool:
        """/cancel stopped this turn's automatic retries (_UIState._cancel_command)."""
        return self._state.retry_cancel.is_set()

    def show_error(self, exc) -> None:
        """A failed attempt that the turn loop retries, from its 3rd: its
        error, as a failed turn shows it (TurnHost.show_error)."""
        self.notice(_error_notice(exc))

    def retry_progress(self, failed, attempts) -> None:
        """An automatic retry's (failed, attempts), for the status line."""
        self._post(_set_retry_progress, self._state, (failed, attempts))


async def _turn(context, model, environment, state, writer, config, *, steering=False,
                job_text="", resumes=0):
    """One turn of the shared loop, on the context thread.

    With ``steering``, text submitted during the turn reaches it right before
    the next sample. With icron, main's tool can end the turn with a yield,
    and the turn's end is main's handoff to icron: a Yield of ``job_text``,
    the turn's input as typed, after ``resumes`` turns that icron started
    since the user's last input.

    The turn runs on the config as it is when it starts: a /config change
    during the turn applies from the next one. That includes the tools'
    workspace policy (enable_workspace), set here. The exceptions: each
    approval prompt reads tool approval's timers (_CliHost._approval_timers),
    and each compaction point the compaction settings
    (_CliHost.compaction_config), as they are then.
    """
    # Each explicit attempt consumes the preceding failure's ticket; only a
    # failure the loop reports as retryable arms a new one.
    state.retry = None
    snapshot = config.snapshot()
    # A /cancel applies to the turn it came in; this one starts afresh.
    state.retry_cancel.clear()
    state.auto_retrying = False
    state.retry_cancel_level = None
    state.retry_progress = None
    state.note_activity()
    state.turn_config = snapshot
    _apply_workspace(environment, snapshot)
    host = _CliHost(state, writer, asyncio.get_running_loop(), steering, snapshot,
                    context=context)
    # A steer never overtakes older input; a record or wake-up marker isn't input.
    state.turn_active = all(isinstance(entry, (_RecordEntry, _WakeIntent)) for entry in state.pending)
    icron = state.icron
    if icron is not None:
        icron.begin_turn()
    try:
        result = await _on_context_thread(
            state, run_turn, context, model, environment, snapshot, host,
            control=icron)
    except Exception as exc:
        if icron is not None:
            icron.handoff(turn_yield(exc, context, job_text=job_text, resumes=resumes),
                          context.items)
        raise
    finally:
        state.turn_active = False
        state.preemption.take()  # steers left over become the next query
    if icron is not None:
        waits_for = icron.handoff(
            turn_yield(result, context, job_text=job_text, resumes=resumes), context.items)
        if result.kind == "yielded":
            state.notice(_yield_notice(waits_for, icron.clock()))
    return result


async def _reload_retry_model(
    context: InteractionContext, state: _UIState, args: argparse.Namespace,
) -> Optional[Model]:
    """Reload credentials without initiating login or switching accounts."""
    state.set_phase("loading model")
    state.auth_required = True
    expected_account = state.bound_account_id
    if (
        expected_account is None
        and supports_account_services(args)
        and _has_provider_history(context)
    ):
        state.notice(
            "Cannot verify the account for saved provider state; start a fresh session."
        )
        return None
    model = None
    try:
        model = await _on_context_thread(state, _build_model, args, state.trace)
        account = getattr(getattr(model, "endpoint", None), "account_id", None)
        if expected_account is not None and account != expected_account:
            state.notice(
                "Credential account changed; no model request was started. "
                "Restore the original account or start a fresh session."
            )
            await _on_context_thread(state, close_model, model)
            return None
    except Exception:
        await _on_context_thread(state, close_model, model)
        # As with /login activation, do not reflect credential/provider details.
        state.notice("Model reload failed; no model request was started. Details withheld.")
        state.notice(state.auth_notice)
        return None
    state.bound_account_id = account
    state.auth_required = False
    state.auth_notice = "Model authentication needed; use /login."
    return model


def _log_tail(context: InteractionContext) -> tuple:
    """The raw log, without tool snapshots, and without the records of other
    commands after its last step (a /continue, /retry, /reboot, or /config
    change, or a failed /compact after /compact's checkpoint, say): they
    change nothing there. A successful /compact's own records stay."""
    items = tuple(item for item in context.items if not isinstance(item, Tools))
    end = len(items)
    while (end >= 2 and isinstance(items[end - 1], UserToolResult)
           and isinstance(items[end - 2], UserToolCall)
           and not (items[end - 2].call.name == "compact"
                    and items[end - 1].result.success)
           and items[end - 1].result.call_id == items[end - 2].call.call_id):
        end -= 2
    return items[:end]


def _ends_with_completed_manual_compaction(context: InteractionContext) -> bool:
    items = _log_tail(context)
    end = len(items)
    if end and isinstance(items[end - 1], CompactionMetadata):
        end -= 1
    if end < 3 or not isinstance(items[end - 1], ContextPrefix):
        return False
    result = items[end - 2]
    call = items[end - 3]
    return (
        isinstance(result, UserToolResult)
        and result.result.success
        and isinstance(call, UserToolCall)
        and call.call.name == "compact"
        and result.result.call_id == call.call.call_id
    )


def _ends_with_coldstart_compact(context: InteractionContext) -> bool:
    """Whether the raw log ends with a coldstart checkpoint from /compact
    (its CompactionMetadata says so, as for compaction_coldstart_reboot).

    Its pointer is a user message that asks the model to update the summary
    and pick up where the log left off, and nothing has answered it yet.
    /compact has the model follow it at once (_follow_pointer), and /continue
    follows it too, even after a finished turn: turn_tail skips checkpoints,
    so for it the records before this one decide. A coldstart reboot's
    restarted CLI follows it as well (_rebooted_goes_on).
    """
    if not _ends_with_completed_manual_compaction(context):
        return False
    last = _log_tail(context)[-1]
    return isinstance(last, CompactionMetadata) and last.protocol == "coldstart"


def _resume_notice(context: InteractionContext) -> Optional[str]:
    # Inspect the raw tail, not the model context established by a ContextPrefix.
    # A sample boundary does not record stop_reason or turn completion.
    if _ends_with_coldstart_compact(context):
        return _POINTER_RESUME_NOTICE
    if _ends_with_completed_manual_compaction(context):
        return None
    for item in reversed(context.items):
        if isinstance(
            item,
            (
                ModelSampleBoundary,
                SampleMetadata,
                CompactionMetadata,
                UserInteractionBoundary,
                UserToolCall,
                UserToolResult,
                Tools,
            ),
        ):
            continue
        if isinstance(item, (TurnSummary, Init)):
            return None
        next_step = ("enter /continue to sample from here, or a query to continue "
                     "with a new message" if turn_tail(context.items).unfinished
                     else "enter a query to continue")
        return (
            f"Note: resumed save ends with {describe_tail(item)}, without recorded turn completion. "
            "The model stop reason is not saved. No model request was started; "
            f"{next_step}."
        )
    return None


async def _drive_interaction(model, environment, state, args, save, config):
    state.active_model = model
    icron = state.icron
    if icron is not None:
        # icron posts its deliveries and notices to this event loop.
        loop = asyncio.get_running_loop()
        icron.start(functools.partial(_post, loop, _queue_wake, state),
                    functools.partial(_post, loop, _safe_notice, state))
    try:
        return await _drive_interaction_body(model, environment, state, args, save, config)
    finally:
        if icron is not None:
            # A reboot carries AFK over (Afk.freeze), so its job isn't dropped.
            carried = None
            if state.afk is not None:
                state.afk.freeze()
                if (state.afk.carries_job and state.reboot is not None
                        and state.reboot.ready and state.stop_level is None):
                    carried = state.afk.job_id
            # Before the model and the environment: no code runs after this.
            dropped = await _on_context_thread(state, icron.close)
            dropped = [job for job in dropped if job.job_id != carried]
            if dropped:
                _safe_notice(state, f"icron: dropped {len(dropped)} pending "
                                    f"job{'s' if len(dropped) != 1 else ''}; jobs and Python "
                                    "state live only in this process.")
        outbox = state.outbox
        if outbox is not None:
            # A message that no turn took: its turn ended before an interrupt
            # point, or the stop came first.
            dropped = len(outbox.take())
            if dropped:
                _safe_notice(state, f"{' and '.join(outbox.writers)}: dropped {dropped} queued "
                                    f"message{'s' if dropped != 1 else ''} of the model's "
                                    "attachments, which no turn took; they live only in this "
                                    "process.")
        if callable(getattr(state.active_model, "close", None)):
            await _on_context_thread(state, close_model, state.active_model)


async def _drive_interaction_body(
    model: Optional[Model],
    environment: Environment,
    state: _UIState,
    args: argparse.Namespace,
    save: CliSave,
    config: InteractionConfig,
) -> None:
    attachment_cwd = Path(args.cwd).expanduser().resolve()
    # Enter reads each submission's attachments (see _UIState._submit_text).
    state.read_query = functools.partial(_query_message, args=args, cwd=attachment_cwd,
                                         config=config)
    state.reads_files = functools.partial(_reads_files, args=args)
    # /config, /config.json and /quota run at once with these (_UIState).
    state.config, state.args = config, args
    tools_snapshot = Tools(environment.tool_specs, aci_version=ACI_VERSION)
    # The save log shows reasoning as save_log_reasoning says while each line
    # is written, so a /config change applies from the next line on.
    reasoning = functools.partial(config.get, "save_log_reasoning")
    thinking = _relay_thinking(args)
    # Resuming reads the full log alone; the public log is brought up to date.
    existing = args.resume and await _on_context_thread(state, save.log.exists)
    incomplete_line = None
    if existing:
        context, writer, incomplete_line = await _on_context_thread(
            state, resume_cli_save, save, reasoning=reasoning, thinking=thinking)
        if state.rebooted is None:
            # A restarted CLI's terminal shows them already, from the process
            # it replaced.
            state.displays.extend(state.renderer.render_items(context.items))
        elif state.renderer.display_ids is not None:
            # Keep monotonic tool-call numbering continuous across /reboot.
            state.renderer.display_ids.seed(context.items)
        if incomplete_line is not None:
            state.notice(incomplete_line.warning(save.log_name))
        state.notice(
            "Note: command sessions and plan state were not restored. "
            "Old command session IDs are not resumable; use only IDs from this run."
        )
        if state.rebooted is None and any(
            isinstance(item, UserToolCall)
            and item.call.name == "config"
            for item in context.items
        ):
            # (A reboot carries the /config changes over.)
            state.notice(
                "Note: in-memory configuration was reset from the current launch "
                "arguments; saved config commands were not replayed."
            )
    else:
        if args.resume:
            state.notice(
                f"Warning: no existing {save.shown.name} was found; a fresh one was created."
            )
        writer = CliSaveWriter(save, reasoning=reasoning, thinking=thinking)
        initial = [Init(model=args.model or initial_model_name(model))]
        if args.instructions is not None:
            initial.append(Instructions(args.instructions))
        initial.append(tools_snapshot)
        context = InteractionContext()
        context.extend(initial)
    state.context_revision = functools.partial(len, context)
    if state.outbox is not None:
        # The outbox counts what the next request would carry, for its cap.
        state.outbox.bind(context_items=context.model_items)
    if state.media is not None:
        # When it runs, the media tool reads the tools' workspace policy, as
        # the turn set it (_apply_workspace).
        state.media.bind(enable_workspace=lambda: getattr(environment, "enable_workspace",
                                                          args.enable_workspace))
    # The public log's warnings, such as a drift that resuming found, become
    # notices; the log never fails a save.
    post_notice = functools.partial(_post, asyncio.get_running_loop(), _safe_notice, state)
    writer.on_warning = post_notice
    writer.report_warnings()
    if state.icron is not None:
        services = state.icron.provided(SERVICES_NAME)
        if isinstance(services, Services):
            services.attach(ServiceContext(
                private_dir=save.private,
                post_notice=post_notice,
                headless=state.headless,
            ))
    if state.closing:
        return
    initial_query = args.prompt
    startup = True
    while not state.closing:
        sampling_attempt = False
        wake_turn = False  # this iteration's turn takes icron's wake-up as its input
        try:
            if startup:
                if existing:
                    if incomplete_line is not None:
                        # Repair the tail before any other recovery: this
                        # save truncates the line that failed to parse.
                        await _checkpoint(context, state, writer)
                    await _fail_pending_user_tools(context, state, writer)
                    await _fail_pending_tools(
                        context, state, writer, reason="session restart"
                    )
                else:
                    # Initial-save failures retain the fresh context too.
                    await _checkpoint(context, state, writer)
                if state.closing:
                    return
                # Once the full log holds the key, so that no link points to
                # a log without it.
                await _register_root(context, state, args, save)
                previous_tools = context.latest_tools()
                if tools_snapshot != previous_tools:
                    # Compare the raw log, not its compacted model projection.
                    # Runtime tools are never restored from these snapshots.
                    if (existing and previous_tools is not None
                            and previous_tools.aci_version != tools_snapshot.aci_version):
                        if previous_tools.aci_version in (None, 0):
                            state.notice(
                                f"Note: resumed save predates ACI versioning (now v{ACI_VERSION})."
                            )
                        else:
                            state.notice(
                                f"Note: resumed save used ACI v{previous_tools.aci_version} "
                                f"(now v{ACI_VERSION})."
                            )
                    await _append(context, (tools_snapshot,), state, writer)
                    if previous_tools is None or previous_tools.specs != tools_snapshot.specs:
                        state.displays.extend(render_interaction_items((tools_snapshot,)))
                elif not existing:
                    state.displays.extend(render_interaction_items((tools_snapshot,)))
                if existing and args.instructions is not None:
                    instructions = Instructions(args.instructions)
                    await _append(context, (instructions,), state, writer)
                    state.displays.extend(render_interaction_items((instructions,)))
                if (getattr(args, "debug_save_model_binding", False)
                        and getattr(args, "model_binding", None) is not None):
                    warning = await _on_context_thread(state, 
                        save_debug_model_bindings,
                        save.binding_path,
                        {"main": args.model_binding},
                    )
                    if warning is not None:
                        state.notice(warning)
                query = initial_query
                seed_retry = (
                    existing
                    and getattr(args, "seed", "none") == "auto"
                    and query == AUTO_SEED_PROMPT
                    and _has_unanswered_seed(context.items, AUTO_SEED_PROMPT)
                )
                if seed_retry:
                    query = None
                rebooted = state.rebooted
                # A restarted CLI goes on at once where it can: it continues a
                # turn that the reboot ended, or follows /compact's pointer.
                goes_on = _rebooted_goes_on(rebooted, context) if existing else None
                should_sample = model is not None and (query is not None or seed_retry or (
                    existing and args.instructions is not None
                ) or goes_on is not None)
                if rebooted is not None:
                    state.notice(_rebooted_notice(rebooted, goes_on if should_sample else None))
                # A save that used icron says so, with the flag or without it.
                icron_note = icron_log_state(context.items) if existing else None
                if existing and not should_sample:
                    # A continuation that a reboot carried over goes on by itself.
                    continues = any(isinstance(entry, _ContinueIntent) for entry in state.pending)
                    notice = (_ICRON_YIELD_NOTICE if icron_note == "yielded"
                              else None if continues else _resume_notice(context))
                    if notice is not None:
                        state.notice(notice)
                if icron_note == "jobs":
                    state.notice(_ICRON_RESTART_NOTICE)
                if model is None:
                    query = None
                    state.notice(
                        f"{state.auth_notice} No model query was submitted."
                    )
                elif state.rebooted is None:
                    # The prompt is submitted (a restarted CLI's editor holds
                    # the draft it carried over instead).
                    state.editor = Editor()
                state.ready = True
                startup = False
            else:
                if state.reboot is not None and await _reboot_ready(state, context, writer):
                    return
                _queue_wake(state)  # due wake-ups that a failure or a missing model held
                if state.headless:
                    # A headless run goes on only while main waits for icron.
                    while not state.changed.is_set():
                        if not _waits_for_icron(state):
                            return
                        with suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(state.changed.wait(), 0.5)
                else:
                    await state.changed.wait()
                state.changed.clear()
                if state.closing:
                    return
                if state.reboot is not None:
                    continue  # it goes before queued input: the next iteration reboots
                if not state.pending:
                    continue
                query = state.pending.popleft()
                if state.pending:
                    state.changed.set()
                if isinstance(query, _RecordEntry):
                    # Between turns: a /config change's record, with any
                    # behind it (a /steer's is normally logged where its turn
                    # ended).
                    state.pending.appendleft(query)
                    await _write_leading_records(context, state, writer)
                    continue
                if isinstance(query, _WakeIntent):
                    # Between turns, icron's due wake-ups start one, as text
                    # the user typed would.
                    query = _wake_submission(state, model is not None)
                    if query is None:
                        continue
                    wake_turn = True
                if isinstance(query, _Submission):
                    # Claim the whole follow-up before yielding to the input loop.
                    turn_text, query = _take_query(state, query, model_ready=model is not None)
                if isinstance(query, _RetryIntent):
                    # Recheck on the owner: an earlier queued query may have
                    # superseded the failure since Enter accepted this ticket.
                    if query is not state.retry:
                        state.notice("Retry no longer applies to the current task.")
                        continue
                    if context.pending_tool_calls() or context.pending_user_tool_calls():
                        state.retry = None
                        state.notice("Cannot retry with unresolved tool outcomes.")
                        continue
                    if model is None:
                        model = await _reload_retry_model(context, state, args)
                        state.active_model = model
                        if model is None:
                            state.set_phase("auth needed")
                            continue
                    await _log_records(context, state, writer, [_record(
                        _user_call("retry", {}), "Sampling again after the failure.")])
                    query = None  # Continue context; do not append a user turn.
                elif isinstance(query, _ContinueIntent):
                    # Continue the saved turn where it stopped, without a user
                    # message (and so without a boundary), if its next step
                    # would be a sample. Unlike /retry, this reads the log, so
                    # it also works after a restart.
                    if context.pending_tool_calls() or context.pending_user_tool_calls():
                        state.notice("Cannot continue with unresolved tool outcomes.")
                        continue
                    if Icron.yield_recorded_in(context.items):
                        state.notice(_ICRON_CONTINUE_REFUSAL)
                        continue
                    refusal = turn_tail(context.items).refusal
                    if refusal is not None and not _ends_with_coldstart_compact(context):
                        state.notice(f"Nothing to continue: {refusal}. Enter a query instead.")
                        continue
                    if model is None:
                        model = await _reload_retry_model(context, state, args)
                        state.active_model = model
                        if model is None:
                            state.set_phase("auth needed")
                            continue
                    if query.by_user:
                        await _log_records(context, state, writer, [_record(
                            _user_call("continue", {}),
                            "The model follows the coldstart pointer."
                            if _ends_with_coldstart_compact(context)
                            else "Continuing the turn without a new message.")])
                    query = None
                else:
                    await _fail_pending_user_tools(context, state, writer)
                    # A new query is not permission to retry old calls whose
                    # side effects may already have happened.
                    await _fail_pending_tools(
                        context, state, writer, reason="an interrupted operation"
                    )
                    if state.closing:
                        return
                    if isinstance(query, UserToolIntent):
                        previous_model = model
                        model = await _user_tool(
                            query,
                            model,
                            context,
                            state,
                            writer,
                            args,
                            environment,
                            config,
                        )
                        if previous_model is not model:
                            await _on_context_thread(state, close_model, previous_model)
                        state.active_model = model
                        state.set_phase("auth needed" if state.auth_required else "idle")
                        continue
                    if model is None:
                        state.editor = Editor(turn_text, len(turn_text))
                        state.notice(f"{state.auth_notice} Draft was not submitted.")
                        state.set_phase("auth needed")
                        continue
                    state.retry = None
                should_sample = True
            if state.closing:
                return
            if query is not None:
                if isinstance(query, UserInteraction):
                    user = query  # messages (including attachments) as accepted
                else:  # the startup prompt
                    try:
                        message = _query_message(query, args, attachment_cwd, config)
                    except AttachmentError as exc:
                        state.notice(str(exc))
                        if state.headless:
                            state.exit_code = 1
                            state.set_phase("failed")
                            return
                        state.editor = Editor(query, len(query))
                        state.set_phase("idle")
                        continue
                    turn_text = query
                    user = UserInteraction((message,))
                await _append(context, user.context_items(), state, writer)
                state.displays.extend(user.display_items())
            else:  # /retry, /continue, or a resumed save's new instructions
                if should_sample and state.afk is not None:
                    off = state.afk.take_off_message()
                    if off is not None:
                        note = UserInteraction((Message("user", off),))
                        await _append(context, note.context_items(), state, writer)
                        state.displays.extend(note.display_items())
                turn_text = _last_user_text(context)
            if should_sample:
                sampling_attempt = True
                state.icron_resumes = state.icron_resumes + 1 if wake_turn else 0
                result = await _turn(
                    context,
                    model,
                    environment,
                    state,
                    writer,
                    config,
                    steering=True,
                    job_text=turn_text,
                    resumes=state.icron_resumes,
                )
            else:
                result = None
            state.set_phase("auth needed" if state.auth_required else "idle")
            # Steers that the turn didn't take wait as one follow-up now; their
            # /steer records go where it ended.
            await _write_leading_records(context, state, writer)
            if state.reboot is not None:
                # Only a reboot ends a turn as stopped without an exit; the
                # restarted CLI continues it. The next iteration reboots.
                state.reboot.continues = (result is not None and result.kind == "stopped"
                                          and not state.closing)
                continue
            if state.headless and not (result is not None and result.kind == "yielded"
                                       and _waits_for_icron(state)):
                return
        except Exception as exc:
            state.exit_code = 1
            state.ready = True
            startup = False
            state.set_phase("failed")
            if isinstance(exc, ModelAuthenticationError):
                if state.bound_account_id is None:
                    state.bound_account_id = getattr(
                        getattr(model, "endpoint", None), "account_id", None
                    )
                await _on_context_thread(state, close_model, model)
                model = None
                state.active_model = None
                _mark_auth_required(state, exc)
            state.notice(_error_notice(exc))
            # What was queued meanwhile: all of it after the user's own /cancel
            # ended the retries, and otherwise only commands and records
            # (_kept_after_failure). Nothing more runs after a failed checkpoint.
            cancelled = (getattr(exc, "retry_state", None) is RetryState.CANCELLED
                         and not state.persistence_failed)
            kept, dropped = [], []
            for entry in state.pending:
                if _kept_after_failure(entry, cancelled=cancelled,
                                       runs=not state.persistence_failed):
                    kept.append(entry)
                else:
                    dropped.append(entry)
            notice = _queue_after_failure_notice(kept, dropped)
            if notice is not None:
                state.notice(notice)
            state.pending.clear()
            state.pending.extend(kept)
            state.changed.clear()
            if kept:
                state.changed.set()
            if state.persistence_failed:
                state.retry = None
                # Retain the unsaved context here until exit; never replay the effect.
                state.notice(
                    "Checkpoint failed; unsaved state remains in memory. "
                    + ("No further work will run." if state.headless else "Use /quit.")
                )
                if state.headless:
                    return
                while not state.closing:
                    await state.changed.wait()
                    state.changed.clear()
                return
            if state.headless:
                return
            if sampling_attempt and state.retry is not None and not state.closing:
                # Keep all existing diagnostics above, then append guidance.
                # Authentication guidance suggests /login; it is not a gate
                # on /retry, which can reload externally refreshed credentials.
                state.notice(state.auth_notice if isinstance(exc, ModelAuthenticationError)
                             else _retry_hint(exc, state.turn_config))
                timeout = config.get("timeouts_request_seconds")
                if isinstance(exc, ModelTimeoutError) and timeout is not None:
                    # Claude Relay has no HTTP request timeout (None), and its
                    # deadlines are launch-only, so it gets no /config advice.
                    state.notice(
                        f"The request timeout is {timeout:g} seconds; to wait "
                        "longer, use /config timeouts_request_seconds N before /retry."
                    )


def _error_notice(exc: Exception) -> str:
    """A failure's error as a notice shows it: when a turn fails, and for the
    failed attempts that an automatic retry goes on from (_CliHost.show_error)."""
    return f"{type(exc).__name__}: {exc}"


def _retry_hint(exc: Exception, turn_config) -> str:
    """What a failed sample's notice says about /retry, after the turn loop's
    automatic retries (``RetryState``) under the turn's config."""
    state = getattr(exc, "retry_state", None)
    if state is RetryState.CANCELLED:
        return "Automatic retry cancelled. Use /retry to try again."
    policy = auto_retry_policy(exc, turn_config) if isinstance(exc, ModelError) else None
    if state is RetryState.EXHAUSTED and policy.attempts is not None and policy.attempts > 1:
        return f"Sampling failed {policy.attempts} times. Use /retry to try again."
    return "Sampling failed. Use /retry to try again."


def _coldstart_unavailable(environment, args, path) -> Optional[str]:
    """Why this session can't run coldstart compaction, if it can't."""
    reason = coldstart_unavailable(environment.tool_specs, path)
    if reason is not None and path is not None and not resolve_toolset(args).local_tools:
        reason += ", and default model tools are disabled"
    return reason


def _runtime_config(environment, args, path=None):
    """The session's live config. Its enable_workspace reaches the tools when
    each turn starts (_turn), not when /config changes it: a running turn's
    tools keep one policy."""
    config = InteractionConfig.from_namespace(
        args,
        coldstart_unavailable=_coldstart_unavailable(environment, args, path),
    )
    _apply_workspace(environment, config.snapshot())
    return config


def _apply_workspace(environment, snapshot) -> None:
    """Give the tools ``snapshot``'s workspace policy, where the environment
    has one to set (DefaultEnvironment.set_enable_workspace)."""
    update = getattr(environment, "set_enable_workspace", None)
    if callable(update):
        update(snapshot.enable_workspace)


def _locked_save(save: CliSave) -> Tuple[Optional[SaveLock], CliSave]:
    """The save's lifetime lock (_save_lock), which tells the node server's view that a
    CLI runs on it: the one that a reboot carried over, if it did, else taken now; and
    the save, with a notice if it goes on without one. Another CLI may hold it: then
    this one warns, and goes on. A save in the original format has none."""
    name = os.environ.pop(_REBOOT_LOCK_FD, None)  # command sessions don't inherit it
    inherited = int(name) if name is not None and name.isdigit() else None
    if inherited is not None and save.private is not None:
        lock = adopt_save_lock(inherited, save.private)  # else it's closed
        if lock is not None:
            return lock, save
    elif inherited is not None and inherited > 2:
        with suppress(OSError):
            os.close(inherited)
    if save.private is None:
        return None, save
    try:
        lock, owner = take_save_lock(save.private)
    except OSError as exc:
        notice = (f"Note: the save's lock couldn't be taken ({exc.strerror or exc}), so the "
                  "node server's view won't show that this CLI runs on it.")
        return None, replace(save, notices=(*save.notices, notice))
    if lock is None:
        notice = (f"Warning: another CLI is using this save ({describe_save_holder(owner)}). "
                  "This one goes on without the save's lock; two CLIs that write one save "
                  "can corrupt it.")
        return None, replace(save, notices=(*save.notices, notice))
    return lock, save


def _prepared_save(path, args) -> CliSave:
    """The save to run on: main prepares it, and a --save path is prepared here."""
    if isinstance(path, CliSave):
        return path
    return prepare_cli_save(resolve_save_path(Path(path)), resume=args.resume,
                            auto_migrate=getattr(args, "auto_migrate_save", True),
                            reasoning=getattr(args, "save_log_reasoning", "nil"))


def _roots_listing(args) -> str:
    """``--list-roots``: the registry's root contexts by short number."""
    path = registry_path(args.registry)
    if path is None:
        return "The registry is off: --registry or PYTHIA_REGISTRY is none."
    return render_roots(path, Registry(path).entries(), home=str(Path.home()))


def _open_session(args) -> None:
    """``-S NAME``: create or resume a named session directly in the registry directory.

    Raises ``RegistryError`` or ``ValueError``, which end the launch. Leaves
    creating a missing registry directory until launch checks pass.
    """
    if args.session is None:
        return
    if args.context is not None:
        raise ValueError("-S and --context both name a save; give one, not both")
    if args.save_path is not DEFAULT_SAVE_PREFIX:
        raise ValueError("-S names a save in the registry; give it or --save, not both")
    path = registry_path(args.registry)
    if path is None:
        raise ValueError("-S needs the registry, which is off (none)")
    name = validate_session_name(args.session)
    if os.path.lexists(path) and not path.is_dir():
        raise RegistryError(f"the registry {path} is not a directory")
    args.save_path = path / name


def _open_context(args) -> None:
    """``--context``: resume the save of the root context it names, as ``--save`` would.

    Raises ``RegistryError`` or ``ValueError``, which end the launch.
    """
    if args.context is None:
        return
    # An option that isn't given keeps its default, this very object.
    if args.save_path is not DEFAULT_SAVE_PREFIX:
        raise ValueError("--context names the save to resume; give it or --save, not both")
    if not args.resume:
        raise ValueError("--context resumes the save of a root context; --resume=False "
                         "would replace it")
    path = registry_path(args.registry)
    if path is None:
        raise ValueError("--context needs the registry, which is off (none)")
    args.save_path = Registry(path).find(args.context).prefix


async def _register_root(context, state, args, save) -> None:
    """Register the save's root context in the registry, and say so in one notice;
    and bind the session identity on ``services`` (used by wiki history, mail,
    and ``help('motd')``)."""
    services = None if state.icron is None else state.icron.provided(SERVICES_NAME)
    first = context[0] if len(context) else None
    identity: dict = {
        "context": first.prefix_id if isinstance(first, Init) else None,
        "name": None if save.private is None else save_prefix_of(save.private).name,
    }
    if isinstance(services, Services):
        services.bind_identity(identity)
    path = registry_path(getattr(args, "registry", None))
    if path is None:
        return
    notice, number = await _on_context_thread(state, _registered, path, context, save)
    state.notice(notice)
    if number is not None and isinstance(services, Services) and save.private is not None:
        key = first.prefix_id if isinstance(first, Init) else None
        abbr = None
        if isinstance(key, str):
            with suppress(Exception):
                abbr = Registry(path).abbreviation(key_of(key))
        services.bind_identity({**identity, "number": number, "key": abbr})


def _registered(path: Path, context: InteractionContext,
                save: CliSave) -> Tuple[str, Optional[int]]:
    """Register ``save``'s root context in the registry at ``path``: the notice, and
    its number, if it's registered."""
    if save.private is None:
        return ("Root context: not registered: a save in its original format "
                f"({NO_MIGRATION_OPTION}) isn't registered."), None
    first = context[0] if len(context) else None
    if not isinstance(first, Init):
        return "Root context: not registered: the save doesn't start with its Init.", None
    registry = Registry(path)
    try:
        registration = registry.register(first.prefix_id, save.private)
        key = registry.abbreviation(registration.key)
    except (OSError, RegistryError) as exc:
        return f"Root context: not registered: {exc}.", None
    number = registration.number
    if registration.status == "copy":
        of = key if number is None else f"{number} ({key})"
        return (f"Root context: not registered: this save is a copy of {of}, which is at "
                f"{save_prefix_of(registration.home)}."), None
    named = f"Root context {number} ({key})"
    if registration.status == "new":
        return f"{named}, new in {path}/.", number
    if registration.status == "moved":
        return (f"{named}, in {path}/; moved from "
                f"{save_prefix_of(registration.previous)}."), number
    return f"{named}, in {path}/.", number


def _relay_thinking(args) -> bool:
    """Whether the save log may show this session's thinking whole (save.public_log_line).

    Claude Relay's thinking has no summary, and it is text alone, as Chat
    Completions' full reasoning is, so only the session can tell them apart.
    """
    return getattr(args, "model_api", None) == "claude-relay"


def _startup_notices(state, args, save, config=None):
    for notice in save.notices:  # what preparing the save did, such as a migration
        state.notice(notice)
    reasoning = (getattr(args, "save_log_reasoning", "nil") if config is None
                 else config.get("save_log_reasoning"))
    state.notice(f"Save log: {save.shown}")
    if save.private is None:
        state.notice(f"Note: this save keeps its original format ({NO_MIGRATION_OPTION}): "
                     "it has the reasoning, and debug files go next to it.")
        if reasoning != "nil":
            state.notice(f"Note: save_log_reasoning = {reasoning!r} has no effect: a save "
                         "in its original format has no save log.")
    elif reasoning == "nil":
        state.notice(f"Private: {save.private}/, with the full log, which has the reasoning "
                     "that the save log leaves out, and debug files.")
    else:
        shown = ("reasoning summaries, and this session's Claude Relay thinking,"
                 if _relay_thinking(args) else "reasoning summaries")
        state.notice(f"Private: {save.private}/, with the full log, which resuming reads, "
                     f"and debug files. The save log shows {shown} as assistant messages "
                     "(save_log_reasoning).")
    if state.trace is not None:
        state.notice(
            f"Debug trace: {state.trace.request_path} and "
            f"{state.trace.response_path}; events: {state.trace.event_path} "
            "(append-only; sensitive payloads, headers, native/MCP data and possibly credentials)."
        )
    has_local_tools = resolve_toolset(args).local_tools
    if has_local_tools:
        state.notice(
            "Warning: exec_command runs without a sandbox; use a trusted model and workspace."
        )
        if not args.enable_workspace:
            state.notice(
                "Warning: workspace path restrictions are disabled; "
                "exec_command workdir and apply_patch paths may resolve "
                "outside --cwd."
            )
    else:
        state.notice("Note: default model tools are disabled; user commands remain available."
                     if not state.headless else "Note: default model tools are disabled.")
    if args.model_api == "claude-relay" and (has_local_tools or state.icron is not None):
        state.notice("Warning: Claude Relay host tools run as the Pythia user, "
                     "outside the Claude sandbox.")
    binding = getattr(args, "model_binding", None)
    if binding is not None and binding.endpoint.google_search:
        state.notice(google_search_warning(local_tools=has_local_tools or state.icron is not None))
    if state.icron is not None:
        state.notice("icron: main can schedule work and run Python in this process, "
                     "unsandboxed, with the icron tool"
                     + ("." if state.headless else
                        "; /cron (or /icron) schedules your messages and lists jobs, "
                        + ("/py runs your code, " if _PY_ENABLED else "")
                        + "/afk tells main you're away, /autoafk does it by itself, and "
                        "/auto hands main a task and goes away.")
                     + " Jobs and Python state live only in this process.")
    if getattr(args, "icron_timing", None) is not None:
        state.notice(_ICRON_TIMING_GONE)
    if state.afk is not None:
        for notice in state.afk.startup_notices():
            state.notice(notice)
    if state.icron is not None:
        services = state.icron.provided(SERVICES_NAME)
        if isinstance(services, Services):
            for notice in services.startup_notices(local_tools=has_local_tools):
                state.notice(notice)
    if state.ui is not None:
        state.notice(state.ui.notice())
    dropped = None if config is None else config.coldstart_dropped
    if dropped is not None:
        state.notice(
            f"Note: this session compacts with {dropped[1]}, not compaction_mode "
            f"{getattr(args, 'compaction_mode', None) or dropped[0]} (--compaction-mode): "
            f"{config.coldstart_unavailable}."
        )


def _carry_over(state: _UIState, config: InteractionConfig, rebooted: _Rebooted) -> None:
    """Restore what a restarted CLI carries over, but the draft (see _run):
    the /config changes, the queued input, the exit status, and AFK. A change
    made under a key's old name (RENAMED_CONFIG_KEYS), by the code that
    rebooted, is restored under its new name."""
    for key, value in rebooted.config.items():
        key = RENAMED_CONFIG_KEYS.get(key, key)
        try:
            config.set(key, value)
        except (ConfigError, TypeError, ValueError) as exc:
            state.notice(f"Note: the reboot didn't carry over {key} = {value!r}: {exc}")
    state.pending.extend(rebooted.queue)
    if state.pending:
        state.changed.set()
    state.exit_code = rebooted.exit_code
    if rebooted.afk_warning is not None:
        state.notice(f"Note: the reboot didn't carry over {rebooted.afk_warning}, which "
                     "couldn't be read.")
    if state.afk is not None:
        if rebooted.autoafk is not None:
            state.afk.restore_autoafk(rebooted.autoafk)
        if rebooted.auto is not None:
            state.auto.restore(rebooted.auto, rules=rebooted.autoafk is not None)
    if rebooted.afk is not None or rebooted.auto is not None:
        if state.afk is None:
            state.notice("Note: the reboot didn't carry over AFK: this CLI has no /afk "
                         "(icron is off, or it runs headless).")
        elif rebooted.afk is not None:
            try:
                state.afk.restore(rebooted.afk, rebooted.afk_text)
            except IcronError as exc:
                state.notice(f"Note: the reboot didn't carry over AFK: {exc}")


async def _run_headless(model, environment, args, path, *, trace=None, icron=None,
                        media=None, ui=None, rebooted=None, lock=None):
    """One explicit task, quiet context display, and orderly effect draining. ``lock``
    is the save's lifetime lock, if this CLI holds it (_UIState.lock)."""
    if model is None:
        raise ValueError("Headless execution requires an available model.")
    if getattr(args, "require_tool_approval", False):
        raise ValueError(_TOOL_APPROVAL_HEADLESS_ERROR)
    save = _prepared_save(path, args)
    config = _runtime_config(environment, args, save.shown)
    state = _UIState(
        headless=True,
        require_tool_approval=getattr(args, "require_tool_approval", False),
        renderer=_cli_renderer(args),
        bound_account_id=getattr(getattr(model, "endpoint", None), "account_id", None),
        trace=trace,
        icron=icron,
        media=media,
        ui=ui,
        rebooted=rebooted,
        lock=lock,
    )
    state.note_activity()
    _startup_notices(state, args, save, config)
    if rebooted is not None:
        _carry_over(state, config, rebooted)
    loop = asyncio.get_running_loop()
    interrupted = False
    previous_sigint = None

    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
        # Like Ctrl-C: the first signal is /exit!, a later one /exit!!.
        loop.call_soon_threadsafe(state.escalate_stop)

    if threading.current_thread() is threading.main_thread():
        # asyncio.run on older Python versions cancels *all* tasks on SIGINT.
        # Request a cooperative stop instead, so the effect owner can save.
        previous_sigint = signal.signal(signal.SIGINT, interrupt)
    worker = asyncio.create_task(_drive_interaction(model, environment, state, args, save, config))
    try:
        while not worker.done():
            # The controller's display queue is transient, not a second log.
            state.displays.clear()
            await asyncio.wait((worker,), timeout=0.05)
        worker.result()
    finally:
        # A reboot that the session shut down for, unless a stop came first.
        rebooting = state.reboot is not None and state.reboot.ready and state.stop_level is None
        queued = tuple(state.pending)  # before the stop below drops it
        try:
            state.request_stop(Urgency.IMMEDIATE)  # never lowers a stop
            # Cancellation/SIGINT must not close command resources before an
            # in-flight request/tool has finished and checkpointed its outcome.
            await asyncio.shield(worker)
            state.displays.clear()
        finally:
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)
    if rebooting:
        raise _Rebooting(_reboot_state(state, config, queued))
    return 130 if interrupted else state.exit_code


async def _run(
    model: Optional[Model],
    environment: Environment,
    terminal: PosixTerminal,
    args: argparse.Namespace,
    path: Union[Path, CliSave] = DEFAULT_SAVE_PREFIX,
    *,
    trace: Optional[DebugTrace] = None,
    icron: Optional[Icron] = None,
    media: Optional[MediaTool] = None,
    ui: Optional[UiTool] = None,
    rebooted: Optional[_Rebooted] = None,
    afk: Optional[AfkDefaults] = None,
    lock: Optional[SaveLock] = None,
) -> int:
    """The interactive CLI. ``afk`` is the model catalog's [afk] section,
    for /afk, which comes with icron. ``lock`` is the save's lifetime lock,
    if this CLI holds it (_UIState.lock)."""
    save = _prepared_save(path, args)
    config = _runtime_config(environment, args, save.shown)
    prompt = args.prompt or ""
    state = _UIState(
        editor=Editor(prompt, len(prompt)) if rebooted is None else rebooted.draft,
        auth_required=model is None,
        require_tool_approval=getattr(args, "require_tool_approval", False),
        renderer=_cli_renderer(args, getattr(args, "require_tool_approval", False)),
        bound_account_id=getattr(getattr(model, "endpoint", None), "account_id", None),
        trace=trace,
        icron=icron,
        media=media,
        ui=ui,
        rebooted=rebooted,
        lock=lock,
    )
    state.note_activity()
    if icron is not None:
        state.afk = Afk(icron, AfkDefaults() if afk is None else afk, state.notice)
        state.auto = Auto(state.afk, state.notice,
                          approval=lambda: state.require_tool_approval,
                          set_approval=functools.partial(setattr, state, "require_tool_approval"))
    state.notice(
        "pythia.interaction — /retry, /continue, /cancel, /steer [text], /task <text>, "
        "/compact [focus], /config, /config.json, /login, /quota, /reboot, /exit or /quit. "
        "/steer, /reboot and /exit wait for the current tool batch; with ! they wait only for "
        "the current operation, and with !! they also cancel it where possible. /cancel stops "
        "automatic retries, and /cancel!! also cancels the retried attempt in flight. "
        "Ctrl-C/Ctrl-D is /exit!, and a second press /exit!!."
    )
    _startup_notices(state, args, save, config)
    if rebooted is not None:
        _carry_over(state, config, rebooted)
    approval = getattr(args, "require_tool_approval", False)
    if approval:
        exempt = ", ".join(sorted(_APPROVAL_EXEMPT_IN_EXEC))
        text = ("Tool-call approval is enabled; answer /yes or /no [reason] for each tool call"
                + ("." if approval is True else f" but {exempt}'s (exec)."))
        auto = config.get("tool_approval_auto_seconds")
        if auto is not None:
            text += (f" Without an answer, a call is approved after {auto}s "
                     "(tool_approval_auto_seconds); /hold keeps one waiting.")
        state.notice(text)
    worker = None
    frame = 0
    with terminal:
        try:
            # Draw the pre-filled editor before starting startup I/O/auto-submit.
            terminal.render(state.editor, "starting", _shown_items(state, config))
            state.displays.clear()
            worker = asyncio.create_task(
                _drive_interaction(model, environment, state, args, save, config)
            )
            while True:
                for key in terminal.read_keys():
                    state.handle_key(key.key, key.data or "")
                if state.afk is not None and not state.closing:
                    state.afk.tick(may_enable=_afk_may_enable(state))
                    state.note_activity()
                if terminal.closed and state.stop_level != Urgency.PREEMPT:
                    # No one is left to press again: stop and cancel at once.
                    state.request_stop(Urgency.PREEMPT)
                while True:
                    try:
                        call_id, text = state.transient.get_nowait()
                    except queue.Empty:
                        break
                    if call_id == state.active_user_call:
                        state.notice(text)
                busy = state.phase not in {"idle", "failed", "auth needed"}
                status = (state.phase if state.stop_level is None
                          else _CLOSING_STATUS[state.stop_level])
                # A tool call awaiting approval, or counting down after it.
                approval = state.pending_tool_approval if state.stop_level is None else None
                stage = None if approval is None else approval.stage()
                auto_left = None if approval is None else approval.auto_seconds_left()
                left = auto_left
                if left is None and approval is not None:
                    left = approval.seconds_left()
                if busy:
                    # A timer shows the seconds left; other phases, those spent.
                    status += (f" {left}s" if left is not None
                               else f" {int(time.monotonic() - state.phase_started)}s")
                progress = state.retry_progress
                if (progress is not None and state.stop_level is None
                        and state.phase in {"retrying", "sampling"}):
                    # An automatic retry: its wait, and the retried sample.
                    failed, attempts = progress
                    status += f" ({failed}/{'∞' if attempts is None else attempts})"
                reboot = state.reboot
                if reboot is not None and state.stop_level is None and state.phase != "rebooting":
                    status += " | rebooting" + urgency_marker(reboot.urgency)
                steers = _steer_count(state)
                if steers:
                    status += f" | steers={steers}" + urgency_marker(state.preemption.level)
                queued = _queued_input(state) - steers
                if queued > 0:
                    status += f" | queued={queued}"
                if auto_left is not None:
                    status += " | /yes or /no; /hold keeps it waiting"
                elif stage == "awaiting":
                    status += " | approve with /yes or /no"
                elif stage == "counting":
                    status += " | /yes runs it now, /no withdraws it"
                if state.quota is not None:
                    status += " | quota"
                if state.pending_auto is not None:
                    status += " | auto mode: /yes or /no"
                if state.auto is not None and state.stop_level is None:
                    part = state.auto.status()
                    if part:
                        status += f" | {part}"
                if state.afk is not None and state.stop_level is None:
                    part = state.afk.status()
                    if part:
                        status += f" | {part}"
                if state.icron is not None and state.stop_level is None:
                    part = _icron_status(state.icron)
                    if part:
                        status += f" | {part}"
                prompt = (
                    f"{_SPINNER[(frame // 16) % len(_SPINNER)]}> "
                    if busy else ":> "
                )
                terminal.render(state.editor, status, _shown_items(state, config), prompt)
                state.displays.clear()
                if worker.done():
                    worker.result()
                    break
                frame += 1
                await asyncio.sleep(FRAME_INTERVAL)
        finally:
            # A reboot that the session shut down for, unless an exit came first.
            rebooting = (state.reboot is not None and state.reboot.ready
                         and state.stop_level is None)
            queued = tuple(state.pending)  # before the stop below drops it
            state.request_stop(Urgency.IMMEDIATE)  # never lowers a stop
            if worker is not None:
                # Do not cancel a thread-backed effect or close its environment early.
                await asyncio.shield(worker)
    if rebooting:
        raise _Rebooting(_reboot_state(state, config, queued))
    return state.exit_code


class _DeprecatedOption(argparse.Action):
    """A deprecated CLI option that still sets its destination, with a FutureWarning."""

    def __init__(self, option_strings, dest, *, message: str, **kwargs):
        super().__init__(option_strings, dest, **kwargs)
        self._message = message

    def __call__(self, parser, namespace, values, option_string=None):
        del parser
        # FutureWarning, not DeprecationWarning: Python shows it by default.
        warnings.warn(self._message.format(option=option_string), FutureWarning)
        setattr(namespace, self.dest, values)


_DEPRECATED_DEFAULT_TOOLS_WARNING = (
    "{option} is deprecated; use --toolset default or --toolset none."
)
_DEPRECATED_ICRON_WARNING = (
    "{option} is deprecated; use --toolset default, --toolset codex "
    "(alias for codex-classic), --toolset icron, or --toolset none."
)


def _migrate_aci_v1_argument(value: str) -> str:
    folded = value.strip().casefold()
    if folded in ("off", "none", "false", "0"):
        return "off"
    if folded in ("auto", "true", "1"):
        return "auto"
    if folded == "force":
        return "force"
    raise argparse.ArgumentTypeError("expected auto, force, or off")


def _seed_argument(value: str) -> str:
    folded = value.strip().casefold()
    if folded == "none":
        return "none"
    if folded == "auto":
        return "auto"
    raise argparse.ArgumentTypeError("expected auto or none")


def _in_default_registry(args: argparse.Namespace, save_path: Path) -> bool:
    default_reg = default_registry_path().expanduser().resolve(strict=False)
    return (
        (args.session is not None or args.context is not None)
        and save_path.parent.expanduser().resolve(strict=False) == default_reg
    )


def _screen_name_for_args(args: argparse.Namespace, save_path: Path) -> str:
    session_label = (
        save_path.name if (args.session is not None or args.context is not None) else None
    )
    return screen_name_for(
        save_path,
        session=session_label,
        default_registry=_in_default_registry(args, save_path),
    )


def _attach_flag(args: argparse.Namespace, save_path: Path) -> str:
    if args.session is not None:
        if _in_default_registry(args, save_path):
            return f"-S {shlex.quote(save_path.name)}"
        return f"--registry {shlex.quote(str(save_path.parent))} -S {shlex.quote(save_path.name)}"
    if args.context is not None:
        if _in_default_registry(args, save_path):
            return f"--context {shlex.quote(args.context)}"
        return f"--registry {shlex.quote(str(save_path.parent))} --context {shlex.quote(args.context)}"
    return f"--save {shlex.quote(str(save_path))}"


def _resolve_screen_save_path(args: argparse.Namespace) -> Path:
    if args.session is not None and not os.path.lexists(args.save_path.parent):
        return args.save_path.expanduser().absolute()
    return resolve_save_path(args.save_path)


def _attach_session(args: argparse.Namespace) -> int:
    if args.session is None and args.context is None and args.save_path is DEFAULT_SAVE_PREFIX:
        screens = list_screens()
        raise ScreenError(
            "--attach requires -S, --context, or --save "
            f"(active interaction screens: {format_interaction_screens(screens)})"
        )
    if shutil.which("screen") is None:
        raise ScreenError("--attach requires GNU screen on PATH")
    save_path = _resolve_screen_save_path(args)
    screens = list_screens()
    holder = save_lock_holder(cli_save_private_dir(cli_save_prefix(save_path)))
    holder_screen = holder.get("screen") if isinstance(holder, dict) else None
    expected_name = _screen_name_for_args(args, save_path)
    found = find_screen(holder_screen, screens) if isinstance(holder_screen, str) and holder_screen else None
    if found is None:
        found = find_screen(expected_name, screens)
    if found is None:
        raise ScreenError(
            f"no running screen session found for {save_path} "
            f"(expected {expected_name}; active interaction screens: {format_interaction_screens(screens)})"
        )
    attach_screen(found.sty)
    return 0


def _detach_session(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    save_path: Path,
) -> int:
    if _reboot_argv is None:
        raise ValueError("--detach requires running the CLI as a process")
    private = cli_save_private_dir(cli_save_prefix(save_path))
    owner = save_lock_holder(private)
    if owner is not None:
        flag = _attach_flag(args, save_path)
        hint = owner.get("screen") if isinstance(owner, dict) else None
        attach_hint = f"screen -d -r {hint}" if isinstance(hint, str) and hint else f"ipythia {flag} --attach"
        raise ValueError(
            f"save {save_path} is already in use ({describe_save_holder(owner)}); "
            f"attach with {attach_hint}"
        )
    screen_name = _screen_name_for_args(args, save_path)
    existing_screen = find_screen(screen_name, list_screens())
    if existing_screen is not None:
        raise ScreenError(
            f"screen session {existing_screen.sty} already exists; "
            f"attach with screen -RR {screen_name}"
        )
    probe = None
    try:
        probe = _build_model(args, None)
    except LoginUnavailable:
        if not supports_login(args):
            raise
    finally:
        close_model(probe)
    child_argv = strip_detach_flags(_reboot_argv, value_options=parser_value_options(parser))

    def _child_ready(session) -> bool:
        holder = save_lock_holder(private)
        return (
            isinstance(holder, dict)
            and holder.get("screen") == session.sty
            and "phase" in holder
        )

    started = start_detached(screen_name, child_argv, ready_check=_child_ready)
    flag = _attach_flag(args, save_path)
    print(f"Started detached session {started.sty} (save: {save_path}).")
    print(f"Attach: ipythia {flag} --attach   (or: screen -RR {screen_name})")
    return 0


_SEED_IGNORED_TAIL_ITEMS = (
    UserInteractionBoundary,
    ModelSampleBoundary,
    ModelFailure,
    Tools,
    Instructions,
    TurnSummary,
)


def _has_unanswered_seed(items: Sequence[InteractionItem], seed_text: str) -> bool:
    """True when the latest conversational item is already the unanswered ``seed_text``."""
    for item in reversed(items):
        if isinstance(item, _SEED_IGNORED_TAIL_ITEMS):
            continue
        return isinstance(item, Message) and item.role == "user" and item.content == seed_text
    return False


def _build_parser() -> argparse.ArgumentParser:
    parser = build_parser(
        "Interactive POSIX shell or headless task using Pythia's caller-owned interaction API.",
        allow_prompt_file=True,
        save_prefix=True,
    )
    # Unlike the one-shot demo, the CLI continues its save by default;
    # --resume=False starts a new save, replacing the file.
    parser.set_defaults(resume=True)
    parser.add_argument(
        "--auto-migrate-save",
        nargs="?",
        const=True,
        default=True,
        type=_boolean_argument,
        metavar="{False,True}",
        help=(
            "when resuming a save in the original format, one file with reasoning at the "
            "--save path, migrate it: the file becomes PREFIX._private/context.jsonl, its "
            "debug files move along, and PREFIX.jsonl becomes its save log. A migration "
            "that fails is undone, and the CLI exits. False keeps using such a save as it "
            "is. Launch-only. A bare flag means True (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--save-log-reasoning",
        choices=PUBLIC_LOG_REASONING,
        default="nil",
        help=(
            "how the save log, PREFIX.jsonl, shows each reasoning item, on its line: nil, as "
            "a {\"type\": \"nil\"} line; assistant, as an assistant message with the item's "
            "summary, or a nil line when it has none (with Claude Relay, the session's own "
            "thinking shows whole). The full log keeps the reasoning either way. It applies "
            "to the lines written while it is in effect; tunable with /config "
            "save_log_reasoning (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--registry",
        metavar="DIR",
        default=None,
        help=(
            "the registry of root contexts, a directory of symlinks: the CLI registers its "
            "save there by its key, context_ and 32 hex digits, and a short number, and "
            "leaves the save where it is. none turns it off. Launch-only (default: "
            "$PYTHIA_REGISTRY, else ~/.pythia/interaction)"
        ),
    )
    parser.add_argument(
        "--wiki",
        metavar="DIR",
        default=None,
        help=(
            "the wiki: Markdown pages that this node's contexts and its user share, which "
            "icron's code sees as services.wiki (help('services.wiki')). none turns it off. "
            "Launch-only (default: $PYTHIA_WIKI, else ~/.pythia/interaction/wiki)"
        ),
    )
    parser.add_argument(
        "--mail",
        metavar="DIR",
        default=None,
        help=(
            "shared immutable Markdown mail directory, which icron's code sees as "
            "services.mail (help('services.mail')). none turns it off. Launch-only "
            "(default: $PYTHIA_MAIL, else ~/.pythia/interaction/mail)"
        ),
    )
    parser.add_argument(
        "--mail-name",
        metavar="NAME",
        default=None,
        help="mailbox address override for services.mail (default: the save's session name)",
    )
    parser.add_argument(
        "--motd",
        metavar="PATH",
        default=None,
        help=(
            "optional Markdown file appended to icron's help('motd') orientation text; "
            "none omits file contents. Launch-only (default: $PYTHIA_MOTD, else "
            "~/.pythia/interaction/MOTD.md)"
        ),
    )
    parser.add_argument(
        "--migrate-aci-v1",
        nargs="?",
        const="auto",
        default="off",
        type=_migrate_aci_v1_argument,
        metavar="{auto,force,off}",
        help=(
            "idempotently migrate ~/.pythia/{root,wiki,mail} to ~/.pythia/interaction/ "
            "with relative compat symlinks before opening the session. A bare flag means "
            "auto (waits while session locks are held); force ignores held locks (default: off)"
        ),
    )
    parser.add_argument(
        "-S",
        dest="session",
        metavar="NAME",
        default=None,
        help=(
            "create or resume a named session directly in the registry directory "
            "(~/.pythia/interaction/ by default, or --registry / $PYTHIA_REGISTRY), in place of "
            "--save and --context; resumes an existing save by default (--resume=False "
            "replaces it). A trailing .jsonl is ignored; numbers, context keys, and "
            "mail/wiki/motd are reserved for the registry"
        ),
    )
    parser.add_argument(
        "--context",
        metavar="ROOT",
        default=None,
        help=(
            "resume the save of a root context in the registry, in place of --save: by its "
            "short number, such as 14, or its key, context_ and at least 4 of its hex "
            "digits, either one optionally followed by #1"
        ),
    )
    parser.add_argument(
        "--list-roots",
        action="store_true",
        help="list the root contexts in the registry by short number, and exit",
    )
    parser.add_argument(
        "-d",
        "--detach",
        action="store_true",
        default=False,
        help=(
            "start the session inside a fresh detached GNU screen session named "
            "interaction-<name> (still attachable via screen -RR / -r or --attach); "
            "cannot be combined with --attach or --headless"
        ),
    )
    parser.add_argument(
        "--attach",
        action="store_true",
        default=False,
        help=(
            "reattach to the GNU screen session of -S, --context, or --save via "
            "screen -d -r (also finds manually started screen sessions via SaveLock's "
            "STY metadata)"
        ),
    )
    parser.add_argument(
        "--seed",
        nargs="?",
        const="auto",
        default="none",
        type=_seed_argument,
        metavar="{auto,none}",
        help=(
            "initial auto user prompt on launch: auto asks the model to read "
            "help('motd'), check services.mail.unread() and start the mail poll job "
            "(every=120) if mail is active, and await the next message; none sends no "
            "seed prompt. Bare --seed means auto (default: none)"
        ),
    )
    parser.add_argument(
        "--headless", nargs="?", const=True, default=False,
        type=_boolean_argument, metavar="{False,True}",
        help=("run one explicit prompt without a TUI, stdin reads, or context display; "
              "save the interaction and exit. Requires --prompt/--prompt-file or "
              "--resume with --instructions and an existing save. A bare flag "
              "means True (default: %(default)s)"),
    )
    toolset_group = parser.add_mutually_exclusive_group()
    toolset_group.add_argument(
        "--toolset",
        default=None,
        type=toolset_argument,
        metavar="{" + ",".join(TOOLSET_NAMES) + "}",
        help=(
            "built-in model toolset: default (exec_command, write_stdin, apply_patch, "
            "update_plan, and icron), codex-classic (alias: codex; only exec_command, "
            "write_stdin, apply_patch, and update_plan, without icron), icron (only "
            "icron, without the local shell/patch/plan tools), or none (no built-in "
            "model tools; user commands remain available). Launch-only: repeat when "
            "resuming (default: default)"
        ),
    )
    toolset_group.add_argument(
        "--enable-default-tools",
        nargs="?",
        const=True,
        default=None,
        type=_boolean_argument,
        action=_DeprecatedOption,
        message=_DEPRECATED_DEFAULT_TOOLS_WARNING,
        metavar="{False,True}",
        help=(
            "deprecated: use --toolset default (True) or --toolset none (False). "
            "Mutually exclusive with --toolset; launch-only: repeat when resuming. "
            "A bare flag means True"
        ),
    )
    parser.add_argument(
        "--require-tool-approval",
        nargs="?",
        const=True,
        default=False,
        type=_tool_approval_argument,
        metavar="{False,True,exec}",
        help=(
            "require /yes or /no [reason] approval for every model tool call before "
            "execution; exec: for every one but update_plan's, which only records the "
            "plan; not available with --headless and launch-only "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--tool-approval-auto-seconds",
        type=_approval_seconds_argument("tool_approval_auto_seconds",
                                        MIN_TOOL_APPROVAL_AUTO_SECONDS,
                                        MAX_TOOL_APPROVAL_AUTO_SECONDS),
        default=None,
        metavar="SECONDS",
        help=(
            "with --require-tool-approval: approve a tool call that gets no /yes or /no "
            f"within SECONDS, a whole number from {MIN_TOOL_APPROVAL_AUTO_SECONDS} to "
            f"{MAX_TOOL_APPROVAL_AUTO_SECONDS}, as if /yes had come; /hold keeps one call "
            "waiting for an answer. Tunable with /config tool_approval_auto_seconds, where "
            "null turns it off, from the next approval prompt (default: none)"
        ),
    )
    parser.add_argument(
        "--tool-approval-ui-countdown-seconds",
        type=_approval_seconds_argument("tool_approval_ui_countdown_seconds",
                                        MIN_TOOL_APPROVAL_UI_COUNTDOWN_SECONDS,
                                        MAX_TOOL_APPROVAL_UI_COUNTDOWN_SECONDS),
        default=None,
        metavar="SECONDS",
        help=(
            "with --require-tool-approval and --enable-experimental-ui-plugin: after its "
            "approval, a ui tool call waits SECONDS, a whole number from "
            f"{MIN_TOOL_APPROVAL_UI_COUNTDOWN_SECONDS} to "
            f"{MAX_TOOL_APPROVAL_UI_COUNTDOWN_SECONDS}, before it runs, so that you can bring "
            "another window to the front; meanwhile /yes runs it at once, and /no withdraws "
            "the approval. Tunable with /config tool_approval_ui_countdown_seconds, from the "
            f"next approval prompt (default: {DEFAULT_TOOL_APPROVAL_UI_COUNTDOWN_SECONDS})"
        ),
    )
    parser.add_argument(
        "--debug-trace",
        action="store_true",
        help=(
            "append HTTP requests/responses and native/MCP events, including "
            "sensitive payloads and credentials, to PREFIX._private/trace.req.jsonl, "
            "trace.res.jsonl and trace.events.jsonl (for a save kept in its original format, "
            "next to it, its extension replaced by .trace.req.jsonl and so on); never "
            "truncated, even when --resume=False replaces the save; launch-only"
        ),
    )
    parser.add_argument(
        "--enable-icron",
        nargs="?",
        const=True,
        default=None,
        type=_boolean_argument,
        action=_DeprecatedOption,
        message=_DEPRECATED_ICRON_WARNING,
        metavar="{False,True}",
        help=(
            "deprecated: use --toolset default or --toolset icron (with icron), or "
            "--toolset codex / codex-classic / none (without icron). When set, "
            "overrides icron (the in-process scheduler and unsandboxed Python tool; "
            "/cron or /icron schedules your messages and lists jobs"
            + (", and /py runs your code" if _PY_ENABLED else "")
            + "; jobs and Python state live only in memory). Launch-only: repeat when "
            "resuming. A bare flag means True; --enable-experimental-icron, its name "
            "while experimental, is an alias (default: True with --toolset default / "
            "icron, False with --toolset codex-classic / codex / none)"
        ),
    )
    parser.add_argument(  # --enable-icron's name while it was experimental
        "--enable-experimental-icron", dest="enable_icron", nargs="?", const=True,
        default=argparse.SUPPRESS, type=_boolean_argument,
        action=_DeprecatedOption, message=_DEPRECATED_ICRON_WARNING,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(  # gone, and ignored (_ICRON_TIMING_GONE)
        "--icron-timing", choices=("turn", "clock"), default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--enable-experimental-hydrogen-google-search",
        nargs="?",
        const=True,
        default=False,
        type=_boolean_argument,
        metavar="{False,True}",
        help=(
            "experimental: provide services.hydrogen_google_search in icron, a stateless "
            "gemini-4-hydrogen web-search helper backed by Google Search grounding, "
            "so the main session can search the web without enabling "
            "--endpoint-google-search on the main model (which invalidates Gemini "
            "prefix caching every UTC minute). Requires icron (included in --toolset "
            "default and --toolset icron; not enabled by --toolset codex / none) and "
            "Gemini credentials (GEMINI_API_KEY, or gemini-4-hydrogen's configured "
            "catalog auth). Untrusted web results and per-query search billing apply. "
            "Launch-only: repeat when resuming. A bare flag means True "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        HELIUM_GOOGLE_SEARCH_OPTION,
        nargs="?",
        const=True,
        default=False,
        type=_boolean_argument,
        metavar="{False,True}",
        help=(
            "experimental: provide services.helium_google_search in icron, a stateless "
            "gemini-helium web-search helper backed by Google Search grounding "
            "(configured optionally by [services.helium_google_search] in "
            "model-catalog.ini). Requires icron and Gemini credentials (GEMINI_API_KEY, "
            "or the configured catalog auth). Untrusted web results and per-query search "
            "billing apply. Launch-only: repeat when resuming. A bare flag means True "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--enable-experimental-ui-plugin",
        nargs="?",
        const=True,
        default=False,
        type=_boolean_argument,
        metavar="{False,True}",
        help=(
            "experimental, macOS on Apple Silicon: load the UI plugin, "
            "~/.pythia/plugin/libpythia_ui.dylib, which `python3 install.py -e "
            "--enable-experimental-ui-plugin` builds and installs, and give the model the ui "
            "tool. Its screenshot() attaches an image of a display to the model's context, as "
            "the media tool attaches images; a screenshot shows whatever the display shows, "
            "and goes to the model provider. It needs local tools and an API that takes "
            "images (--toolset default or codex), and the launch stops if the plugin can't "
            "be used. Launch-only: repeat when resuming. A bare flag means True "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--compaction-coldstart-reboot",
        nargs="?",
        const=True,
        default=False,
        type=_boolean_argument,
        metavar="{False,True}",
        help=(
            "restart the CLI on the current code after each coldstart compaction, as /reboot "
            "does, to load code changed during the session; tunable with /config "
            "compaction_coldstart_reboot. A bare flag means True (default: %(default)s)"
        ),
    )
    # Appended by a reboot (_reboot_command): this run replaces a process that
    # rebooted. --rebooted=check only loads the code and parses the options.
    parser.add_argument("--rebooted", nargs="?", const="restart", default=None,
                        choices=("restart", "check"), help=argparse.SUPPRESS)
    return parser


def _icron_enabled(args: argparse.Namespace) -> bool:
    """Whether icron runs for this session.

    Follows the active toolset (True for default and icron, False for
    codex-classic / codex and none) unless the deprecated --enable-icron overrides it."""
    toolset = resolve_toolset(args)
    return toolset.icron if args.enable_icron is None else args.enable_icron



def _media_tool(args: argparse.Namespace, cwd: Path,
                outbox: Optional[Outbox] = None) -> Optional[MediaTool]:
    """The experimental media tool, which comes with --enable-experimental-media
    when local tools are enabled and the API takes images (MEDIA_APIS). It
    queues in ``outbox``, which the ui tool shares, or in one of its own."""
    if not (args.enable_experimental_media and resolve_toolset(args).local_tools
            and args.model_api in MEDIA_APIS):
        return None
    return MediaTool(cwd=cwd, api=args.model_api, outbox=outbox)


def _ui_plugin(args: argparse.Namespace) -> Optional[UiPlugin]:
    """The UI plugin, loaded, with --enable-experimental-ui-plugin. Asked
    for, it stops the launch with the reason when it can't be used
    (UiPluginError)."""
    if not args.enable_experimental_ui_plugin:
        return None
    return load_ui_plugin(api=args.model_api, default_tools=resolve_toolset(args).local_tools)


def _google_search_configs(
    args: argparse.Namespace,
    catalog,
) -> Tuple[HydrogenGoogleSearchConfig, ...]:
    """Validated Google Search service configs for enabled experimental flags."""
    configs: list = []
    if args.enable_experimental_hydrogen_google_search:
        configs.append(prepare_hydrogen_google_search(
            icron_enabled=_icron_enabled(args),
            catalog=catalog,
        ))
    if getattr(args, "enable_experimental_helium_google_search", False):
        configs.append(prepare_hydrogen_google_search(
            icron_enabled=_icron_enabled(args),
            catalog=catalog,
            model_selector=HELIUM_MODEL_SELECTOR,
            service_name=HELIUM_GOOGLE_SEARCH_NAME,
            option_name=HELIUM_GOOGLE_SEARCH_OPTION,
        ))
    return tuple(configs)


def _setup_services(
    icron: Icron,
    args: argparse.Namespace,
    save: CliSave,
    search_configs: Sequence[HydrogenGoogleSearchConfig],
    trace: Optional[DebugTrace],
) -> Services:
    """Register the stable ``services`` container and ``help('motd')`` on ``icron``."""
    services = Services()
    icron.provide(
        SERVICES_NAME,
        services,
        sentence=SERVICES_SENTENCE,
        reference=services.help,
    )
    selected_mail = mail_path(getattr(args, "mail", None))
    if selected_mail is not None:
        mailbox = MailService(selected_mail, me=getattr(args, "mail_name", None))
        services.register(Service(
            name="mail",
            value=mailbox,
            summary="shared immutable Markdown mailbox (unread, list, read, mark_read, send)",
            reference=lambda: mail_help(mailbox),
            attach=mailbox.attach,
            bind_identity=mailbox.bind_identity,
            motd_line=mailbox.motd_line,
        ))
    selected_wiki = wiki_path(getattr(args, "wiki", None))
    if selected_wiki is not None:
        wiki = Wiki(selected_wiki)
        wiki.origin = code_origin

        def bind_wiki(identity) -> None:
            author = {"context": identity.get("context"), "name": identity.get("name")}
            number = identity.get("number")
            if isinstance(number, int):
                name = identity.get("name")
                if isinstance(name, str) and name:
                    wiki.me = f"{name} ({number})"
                author["number"] = number
            wiki.author = author

        services.register(Service(
            name="wiki",
            value=wiki,
            summary="shared Markdown wiki pages (start page: Index)",
            reference=lambda: "Bind wiki = services.wiki.\n" + wiki_help(wiki),
            bind_identity=bind_wiki,
        ))
    for search_config in search_configs:
        svc_name = search_config.service_name
        history_path = (
            save.hydrogen_google_search_history_path
            if svc_name == HYDROGEN_GOOGLE_SEARCH_NAME
            else (None if save.private is None else save.private / f"{svc_name}.history.jsonl")
        )
        helper = HydrogenGoogleSearch(
            search_config,
            trace=trace,
            history_path=history_path,
        )

        def attach_search(ctx: ServiceContext, _helper=helper) -> None:
            _helper.set_history_warning_handler(ctx.post_notice)

        def close_search(_helper=helper) -> Optional[str]:
            _helper.set_history_warning_handler(None)
            _helper.close()
            return _helper.take_history_warning()

        services.register(Service(
            name=svc_name,
            value=helper,
            summary=f"stateless {search_config.endpoint.model} web search with Google Search grounding",
            reference=lambda _helper=helper: hydrogen_google_search_help(_helper, call_prefix="services."),
            attach=attach_search,
            startup_notices=lambda *, local_tools, _helper=helper: (_helper.notice(local_tools=local_tools),),
            close=close_search,
        ))
    selected_registry = registry_path(getattr(args, "registry", None))
    selected_motd = motd_path(getattr(args, "motd", None))
    icron.provide_help(
        "motd",
        lambda: build_motd(
            services=services,
            identity=services.identity,
            registry_dir=selected_registry,
            mail_dir=None if "mail" in services else selected_mail,
            wiki_dir=None if "wiki" in services else selected_wiki,
            motd_file=selected_motd,
        ),
    )
    return services


def main(argv: Optional[Sequence[str]] = None) -> int:
    global _reboot_argv
    # Popped immediately so subprocesses and /reboot never inherit it.
    detach_error_file = os.environ.pop(DETACH_ERROR_ENV, None)
    parser = _build_parser()
    args = parser.parse_args(argv)
    # Only a CLI run on the process's own arguments can run them again.
    _reboot_argv = _command_line() if argv is None else None
    model = None
    trace = None
    icron = None
    services = None
    rebooted = None
    reboot_state = None
    lock = None
    migration_notice = None
    try:
        if args.detach and args.attach:
            raise ValueError("--detach and --attach cannot be combined")
        if args.detach and args.headless:
            raise ValueError("--detach cannot be combined with --headless")
        if args.detach and args.list_models:
            raise ValueError("--detach cannot be combined with --list-models")
        if args.detach and args.list_roots:
            raise ValueError("--detach cannot be combined with --list-roots")
        if args.attach and (args.headless or args.list_models or args.list_roots):
            raise ValueError("--attach cannot be combined with --headless, --list-models, or --list-roots")
        if args.attach and (args.seed == "auto" or args.prompt is not None or args.prompt_file is not None):
            raise ValueError("--attach cannot be combined with --seed=auto, --prompt, or --prompt-file")
        if args.list_roots:
            print(_roots_listing(args))
            return 0
        if (args.migrate_aci_v1 != "off" and args.rebooted != "check"
                and not args.list_models and not args.attach and not args.detach):
            migration_notice = maybe_migrate_home(args.migrate_aci_v1)
            # Attached to save.notices below once the save is opened.
        _open_session(args)  # -S / --context name the save, before anything reads --save
        _open_context(args)
        if args.attach:
            return _attach_session(args)
        catalog = frontend_catalog(args)
        if args.list_models:
            print(render_model_catalog(catalog))
            return 0
        if args.rebooted is not None:
            # A restarted CLI continues its save. The first launch used the
            # prompt and the instructions already.
            args.resume, args.prompt, args.prompt_file, args.instructions = True, None, None, None
            args.detach, args.attach, args.seed = False, False, "none"
        args = prepare_namespace(args, catalog, use_default_model=True)
        toolset = resolve_toolset(args)
        args.toolset = toolset.name
        args.enable_default_tools = toolset.local_tools
        if args.seed == "auto":
            if args.prompt is not None or args.prompt_file is not None:
                raise ValueError("--seed=auto cannot be combined with --prompt or --prompt-file")
            if not _icron_enabled(args):
                raise ValueError("--seed=auto requires icron to be enabled")
        if args.detach:
            if shutil.which("screen") is None:
                raise ValueError("--detach requires GNU screen on PATH")
        # Before the save: a tool-approval timer without what it applies to,
        # or a plugin that was asked for and can't be used, ends the launch
        # here. A reboot's start check loads the plugin too, so that one that
        # went missing keeps the running session.
        if args.tool_approval_auto_seconds is not None and not tool_approval_auto_applies(args):
            raise ValueError(_TOOL_APPROVAL_AUTO_LAUNCH_ERROR)
        if (args.tool_approval_ui_countdown_seconds is not None
                and not tool_approval_ui_countdown_applies(args)):
            raise ValueError(_TOOL_APPROVAL_UI_COUNTDOWN_LAUNCH_ERROR)
        ui_plugin = _ui_plugin(args)
        search_configs = _google_search_configs(args, catalog)
        if args.rebooted == "check":
            if not args.headless:
                importlib.import_module("pythia.term_input")  # the terminal imports it late
            # A save that the restarted CLI couldn't migrate fails the check,
            # which keeps the running session.
            if args.session is None or os.path.lexists(args.save_path.parent):
                check_cli_save(resolve_save_path(args.save_path),
                               auto_migrate=args.auto_migrate_save)
            return 0  # the start check (_check_reboot): the code loads, and the options parse
        if args.rebooted is not None:
            rebooted = _take_reboot_state()
        args.prompt = AUTO_SEED_PROMPT if args.seed == "auto" else load_prompt(args)
        if not args.headless and not args.detach and (
            os.name != "posix" or not sys.stdin.isatty() or not sys.stdout.isatty()
        ):
            raise ValueError(
                "interaction CLI requires POSIX terminal stdin/stdout; "
                "use --headless with --prompt or --prompt-file for one task"
            )
        if args.prompt is not None and not args.prompt.strip():
            raise ValueError("prompt must be a non-empty string or None")
        if args.max_samples is not None and args.max_samples <= 0:
            raise ValueError("max_samples must be a positive integer or None")
        if args.max_output_tokens is not None:
            SampleParams(max_output_tokens=args.max_output_tokens)
        if args.headless and args.require_tool_approval:
            raise ValueError(_TOOL_APPROVAL_HEADLESS_ERROR)
        save_path = _resolve_screen_save_path(args)
        if args.detach:
            return _detach_session(parser, args, save_path)
        if (args.headless and args.prompt is None and rebooted is None
                and not (args.resume and args.instructions is not None
                         and cli_save_exists(save_path))):
            raise ValueError(
                "--headless requires --prompt or --prompt-file, or "
                "--resume with --instructions and an existing save."
            )
        if args.session is not None:
            ensure_registry_dir(save_path.parent)
            save_path = resolve_save_path(save_path)
        # Before the trace and the model: a migration that fails ends the CLI here.
        save = prepare_cli_save(save_path, resume=args.resume,
                                auto_migrate=args.auto_migrate_save,
                                reasoning=args.save_log_reasoning)
        lock, save = _locked_save(save)
        if migration_notice is not None:
            save = replace(save, notices=(*save.notices, migration_notice))
        trace = (DebugTrace.open_paths(*save.trace_paths, context_id=1, role="main")
                 if args.debug_trace else None)
        try:
            model = _build_model(args, trace)
        except LoginUnavailable:
            if args.headless or not supports_login(args):
                raise
            model = None
        cwd = Path(args.cwd).expanduser().resolve()
        if lock is not None:
            sty = os.environ.get("STY", "").strip()
            lock.note(
                cwd=str(cwd),
                model=args.model or initial_model_name(model) or "",
                **({"screen": sty} if sty else {}),
            )
        if _icron_enabled(args):
            icron = Icron()
            services = _setup_services(icron, args, save, search_configs, trace)
        # The media and ui tools queue in one outbox, under one image cap.
        outbox = Outbox(api=args.model_api)
        media = _media_tool(args, cwd, outbox)
        ui = None if ui_plugin is None else UiTool(ui_plugin, outbox=outbox)
        leading_tools = () if icron is None else (icron.tool(),)
        tools = (*(() if media is None else (media.tool(),)),
                 *(() if ui is None else (ui.tool(),)))
        environment_manager = (
            DefaultEnvironment(cwd=cwd, enable_workspace=args.enable_workspace,
                               leading_tools=leading_tools,
                               **({"extra_tools": tools} if tools else {}))
            if toolset.local_tools else nullcontext(Environment((*leading_tools, *tools)))
        )
        with environment_manager as environment:
            if args.headless:
                return asyncio.run(_run_headless(
                    model, environment, args, path=save, trace=trace, icron=icron,
                    media=media, ui=ui, rebooted=rebooted, lock=lock,
                ))
            terminal = PosixTerminal(sys.stdin, sys.stdout)
            return asyncio.run(_run(
                model, environment, terminal, args, path=save, trace=trace, icron=icron,
                media=media, ui=ui, rebooted=rebooted, afk=catalog.afk, lock=lock,
            ))
    except _Rebooting as rebooting:
        reboot_state = rebooting.state  # the session has shut down: restart once it's closed
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        # The error may quote a provider's text: its controls show as escapes.
        message = safe_text(f"interaction CLI failed: {exc}")
        if detach_error_file:
            with suppress(OSError):
                err_path = Path(detach_error_file)
                if err_path.is_file():
                    err_path.write_text(message + "\n", encoding="utf-8")
        print(message, file=sys.stderr)
        return 1
    finally:
        service_warnings: tuple = ()
        try:
            try:
                try:
                    if services is not None:
                        service_warnings = services.close()
                finally:
                    if icron is not None:
                        icron.close()  # idempotent: the run closes it first
            finally:
                close_model(model)
        finally:
            for warning in service_warnings:
                if warning:
                    with suppress(OSError, ValueError):
                        print(warning, file=sys.stderr)
            if trace is not None:
                trace.close()
                warning = trace.take_warning()
                if warning:
                    with suppress(OSError, ValueError):
                        print(warning, file=sys.stderr)
            if lock is not None and reboot_state is None:
                lock.close()
    return _reboot_exec(reboot_state, lock)


if __name__ == "__main__":
    raise SystemExit(main())
