"""Two-model (and recursively nested) pair loops: a ``user`` driving an ``assistant`` peer.

Each leaf participant (:class:`PairParticipant`) owns its own
:class:`InteractionContext`, :class:`Model`, :class:`Environment`,
:class:`TurnHost`, and compaction state. The ``assistant`` slot may be either
a leaf :class:`PairParticipant` or a :class:`NestedPair` (recursively to
arbitrary depth), where the inner pair's upward ``icron.yield_(note)`` acts as
its reply back to the outer ``user``.

When the user-side context calls ``icron.yield_(note)`` with no pending local
``icron`` job (requiring ``Icron(external_supervisor=True)``), the pair yields
upward to its caller/supervisor as a standard :class:`Yield`, and may be
resumed later by calling :func:`run_pair` (or :func:`run_pair_sync`) again on
the same participants.

Two loop modes are provided:

- :func:`run_pair` *(default, steering)*: runs active ``assistant`` turns on a
  worker thread so ``user``-scheduled ``icron`` jobs can wake ``user.context``
  even while ``assistant`` is mid-turn. During a check-in, ``user`` may run
  arbitrary local tools and then either emit a plain reply (delivered into the
  active ``assistant`` turn or nested pair as a :class:`Steer`), call
  ``icron.yield_(note)`` with a pending local job (letting ``assistant``
  continue undisturbed), or call ``icron.yield_(note)`` with no pending jobs
  (stopping ``assistant`` recursively and handing off upward).
- :func:`run_pair_sync` *(synchronous, non-steering)*: runs both sides strictly
  sequentially on the caller's thread without concurrent check-ins or mid-turn
  steering.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable, List, Literal, Optional, Tuple, Union

from ..context import InteractionContext
from ..items import Message
from ..model import Model, SampleParams
from ..runtime_config import InteractionConfigSnapshot
from ..user import UserInteraction
from .icron import Icron, IcronError, Wakeup
from .kernel import Interrupt, STOPPED, Steer, TurnHost, TurnResult, run_turn
from .preemption import NOT_PREEMPTIBLE, Preemption, Urgency
from .supervision import Yield, turn_yield


PairRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class PairParticipant:
    """One side of a two-model interaction pair."""

    context: InteractionContext
    model: Model
    environment: object
    config: InteractionConfigSnapshot
    host: TurnHost
    sample_params: Optional[SampleParams] = None


@dataclass(frozen=True)
class NestedPair:
    """A steering (or sync) pair acting as the ``assistant`` peer of an outer pair.

    When driven as an outer pair's ``assistant``, incoming messages from the
    outer ``user`` are delivered into ``user.context`` (the inner manager),
    ``user`` and ``assistant`` interact using their own independent ``icron``
    and steering loop, and an upward ``icron.yield_(note)`` from the inner
    ``user`` (with no pending local jobs) returns ``note`` as the reply to the
    outer ``user``.
    """

    user: PairParticipant
    assistant: Union[PairParticipant, "NestedPair"]
    icron: Icron
    max_turns: Optional[int] = None
    steer_urgency: Urgency = Urgency.IMMEDIATE
    sync: bool = False
    wait_for_wake: Optional[Callable[[], Optional[Wakeup]]] = None
    on_exchange: Optional[Callable[[PairRole, str], None]] = None

    def __post_init__(self) -> None:
        _validate_pair_args(
            self.user,
            self.assistant,
            self.icron,
            max_turns=self.max_turns,
            incoming_text=None,
            fn_name="NestedPair",
        )
        if not isinstance(self.steer_urgency, Urgency):
            raise TypeError("steer_urgency must be an Urgency.")
        if not isinstance(self.sync, bool):
            raise TypeError("sync must be a bool.")
        if self.wait_for_wake is not None and not callable(self.wait_for_wake):
            raise TypeError("wait_for_wake must be callable or None.")
        if self.on_exchange is not None and not callable(self.on_exchange):
            raise TypeError("on_exchange must be callable or None.")


PairPeer = Union[PairParticipant, NestedPair]


@dataclass(frozen=True)
class PairResult:
    """How a :func:`run_pair` or :func:`run_pair_sync` invocation paused or ended."""

    handoff: Yield
    source: PairRole
    turns: int


_ACTIVE_ASSISTANT_WAKE_HEADER = (
    "[pair: assistant turn is currently active; a plain reply steers it, "
    "icron.yield_(note) with a pending local job lets it continue, and "
    "icron.yield_(note) with no pending jobs stops it and hands off.]"
)

_ACTIVE_ASSISTANT_OUTER_STEER_HEADER = (
    "[pair: outer supervisor steered while your assistant turn is currently active; "
    "a plain reply steers your assistant, icron.yield_(note) with a pending local "
    "job lets it continue, and icron.yield_(note) with no pending jobs stops it "
    "and reports back to the outer supervisor.]"
)


def _last_user_text(context: InteractionContext) -> str:
    for item in reversed(context.items):
        if isinstance(item, Message) and item.role == "user":
            return item.content_text
    return ""


def _cancel_icron_jobs(icron: Icron) -> None:
    """Cancel pending jobs on ``icron`` and drop queued wakes while keeping it reusable."""
    for job in icron.jobs(by="host"):
        if job.pending:
            try:
                icron.cancel(job.job_id, by="host")
            except IcronError:
                pass
    icron.take_wakes()


def _default_wait_for_wake(
    icron: Icron,
    host: TurnHost,
    *,
    poll_seconds: float = 0.05,
) -> Optional[Wakeup]:
    """Wait for a local icron wake-up while respecting host stops and idle release."""
    while True:
        wake = icron.take_wakes()
        if wake is not None:
            return wake
        if host.stop_requested():
            return None
        if icron.main.state != "suspended" and icron.undelivered() == 0:
            return None
        time.sleep(poll_seconds)


def _validate_pair_args(
    user: PairParticipant,
    assistant: PairPeer,
    icron: Icron,
    *,
    max_turns: Optional[int],
    incoming_text: Optional[str],
    fn_name: str,
) -> None:
    if not isinstance(user, PairParticipant):
        raise TypeError("user must be a PairParticipant.")
    if not isinstance(assistant, (PairParticipant, NestedPair)):
        raise TypeError("assistant must be a PairParticipant or NestedPair.")
    if not isinstance(icron, Icron):
        raise TypeError("icron must be an Icron instance.")
    if not icron.external_supervisor:
        raise ValueError(f"{fn_name} requires Icron(external_supervisor=True).")
    if max_turns is not None and (
        isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns <= 0
    ):
        raise ValueError("max_turns must be a positive integer or None.")
    if incoming_text is not None and (
        not isinstance(incoming_text, str) or not incoming_text.strip()
    ):
        raise ValueError("incoming_text must be a non-empty string or None.")


class _CombinedOperation:
    """Compose pair-level Preemption with a delegate host's preemptible operation."""

    def __init__(self, inner, outer) -> None:
        self._inner = inner
        self._outer = outer
        self._entered_inner = False

    @property
    def skipped(self) -> bool:
        return bool(self._outer.skipped or (self._entered_inner and self._inner.skipped))

    @property
    def cancelled(self) -> bool:
        return bool((self._entered_inner and self._inner.cancelled) or self._outer.cancelled)

    @property
    def cancel_reason(self) -> Optional[str]:
        inner_reason = self._inner.cancel_reason if self._entered_inner else None
        return inner_reason or self._outer.cancel_reason

    def __enter__(self) -> "_CombinedOperation":
        self._outer.__enter__()
        if not self._outer.skipped:
            try:
                self._inner.__enter__()
                self._entered_inner = True
            except BaseException:
                self._outer.__exit__(None, None, None)
                raise
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            if self._entered_inner:
                self._inner.__exit__(exc_type, exc, tb)
        finally:
            self._outer.__exit__(exc_type, exc, tb)
        return False


_SteerEntry = Tuple[
    Message,
    Urgency,
    Optional[Callable[[], None]],
    Optional[Callable[[], None]],
]


class _SteerChannel:
    """Thread-safe steering, stopping, and preemption channel for a peer turn or nested pair."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._preemption = Preemption()
        self._pending: List[_SteerEntry] = []
        self._closed = False
        self._on_signal: Optional[Callable[[], None]] = None
        self._on_stop: Optional[Callable[[Urgency], None]] = None

    def set_hooks(
        self,
        *,
        on_signal: Optional[Callable[[], None]] = None,
        on_stop: Optional[Callable[[Urgency], None]] = None,
    ) -> None:
        with self._lock:
            self._on_signal = on_signal
            self._on_stop = on_stop

    def clear_hooks(self) -> None:
        with self._lock:
            self._on_signal = None
            self._on_stop = None

    def push_steer(
        self,
        text: str,
        urgency: Urgency,
        *,
        on_consumed: Optional[Callable[[], None]] = None,
        on_appended: Optional[Callable[[], None]] = None,
    ) -> bool:
        with self._lock:
            if self._closed or self._preemption.stop_level is not None:
                return False
            self._pending.append((Message("user", text), urgency, on_consumed, on_appended))
            on_signal = self._on_signal
        self._preemption.flush(urgency)
        if on_signal is not None:
            on_signal()
        return True

    def request_stop(self, urgency: Urgency = Urgency.PREEMPT) -> None:
        with self._lock:
            self._closed = True
            on_signal = self._on_signal
            on_stop = self._on_stop
        self._preemption.stop(urgency)
        if on_stop is not None:
            on_stop(urgency)
        if on_signal is not None:
            on_signal()

    def close_for_steers(self) -> None:
        with self._lock:
            self._closed = True

    def has_pending_steers(self) -> bool:
        with self._lock:
            return bool(self._pending) and self._preemption.stop_level is None

    def should_stop(self) -> bool:
        stop = self._preemption.stop_level
        return stop is not None and stop >= Urgency.IMMEDIATE

    def stop_requested(self) -> bool:
        return self._preemption.stop_level is not None

    def due(self) -> bool:
        return self._preemption.due()

    def take_entries(self) -> Tuple[List[_SteerEntry], Optional[Urgency]]:
        with self._lock:
            if self._preemption.stop_level is not None:
                return [], None
            entries = list(self._pending)
            self._pending.clear()
        self._preemption.take()
        max_urgency = max((urg for _, urg, _, _ in entries), default=None)
        return entries, max_urgency

    def drain_unconsumed_steers(self) -> Tuple[Message, ...]:
        with self._lock:
            msgs = tuple(msg for msg, _, _, _ in self._pending)
            self._pending.clear()
            return msgs

    def operation(self, cancel, *, retry: bool = False):
        return self._preemption.operation(cancel, retry=retry)


class _SteerableHost(TurnHost):
    """Thread-safe TurnHost proxy adding pair steering and preemption to a host."""

    def __init__(
        self,
        delegate: TurnHost,
        *,
        channel: Optional[_SteerChannel] = None,
        outer_control: Optional[_SteerChannel] = None,
        icron: Optional[Icron] = None,
    ) -> None:
        self._delegate = delegate
        self._channel = channel if channel is not None else _SteerChannel()
        self._outer_control = outer_control
        self._icron = icron
        self._post_append: List[Callable[[], None]] = []
        self._max_outer_steer_urgency: Optional[Urgency] = None

    @property
    def channel(self) -> _SteerChannel:
        return self._channel

    @property
    def max_outer_steer_urgency(self) -> Optional[Urgency]:
        return self._max_outer_steer_urgency

    @property
    def renderer(self):
        return self._delegate.renderer

    def push_steer(
        self,
        text: str,
        urgency: Urgency,
        *,
        on_consumed: Optional[Callable[[], None]] = None,
        on_appended: Optional[Callable[[], None]] = None,
    ) -> bool:
        return self._channel.push_steer(
            text,
            urgency,
            on_consumed=on_consumed,
            on_appended=on_appended,
        )

    def request_stop(self, urgency: Urgency = Urgency.PREEMPT) -> None:
        self._channel.request_stop(urgency)

    def close_for_steers(self) -> None:
        self._channel.close_for_steers()

    def drain_unconsumed_steers(self) -> Tuple[Message, ...]:
        return self._channel.drain_unconsumed_steers()

    def append(self, context, items) -> None:
        self._delegate.append(context, items)
        if self._post_append:
            callbacks = list(self._post_append)
            self._post_append.clear()
            for callback in callbacks:
                callback()

    def show(self, items) -> None:
        self._delegate.show(items)

    def phase(self, phase: str) -> None:
        self._delegate.phase(phase)

    def tool_phase(self, call) -> None:
        self._delegate.tool_phase(call)

    def tool_approval(self, call):
        return self._delegate.tool_approval(call)

    def should_stop(self) -> bool:
        return (
            self._channel.should_stop()
            or (self._outer_control is not None and self._outer_control.should_stop())
            or self._delegate.should_stop()
        )

    def stop_requested(self) -> bool:
        return (
            self._channel.stop_requested()
            or (self._outer_control is not None and self._outer_control.stop_requested())
            or self._delegate.stop_requested()
        )

    def should_steer(self) -> bool:
        if self.stop_requested():
            return False
        return (
            self._channel.due()
            or (self._outer_control is not None and self._outer_control.due())
            or self._delegate.should_steer()
        )

    def interrupt(self):
        if self.stop_requested():
            return Interrupt.STOP
        delegate_answer = self._delegate.interrupt()
        if delegate_answer is Interrupt.STOP:
            return Interrupt.STOP
        if self.stop_requested():
            return Interrupt.STOP
        entries, _ = self._channel.take_entries()
        outer_entries: List[_SteerEntry] = []
        if self._outer_control is not None:
            outer_entries, outer_urg = self._outer_control.take_entries()
            if outer_urg is not None:
                if self._max_outer_steer_urgency is None:
                    self._max_outer_steer_urgency = outer_urg
                else:
                    self._max_outer_steer_urgency = max(self._max_outer_steer_urgency, outer_urg)
        if self.stop_requested():
            return Interrupt.STOP
        msgs: List[Message] = []
        if isinstance(delegate_answer, Steer):
            msgs.extend(delegate_answer.messages)
        for msg, _, on_consumed, on_appended in (*entries, *outer_entries):
            msgs.append(msg)
            if on_consumed is not None:
                on_consumed()
            if on_appended is not None:
                self._post_append.append(on_appended)
        if self._icron is not None:
            wake = self._icron.take_wakes()
            if wake is not None:
                msgs.append(Message("user", wake.text()))
        if msgs:
            return Steer(tuple(msgs))
        return Interrupt.CONTINUE

    def reboot_requested(self) -> bool:
        return self._delegate.reboot_requested()

    def skipped_output(self) -> str:
        return self._delegate.skipped_output()

    def compacted(self, result) -> None:
        self._delegate.compacted(result)

    def compaction_config(self, config):
        return self._delegate.compaction_config(config)

    def preemptible(self, cancel, *, retry: bool = False):
        safe_cancel = cancel
        if cancel is not None and self._outer_control is not None:
            cancel_lock = threading.Lock()
            cancel_done = False

            def _once_cancel() -> None:
                nonlocal cancel_done
                with cancel_lock:
                    if cancel_done:
                        return
                    cancel_done = True
                cancel()

            safe_cancel = _once_cancel
        op = self._channel.operation(safe_cancel, retry=retry)
        if self._outer_control is not None:
            outer_op = self._outer_control.operation(safe_cancel, retry=retry)
            op = _CombinedOperation(op, outer_op)
        outer = self._delegate.preemptible(safe_cancel, retry=retry)
        if outer is NOT_PREEMPTIBLE:
            return op
        return _CombinedOperation(op, outer)

    def trace(self, op: str, **tags):
        return self._delegate.trace(op, **tags)

    def log_path(self):
        return self._delegate.log_path()

    def compaction_log(self, environment):
        return self._delegate.compaction_log(environment)

    def notice(self, text: str) -> None:
        self._delegate.notice(text)

    def after_sample(self, model, sample) -> None:
        self._delegate.after_sample(model, sample)

    def retryable_failure(self) -> None:
        self._delegate.retryable_failure()

    def retry_cancelled(self) -> bool:
        return self._delegate.retry_cancelled()

    def show_error(self, exc) -> None:
        self._delegate.show_error(exc)

    def retry_progress(self, failed: int, attempts: Optional[int]) -> None:
        self._delegate.retry_progress(failed, attempts)


class _AssistantActor:
    """Uniform adapter over either a leaf :class:`PairParticipant` or a :class:`NestedPair`."""

    def __init__(self, peer: PairPeer) -> None:
        self._peer = peer

    def deliver_input(self, messages: Tuple[Message, ...]) -> None:
        """Persist incoming outer messages into the peer's entry context before starting."""
        target = self._peer if isinstance(self._peer, PairParticipant) else self._peer.user
        target.host.append(
            target.context,
            UserInteraction(messages).context_items(),
        )

    def run(self, control: _SteerChannel) -> Tuple[TurnResult, Optional[Yield]]:
        """Run one logical exchange under ``control``; return ``(TurnResult, override_yield)``."""
        if isinstance(self._peer, PairParticipant):
            asst_host = _SteerableHost(self._peer.host, channel=control)
            turn = run_turn(
                self._peer.context,
                self._peer.model,
                self._peer.environment,
                self._peer.config,
                asst_host,
                sample_params=self._peer.sample_params,
            )
            return turn, None

        nested = self._peer
        if nested.sync:
            inner_res = _run_pair_sync_impl(
                nested.user,
                nested.assistant,
                nested.icron,
                incoming_text=None,
                max_turns=nested.max_turns,
                wait_for_wake=nested.wait_for_wake,
                on_exchange=nested.on_exchange,
                outer_control=control,
            )
        else:
            inner_res = _run_pair_impl(
                nested.user,
                nested.assistant,
                nested.icron,
                incoming_text=None,
                max_turns=nested.max_turns,
                steer_urgency=nested.steer_urgency,
                wait_for_wake=nested.wait_for_wake,
                on_exchange=nested.on_exchange,
                outer_control=control,
            )
        if inner_res.source == "user" and inner_res.handoff.kind == "yielded":
            assert inner_res.handoff.yield_text is not None
            return TurnResult("ended", inner_res.handoff.yield_text), None
        return STOPPED, inner_res.handoff

    def make_yield(self, turn: TurnResult, *, prompt_text: str, override: Optional[Yield] = None) -> Yield:
        if override is not None:
            return override
        target = self._peer if isinstance(self._peer, PairParticipant) else self._peer.user
        return turn_yield(turn, target.context, job_text=prompt_text)


class _AssistantRun:
    """Background execution state for one active assistant turn or nested pair run."""

    def __init__(self, control: _SteerChannel, prompt_text: str) -> None:
        self.control = control
        self.prompt_text = prompt_text
        self.thread: Optional[threading.Thread] = None
        self.finished = False
        self.result: Optional[TurnResult] = None
        self.override_yield: Optional[Yield] = None
        self.exc: Optional[BaseException] = None
        self.delivered_to_user = False
        self.stopped_by_pair = False

    def join(self) -> None:
        if self.thread is not None:
            self.thread.join()


def run_pair_sync(
    user: PairParticipant,
    assistant: PairPeer,
    icron: Icron,
    *,
    incoming_text: Optional[str] = None,
    max_turns: Optional[int] = None,
    wait_for_wake: Optional[Callable[[], Optional[Wakeup]]] = None,
    on_exchange: Optional[Callable[[PairRole, str], None]] = None,
) -> PairResult:
    """Drive a ``(user, assistant)`` pair synchronously without mid-turn steering.

    - ``incoming_text`` (if given) is appended to ``user.context`` as a
      :class:`UserInteraction` before the first turn; omit it to continue from
      an already-seeded ``user.context``.
    - A normal ``user`` ``end_turn`` bridges ``final_text`` into ``assistant``,
      runs one ``assistant`` turn, and bridges ``assistant``'s ``final_text``
      back into ``user``.
    - ``assistant`` may be a :class:`PairParticipant` or a :class:`NestedPair`
      (whose upward ``icron.yield_(note)`` acts as its reply).
    - A ``user`` ``icron.yield_(note)`` with a pending local ``icron`` job
      waits for that wake-up and resumes ``user`` without messaging
      ``assistant``. With no local job pending, :func:`run_pair_sync` returns a
      ``yielded`` :class:`PairResult` upward so an outer supervisor can inspect,
      stop, or later resume the pair.
    """
    _validate_pair_args(
        user,
        assistant,
        icron,
        max_turns=max_turns,
        incoming_text=incoming_text,
        fn_name="run_pair_sync",
    )
    return _run_pair_sync_impl(
        user,
        assistant,
        icron,
        incoming_text=incoming_text,
        max_turns=max_turns,
        wait_for_wake=wait_for_wake,
        on_exchange=on_exchange,
        outer_control=None,
    )


def _run_pair_sync_impl(
    user: PairParticipant,
    assistant: PairPeer,
    icron: Icron,
    *,
    incoming_text: Optional[str],
    max_turns: Optional[int],
    wait_for_wake: Optional[Callable[[], Optional[Wakeup]]],
    on_exchange: Optional[Callable[[PairRole, str], None]],
    outer_control: Optional[_SteerChannel],
) -> PairResult:
    if incoming_text is not None:
        user.host.append(
            user.context,
            UserInteraction((Message("user", incoming_text),)).context_items(),
        )
        job_text = incoming_text
    else:
        job_text = _last_user_text(user.context)

    actor = _AssistantActor(assistant)
    turns = 0
    resumes = 0
    cond = threading.Condition()
    active_child_control: Optional[_SteerChannel] = None

    if outer_control is not None:
        def _on_outer_signal() -> None:
            with cond:
                cond.notify_all()

        def _on_outer_stop(urgency: Urgency) -> None:
            with cond:
                child = active_child_control
                cond.notify_all()
            if child is not None:
                child.request_stop(urgency)

        outer_control.set_hooks(on_signal=_on_outer_signal, on_stop=_on_outer_stop)

    try:
        while True:
            if outer_control is not None and outer_control.stop_requested():
                return PairResult(
                    handoff=turn_yield(STOPPED, user.context, job_text=job_text, resumes=resumes),
                    source="user",
                    turns=turns,
                )
            u_host: TurnHost = (
                user.host
                if outer_control is None
                else _SteerableHost(user.host, outer_control=outer_control)
            )
            icron.begin_turn()
            try:
                u_turn = run_turn(
                    user.context,
                    user.model,
                    user.environment,
                    user.config,
                    u_host,
                    sample_params=user.sample_params,
                    control=icron,
                )
            except Exception as exc:
                icron.handoff(
                    turn_yield(exc, user.context, job_text=job_text, resumes=resumes),
                    user.context.items,
                )
                raise

            u_yield = turn_yield(u_turn, user.context, job_text=job_text, resumes=resumes)
            waits_for = icron.handoff(u_yield, user.context.items)

            if u_turn.kind == "ended":
                assert u_turn.final_text is not None
                actor.deliver_input((Message("user", u_turn.final_text),))
                if on_exchange is not None:
                    on_exchange("user", u_turn.final_text)
                child_control = _SteerChannel()
                with cond:
                    active_child_control = child_control
                    if outer_control is not None and outer_control.stop_requested():
                        child_control.request_stop(Urgency.PREEMPT)
                try:
                    a_turn, override_yield = actor.run(child_control)
                finally:
                    child_control.close_for_steers()
                    with cond:
                        active_child_control = None
                if a_turn.kind != "ended":
                    return PairResult(
                        handoff=actor.make_yield(
                            a_turn,
                            prompt_text=u_turn.final_text,
                            override=override_yield,
                        ),
                        source="assistant",
                        turns=turns,
                    )
                assert a_turn.final_text is not None
                turns += 1
                job_text = a_turn.final_text
                user.host.append(
                    user.context,
                    UserInteraction((Message("user", job_text),)).context_items(),
                )
                if on_exchange is not None:
                    on_exchange("assistant", a_turn.final_text)
                if max_turns is not None and turns >= max_turns:
                    return PairResult(
                        handoff=actor.make_yield(
                            a_turn,
                            prompt_text=u_turn.final_text,
                            override=override_yield,
                        ),
                        source="assistant",
                        turns=turns,
                    )
                continue

            if u_turn.kind == "yielded":
                if waits_for is None and icron.undelivered() == 0:
                    return PairResult(handoff=u_yield, source="user", turns=turns)
                if outer_control is not None:
                    woke_from_outer = False
                    while True:
                        if outer_control.stop_requested() or user.host.stop_requested():
                            return PairResult(
                                handoff=turn_yield(STOPPED, user.context, job_text=job_text, resumes=resumes),
                                source="user",
                                turns=turns,
                            )
                        if outer_control.has_pending_steers():
                            entries, _ = outer_control.take_entries()
                            if entries:
                                msgs = tuple(msg for msg, _, _, _ in entries)
                                for _, _, on_consumed, _ in entries:
                                    if on_consumed is not None:
                                        on_consumed()
                                job_text = msgs[-1].content_text
                                user.host.append(user.context, UserInteraction(msgs).context_items())
                                for _, _, _, on_appended in entries:
                                    if on_appended is not None:
                                        on_appended()
                                woke_from_outer = True
                                break
                        wake = icron.take_wakes()
                        if wake is not None:
                            resumes += 1
                            job_text = wake.text()
                            user.host.append(
                                user.context,
                                UserInteraction((Message("user", job_text),)).context_items(),
                            )
                            woke_from_outer = True
                            break
                        if icron.main.state != "suspended" and icron.undelivered() == 0:
                            return PairResult(handoff=u_yield, source="user", turns=turns)
                        with cond:
                            if (
                                not outer_control.stop_requested()
                                and not outer_control.has_pending_steers()
                                and icron.undelivered() == 0
                            ):
                                cond.wait(timeout=0.05)
                    if woke_from_outer:
                        continue
                wake = (
                    wait_for_wake()
                    if wait_for_wake is not None
                    else _default_wait_for_wake(icron, user.host)
                )
                if wake is None:
                    if user.host.stop_requested():
                        return PairResult(
                            handoff=turn_yield(STOPPED, user.context, job_text=job_text, resumes=resumes),
                            source="user",
                            turns=turns,
                        )
                    return PairResult(handoff=u_yield, source="user", turns=turns)
                resumes += 1
                job_text = wake.text()
                user.host.append(
                    user.context,
                    UserInteraction((Message("user", job_text),)).context_items(),
                )
                continue

            return PairResult(handoff=u_yield, source="user", turns=turns)
    finally:
        if outer_control is not None:
            outer_control.clear_hooks()
            if outer_control.stop_requested():
                _cancel_icron_jobs(icron)


def run_pair(
    user: PairParticipant,
    assistant: PairPeer,
    icron: Icron,
    *,
    incoming_text: Optional[str] = None,
    max_turns: Optional[int] = None,
    steer_urgency: Urgency = Urgency.IMMEDIATE,
    wait_for_wake: Optional[Callable[[], Optional[Wakeup]]] = None,
    on_exchange: Optional[Callable[[PairRole, str], None]] = None,
) -> PairResult:
    """Drive a ``(user, assistant)`` pair with concurrent ``icron`` wake-ups and steering.

    - ``incoming_text`` (if given) is appended to ``user.context`` as a
      :class:`UserInteraction` before the first turn; omit it to continue from
      an already-seeded ``user.context``.
    - ``assistant`` may be a leaf :class:`PairParticipant` or a
      :class:`NestedPair` (whose upward ``icron.yield_(note)`` acts as its
      reply and which receives outer steers/stops recursively).
    - A normal ``user`` ``end_turn`` bridges ``final_text`` into ``assistant``
      and runs ``assistant`` on a worker thread.
    - If a ``user``-scheduled ``icron`` job fires while ``assistant`` is still
      active, its wake-up is delivered into ``user.context`` and ``user`` runs
      a turn (and may execute arbitrary tool calls before finishing):
      - A plain ``user`` reply steers the active ``assistant`` turn at
        ``steer_urgency`` (default :attr:`Urgency.IMMEDIATE`).
      - ``icron.yield_(note)`` with a pending local job lets ``assistant``
        continue undisturbed.
      - ``icron.yield_(note)`` with no pending local jobs stops ``assistant``
        (recursively) and returns a ``yielded`` :class:`PairResult` upward.
    - If ``assistant`` finishes while ``user`` is mid-check-in, its reply is
      steered into ``user``'s active turn (unless ``max_turns`` was reached).
    """
    _validate_pair_args(
        user,
        assistant,
        icron,
        max_turns=max_turns,
        incoming_text=incoming_text,
        fn_name="run_pair",
    )
    if not isinstance(steer_urgency, Urgency):
        raise TypeError("steer_urgency must be an Urgency.")

    return _run_pair_impl(
        user,
        assistant,
        icron,
        incoming_text=incoming_text,
        max_turns=max_turns,
        steer_urgency=steer_urgency,
        wait_for_wake=wait_for_wake,
        on_exchange=on_exchange,
        outer_control=None,
    )


def _run_pair_impl(
    user: PairParticipant,
    assistant: PairPeer,
    icron: Icron,
    *,
    incoming_text: Optional[str],
    max_turns: Optional[int],
    steer_urgency: Urgency,
    wait_for_wake: Optional[Callable[[], Optional[Wakeup]]],
    on_exchange: Optional[Callable[[PairRole, str], None]],
    outer_control: Optional[_SteerChannel],
) -> PairResult:
    if incoming_text is not None:
        user.host.append(
            user.context,
            UserInteraction((Message("user", incoming_text),)).context_items(),
        )
        job_text = incoming_text
    else:
        job_text = _last_user_text(user.context)

    actor = _AssistantActor(assistant)
    cond = threading.Condition()
    turns = 0
    resumes = 0
    active_asst: Optional[_AssistantRun] = None
    active_user_host: Optional[_SteerableHost] = None
    turn_trigger_urgency: Optional[Urgency] = None

    if outer_control is not None:
        def _on_outer_signal() -> None:
            with cond:
                cond.notify_all()

        def _on_outer_stop(urgency: Urgency) -> None:
            with cond:
                run = active_asst
                if run is not None:
                    run.stopped_by_pair = True
                cond.notify_all()
            if run is not None:
                run.control.request_stop(urgency)

        outer_control.set_hooks(on_signal=_on_outer_signal, on_stop=_on_outer_stop)

    def _set_active_asst(run: Optional[_AssistantRun]) -> None:
        nonlocal active_asst
        with cond:
            active_asst = run

    def _start_assistant(messages: Tuple[Message, ...], prompt_text: str, *, announce: bool) -> _AssistantRun:
        nonlocal active_asst
        actor.deliver_input(messages)
        if announce and on_exchange is not None:
            on_exchange("user", prompt_text)
        control = _SteerChannel()
        run = _AssistantRun(control, prompt_text)

        def _worker() -> None:
            result: Optional[TurnResult] = None
            override_yield: Optional[Yield] = None
            exc: Optional[BaseException] = None
            try:
                result, override_yield = actor.run(control)
            except BaseException as err:
                exc = err
            finally:
                control.close_for_steers()

            action = None
            with cond:
                run.result = result
                run.override_yield = override_yield
                run.exc = exc
                run.finished = True
                u_host = active_user_host
                if u_host is not None:
                    if exc is not None or result is None or result.kind != "ended":
                        action = ("stop", u_host, None)
                    elif max_turns is not None and turns + 1 >= max_turns:
                        action = ("stop", u_host, None)
                    else:
                        assert result.final_text is not None
                        action = ("steer", u_host, result.final_text)
                cond.notify_all()

            if action is not None:
                kind, u_host, text = action
                if kind == "stop":
                    u_host.request_stop(Urgency.IMMEDIATE)
                else:
                    assert text is not None

                    def _mark_delivered() -> None:
                        with cond:
                            run.delivered_to_user = True

                    def _notify_exchange() -> None:
                        if on_exchange is not None:
                            on_exchange("assistant", text)

                    u_host.push_steer(
                        text,
                        Urgency.IMMEDIATE,
                        on_consumed=_mark_delivered,
                        on_appended=_notify_exchange,
                    )

        thread = threading.Thread(target=_worker, name="pythia-pair-assistant", daemon=True)
        run.thread = thread
        thread.start()
        with cond:
            active_asst = run
            already_stopped = outer_control is not None and outer_control.stop_requested()
            if already_stopped:
                run.stopped_by_pair = True
        if already_stopped:
            run.control.request_stop(Urgency.PREEMPT)
        return run

    def _stop_assistant(run: _AssistantRun) -> None:
        with cond:
            run.stopped_by_pair = True
        run.control.request_stop(Urgency.PREEMPT)
        run.join()

    def _retire_finished_assistant(
        run: _AssistantRun,
        *,
        persist_to_user: bool = True,
    ) -> Tuple[Optional[PairResult], Tuple[Message, ...]]:
        """Join a finished assistant run and reconcile turns, replies, and steers."""
        nonlocal turns, job_text
        run.join()
        unconsumed = run.control.drain_unconsumed_steers()
        if run.exc is not None:
            raise run.exc
        assert run.result is not None
        a_turn = run.result
        if a_turn.kind != "ended":
            if run.stopped_by_pair:
                return None, ()
            return (
                PairResult(
                    handoff=actor.make_yield(
                        a_turn,
                        prompt_text=run.prompt_text,
                        override=run.override_yield,
                    ),
                    source="assistant",
                    turns=turns,
                ),
                (),
            )
        assert a_turn.final_text is not None
        turns += 1
        job_text = a_turn.final_text
        if persist_to_user and not run.delivered_to_user:
            user.host.append(
                user.context,
                UserInteraction((Message("user", job_text),)).context_items(),
            )
            if on_exchange is not None:
                on_exchange("assistant", a_turn.final_text)
        if max_turns is not None and turns >= max_turns:
            return (
                PairResult(
                    handoff=actor.make_yield(
                        a_turn,
                        prompt_text=run.prompt_text,
                        override=run.override_yield,
                    ),
                    source="assistant",
                    turns=turns,
                ),
                (),
            )
        return None, unconsumed

    def _outer_stopped() -> bool:
        return outer_control is not None and outer_control.stop_requested()

    def _run_user_turn() -> Tuple[TurnResult, Yield, Optional[object], Optional[Urgency]]:
        nonlocal active_user_host
        u_host = _SteerableHost(user.host, outer_control=outer_control, icron=icron)
        with cond:
            active_user_host = u_host
        icron.begin_turn()
        try:
            u_turn = run_turn(
                user.context,
                user.model,
                user.environment,
                user.config,
                u_host,
                sample_params=user.sample_params,
                control=icron,
            )
        except Exception as exc:
            u_host.close_for_steers()
            with cond:
                active_user_host = None
            icron.handoff(
                turn_yield(exc, user.context, job_text=job_text, resumes=resumes),
                user.context.items,
            )
            raise
        finally:
            u_host.close_for_steers()
            with cond:
                active_user_host = None
        u_yield = turn_yield(u_turn, user.context, job_text=job_text, resumes=resumes)
        waits_for = icron.handoff(u_yield, user.context.items)
        return u_turn, u_yield, waits_for, u_host.max_outer_steer_urgency

    try:
        while True:
            if _outer_stopped():
                if active_asst is not None:
                    run = active_asst
                    _set_active_asst(None)
                    _stop_assistant(run)
                return PairResult(
                    handoff=turn_yield(STOPPED, user.context, job_text=job_text, resumes=resumes),
                    source="user",
                    turns=turns,
                )

            # If assistant is active, wait for completion, outer steer/stop, or an icron wake-up.
            if active_asst is not None:
                while True:
                    with cond:
                        finished = active_asst.finished
                        outer_steers = outer_control is not None and outer_control.has_pending_steers()
                        if (
                            not finished
                            and not outer_steers
                            and icron.undelivered() == 0
                            and not user.host.stop_requested()
                            and not _outer_stopped()
                        ):
                            cond.wait(timeout=0.05)
                            finished = active_asst.finished
                    if finished:
                        run = active_asst
                        _set_active_asst(None)
                        done_result, unconsumed = _retire_finished_assistant(run)
                        if done_result is not None:
                            return done_result
                        if unconsumed:
                            _start_assistant(
                                unconsumed,
                                unconsumed[-1].content_text,
                                announce=False,
                            )
                            continue
                        break
                    if user.host.stop_requested() or _outer_stopped():
                        run = active_asst
                        _set_active_asst(None)
                        _stop_assistant(run)
                        return PairResult(
                            handoff=turn_yield(STOPPED, user.context, job_text=job_text, resumes=resumes),
                            source="user",
                            turns=turns,
                        )
                    if outer_control is not None and outer_control.has_pending_steers():
                        entries, max_urg = outer_control.take_entries()
                        if entries:
                            for _, _, on_consumed, _ in entries:
                                if on_consumed is not None:
                                    on_consumed()
                            combined = "\n\n".join(msg.content_text for msg, _, _, _ in entries)
                            job_text = f"{_ACTIVE_ASSISTANT_OUTER_STEER_HEADER}\n\n{combined}"
                            user.host.append(
                                user.context,
                                UserInteraction((Message("user", job_text),)).context_items(),
                            )
                            for _, _, _, on_appended in entries:
                                if on_appended is not None:
                                    on_appended()
                            turn_trigger_urgency = max_urg
                            break
                    wake = icron.take_wakes()
                    if wake is not None:
                        resumes += 1
                        job_text = f"{_ACTIVE_ASSISTANT_WAKE_HEADER}\n\n{wake.text()}"
                        user.host.append(
                            user.context,
                            UserInteraction((Message("user", job_text),)).context_items(),
                        )
                        turn_trigger_urgency = None
                        break

            u_turn, u_yield, waits_for, host_outer_urg = _run_user_turn()
            effective_steer_urgency = steer_urgency
            if turn_trigger_urgency is not None:
                effective_steer_urgency = max(effective_steer_urgency, turn_trigger_urgency)
            if host_outer_urg is not None:
                effective_steer_urgency = max(effective_steer_urgency, host_outer_urg)
            turn_trigger_urgency = None

            # Reconcile if assistant finished during user's check-in turn.
            asst_reply_unseen_by_user = False
            unconsumed_steers: Tuple[Message, ...] = ()
            if active_asst is not None:
                with cond:
                    asst_finished = active_asst.finished
                if asst_finished:
                    run = active_asst
                    _set_active_asst(None)
                    asst_reply_unseen_by_user = not run.delivered_to_user
                    done_result, unconsumed_steers = _retire_finished_assistant(run)
                    if done_result is not None:
                        return done_result

            if u_turn.kind == "ended":
                assert u_turn.final_text is not None
                if active_asst is not None:
                    if active_asst.control.push_steer(u_turn.final_text, effective_steer_urgency):
                        if on_exchange is not None:
                            on_exchange("user", u_turn.final_text)
                        continue
                    # Assistant finished right before push_steer acquired its lock.
                    run = active_asst
                    _set_active_asst(None)
                    done_result, unconsumed_steers = _retire_finished_assistant(run)
                    if done_result is not None:
                        return done_result
                next_messages = (*unconsumed_steers, Message("user", u_turn.final_text))
                _start_assistant(
                    next_messages,
                    u_turn.final_text,
                    announce=True,
                )
                continue

            if u_turn.kind == "yielded":
                if waits_for is None and icron.undelivered() == 0:
                    if active_asst is not None:
                        run = active_asst
                        _set_active_asst(None)
                        _stop_assistant(run)
                        if run.exc is None and run.result is not None and run.result.kind == "ended":
                            _retire_finished_assistant(run, persist_to_user=True)
                    return PairResult(handoff=u_yield, source="user", turns=turns)
                if active_asst is not None:
                    # Assistant is still active and user yielded onto a pending local job:
                    # return to the multiplexed wait loop so assistant runs undisturbed.
                    continue
                if unconsumed_steers:
                    # Prior steer(s) missed assistant's previous turn end: deliver them now.
                    _start_assistant(
                        unconsumed_steers,
                        unconsumed_steers[-1].content_text,
                        announce=False,
                    )
                    continue
                if asst_reply_unseen_by_user:
                    # Assistant finished right as user yielded; let user read the reply immediately.
                    continue
                if outer_control is not None:
                    woke = False
                    while True:
                        if _outer_stopped() or user.host.stop_requested():
                            return PairResult(
                                handoff=turn_yield(STOPPED, user.context, job_text=job_text, resumes=resumes),
                                source="user",
                                turns=turns,
                            )
                        if outer_control.has_pending_steers():
                            entries, max_urg = outer_control.take_entries()
                            if entries:
                                msgs = tuple(msg for msg, _, _, _ in entries)
                                for _, _, on_consumed, _ in entries:
                                    if on_consumed is not None:
                                        on_consumed()
                                job_text = msgs[-1].content_text
                                user.host.append(user.context, UserInteraction(msgs).context_items())
                                for _, _, _, on_appended in entries:
                                    if on_appended is not None:
                                        on_appended()
                                turn_trigger_urgency = max_urg
                                woke = True
                                break
                        wake = icron.take_wakes()
                        if wake is not None:
                            resumes += 1
                            job_text = wake.text()
                            user.host.append(
                                user.context,
                                UserInteraction((Message("user", job_text),)).context_items(),
                            )
                            woke = True
                            break
                        if icron.main.state != "suspended" and icron.undelivered() == 0:
                            return PairResult(handoff=u_yield, source="user", turns=turns)
                        with cond:
                            if (
                                not _outer_stopped()
                                and not outer_control.has_pending_steers()
                                and icron.undelivered() == 0
                            ):
                                cond.wait(timeout=0.05)
                    if woke:
                        continue
                wake = (
                    wait_for_wake()
                    if wait_for_wake is not None
                    else _default_wait_for_wake(icron, user.host)
                )
                if wake is None:
                    if user.host.stop_requested():
                        return PairResult(
                            handoff=turn_yield(STOPPED, user.context, job_text=job_text, resumes=resumes),
                            source="user",
                            turns=turns,
                        )
                    return PairResult(handoff=u_yield, source="user", turns=turns)
                resumes += 1
                job_text = wake.text()
                user.host.append(
                    user.context,
                    UserInteraction((Message("user", job_text),)).context_items(),
                )
                continue

            if active_asst is not None:
                run = active_asst
                _set_active_asst(None)
                _stop_assistant(run)
            return PairResult(handoff=u_yield, source="user", turns=turns)
    finally:
        if active_asst is not None:
            run = active_asst
            _set_active_asst(None)
            _stop_assistant(run)
        if outer_control is not None:
            outer_control.clear_hooks()
            if outer_control.stop_requested():
                _cancel_icron_jobs(icron)


__all__ = [
    "NestedPair",
    "PairParticipant",
    "PairPeer",
    "PairResult",
    "PairRole",
    "run_pair",
    "run_pair_sync",
]
