"""Two-model pair loop: a ``user`` context (with ``icron``) driving an ``assistant`` context.

Both contexts own their own :class:`InteractionContext`, :class:`Model`,
:class:`Environment`, :class:`TurnHost`, and compaction state. Normal
``end_turn`` replies from the user-side context are bridged as
:class:`UserInteraction` inputs to the assistant-side context, and the
assistant's ``end_turn`` replies are bridged back to the user-side context.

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
  active ``assistant`` turn as a :class:`Steer`), call ``icron.yield_(note)``
  with a pending local job (letting ``assistant`` continue undisturbed), or
  call ``icron.yield_(note)`` with no pending jobs (stopping ``assistant`` and
  handing off upward).
- :func:`run_pair_sync` *(synchronous, non-steering)*: runs both sides strictly
  sequentially on the caller's thread without concurrent check-ins or mid-turn
  steering.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable, List, Literal, Optional, Tuple

from ..context import InteractionContext
from ..items import Message
from ..model import Model, SampleParams
from ..runtime_config import InteractionConfigSnapshot
from ..user import UserInteraction
from .icron import Icron, Wakeup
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


def _last_user_text(context: InteractionContext) -> str:
    for item in reversed(context.items):
        if isinstance(item, Message) and item.role == "user":
            return item.content_text
    return ""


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
    assistant: PairParticipant,
    icron: Icron,
    *,
    max_turns: Optional[int],
    incoming_text: Optional[str],
    fn_name: str,
) -> None:
    if not isinstance(user, PairParticipant):
        raise TypeError("user must be a PairParticipant.")
    if not isinstance(assistant, PairParticipant):
        raise TypeError("assistant must be a PairParticipant.")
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

    @property
    def skipped(self) -> bool:
        return bool(self._inner.skipped or self._outer.skipped)

    @property
    def cancelled(self) -> bool:
        return bool(self._inner.cancelled or self._outer.cancelled)

    @property
    def cancel_reason(self) -> Optional[str]:
        return self._inner.cancel_reason or self._outer.cancel_reason

    def __enter__(self) -> "_CombinedOperation":
        self._outer.__enter__()
        try:
            self._inner.__enter__()
        except BaseException:
            self._outer.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self._inner.__exit__(exc_type, exc, tb)
        finally:
            self._outer.__exit__(exc_type, exc, tb)
        return False


class _SteerableHost(TurnHost):
    """Thread-safe TurnHost proxy adding pair steering and preemption to a host."""

    def __init__(self, delegate: TurnHost, *, icron: Optional[Icron] = None) -> None:
        self._delegate = delegate
        self._icron = icron
        self._preemption = Preemption()
        self._lock = threading.Lock()
        self._pending: List[
            Tuple[Message, Optional[Callable[[], None]], Optional[Callable[[], None]]]
        ] = []
        self._closed = False
        self._post_append: List[Callable[[], None]] = []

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
        with self._lock:
            if self._closed or self._preemption.stop_level is not None:
                return False
            self._pending.append((Message("user", text), on_consumed, on_appended))
        self._preemption.flush(urgency)
        return True

    def request_stop(self, urgency: Urgency = Urgency.PREEMPT) -> None:
        with self._lock:
            self._closed = True
        self._preemption.stop(urgency)

    def close_for_steers(self) -> None:
        with self._lock:
            self._closed = True

    def drain_unconsumed_steers(self) -> Tuple[Message, ...]:
        with self._lock:
            msgs = tuple(msg for msg, _, _ in self._pending)
            self._pending.clear()
            return msgs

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
        stop = self._preemption.stop_level
        return (
            (stop is not None and stop >= Urgency.IMMEDIATE)
            or self._delegate.should_stop()
        )

    def stop_requested(self) -> bool:
        return self._preemption.stop_level is not None or self._delegate.stop_requested()

    def should_steer(self) -> bool:
        if self.stop_requested():
            return False
        return self._preemption.due() or self._delegate.should_steer()

    def interrupt(self):
        if self.stop_requested():
            return Interrupt.STOP
        delegate_answer = self._delegate.interrupt()
        if delegate_answer is Interrupt.STOP:
            return Interrupt.STOP
        with self._lock:
            if self._preemption.stop_level is not None:
                return Interrupt.STOP
            entries = list(self._pending)
            self._pending.clear()
        self._preemption.take()
        msgs: List[Message] = []
        if isinstance(delegate_answer, Steer):
            msgs.extend(delegate_answer.messages)
        for msg, on_consumed, on_appended in entries:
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
        outer = self._delegate.preemptible(cancel, retry=retry)
        inner = self._preemption.operation(cancel, retry=retry)
        if outer is NOT_PREEMPTIBLE:
            return inner
        return _CombinedOperation(inner, outer)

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


class _AssistantRun:
    """Background execution state for one active assistant turn."""

    def __init__(self, host: _SteerableHost, prompt_text: str) -> None:
        self.host = host
        self.prompt_text = prompt_text
        self.thread: Optional[threading.Thread] = None
        self.finished = False
        self.result: Optional[TurnResult] = None
        self.exc: Optional[BaseException] = None
        self.delivered_to_user = False
        self.stopped_by_pair = False

    def join(self) -> None:
        if self.thread is not None:
            self.thread.join()


def run_pair_sync(
    user: PairParticipant,
    assistant: PairParticipant,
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
    if incoming_text is not None:
        user.host.append(
            user.context,
            UserInteraction((Message("user", incoming_text),)).context_items(),
        )
        job_text = incoming_text
    else:
        job_text = _last_user_text(user.context)

    turns = 0
    resumes = 0
    while True:
        icron.begin_turn()
        try:
            u_turn = run_turn(
                user.context,
                user.model,
                user.environment,
                user.config,
                user.host,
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
            assistant.host.append(
                assistant.context,
                UserInteraction((Message("user", u_turn.final_text),)).context_items(),
            )
            if on_exchange is not None:
                on_exchange("user", u_turn.final_text)
            a_turn = run_turn(
                assistant.context,
                assistant.model,
                assistant.environment,
                assistant.config,
                assistant.host,
                sample_params=assistant.sample_params,
            )
            if a_turn.kind != "ended":
                return PairResult(
                    handoff=turn_yield(a_turn, assistant.context, job_text=u_turn.final_text),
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
                    handoff=turn_yield(a_turn, assistant.context, job_text=u_turn.final_text),
                    source="assistant",
                    turns=turns,
                )
            continue

        if u_turn.kind == "yielded":
            if waits_for is None and icron.undelivered() == 0:
                return PairResult(handoff=u_yield, source="user", turns=turns)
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


def run_pair(
    user: PairParticipant,
    assistant: PairParticipant,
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
        and returns a ``yielded`` :class:`PairResult` upward.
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

    if incoming_text is not None:
        user.host.append(
            user.context,
            UserInteraction((Message("user", incoming_text),)).context_items(),
        )
        job_text = incoming_text
    else:
        job_text = _last_user_text(user.context)

    cond = threading.Condition()
    turns = 0
    resumes = 0
    active_asst: Optional[_AssistantRun] = None
    active_user_host: Optional[_SteerableHost] = None

    def _start_assistant(messages: Tuple[Message, ...], prompt_text: str, *, announce: bool) -> _AssistantRun:
        assistant.host.append(
            assistant.context,
            UserInteraction(messages).context_items(),
        )
        if announce and on_exchange is not None:
            on_exchange("user", prompt_text)
        asst_host = _SteerableHost(assistant.host)
        run = _AssistantRun(asst_host, prompt_text)

        def _worker() -> None:
            result: Optional[TurnResult] = None
            exc: Optional[BaseException] = None
            try:
                result = run_turn(
                    assistant.context,
                    assistant.model,
                    assistant.environment,
                    assistant.config,
                    asst_host,
                    sample_params=assistant.sample_params,
                )
            except BaseException as err:
                exc = err
            finally:
                asst_host.close_for_steers()

            action = None
            with cond:
                run.result = result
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
        return run

    def _stop_assistant(run: _AssistantRun) -> None:
        with cond:
            run.stopped_by_pair = True
        run.host.request_stop(Urgency.PREEMPT)
        run.join()

    def _retire_finished_assistant(
        run: _AssistantRun,
        *,
        persist_to_user: bool = True,
    ) -> Tuple[Optional[PairResult], Tuple[Message, ...]]:
        """Join a finished assistant run and reconcile turns, replies, and steers."""
        nonlocal turns, job_text
        run.join()
        unconsumed = run.host.drain_unconsumed_steers()
        if run.exc is not None:
            raise run.exc
        assert run.result is not None
        a_turn = run.result
        if a_turn.kind != "ended":
            if run.stopped_by_pair:
                return None, ()
            return (
                PairResult(
                    handoff=turn_yield(a_turn, assistant.context, job_text=run.prompt_text),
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
                    handoff=turn_yield(a_turn, assistant.context, job_text=run.prompt_text),
                    source="assistant",
                    turns=turns,
                ),
                (),
            )
        return None, unconsumed

    def _run_user_turn() -> Tuple[TurnResult, Yield, Optional[object]]:
        nonlocal active_user_host
        u_host = _SteerableHost(user.host, icron=icron)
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
        return u_turn, u_yield, waits_for

    try:
        while True:
            # If assistant is active, wait for either its completion or an icron wake-up.
            if active_asst is not None:
                while True:
                    with cond:
                        finished = active_asst.finished
                        if not finished and icron.undelivered() == 0 and not user.host.stop_requested():
                            cond.wait(timeout=0.05)
                            finished = active_asst.finished
                    if finished:
                        run = active_asst
                        active_asst = None
                        done_result, unconsumed = _retire_finished_assistant(run)
                        if done_result is not None:
                            return done_result
                        if unconsumed:
                            active_asst = _start_assistant(
                                unconsumed,
                                unconsumed[-1].content_text,
                                announce=False,
                            )
                            continue
                        break
                    if user.host.stop_requested():
                        run = active_asst
                        active_asst = None
                        _stop_assistant(run)
                        return PairResult(
                            handoff=turn_yield(STOPPED, user.context, job_text=job_text, resumes=resumes),
                            source="user",
                            turns=turns,
                        )
                    wake = icron.take_wakes()
                    if wake is not None:
                        resumes += 1
                        job_text = f"{_ACTIVE_ASSISTANT_WAKE_HEADER}\n\n{wake.text()}"
                        user.host.append(
                            user.context,
                            UserInteraction((Message("user", job_text),)).context_items(),
                        )
                        break

            u_turn, u_yield, waits_for = _run_user_turn()

            # Reconcile if assistant finished during user's check-in turn.
            asst_reply_unseen_by_user = False
            unconsumed_steers: Tuple[Message, ...] = ()
            if active_asst is not None:
                with cond:
                    asst_finished = active_asst.finished
                if asst_finished:
                    run = active_asst
                    active_asst = None
                    asst_reply_unseen_by_user = not run.delivered_to_user
                    done_result, unconsumed_steers = _retire_finished_assistant(run)
                    if done_result is not None:
                        return done_result

            if u_turn.kind == "ended":
                assert u_turn.final_text is not None
                if active_asst is not None:
                    if active_asst.host.push_steer(u_turn.final_text, steer_urgency):
                        if on_exchange is not None:
                            on_exchange("user", u_turn.final_text)
                        continue
                    # Assistant finished right before push_steer acquired its lock.
                    run = active_asst
                    active_asst = None
                    done_result, unconsumed_steers = _retire_finished_assistant(run)
                    if done_result is not None:
                        return done_result
                next_messages = (*unconsumed_steers, Message("user", u_turn.final_text))
                active_asst = _start_assistant(
                    next_messages,
                    u_turn.final_text,
                    announce=True,
                )
                continue

            if u_turn.kind == "yielded":
                if waits_for is None and icron.undelivered() == 0:
                    if active_asst is not None:
                        run = active_asst
                        active_asst = None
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
                    active_asst = _start_assistant(
                        unconsumed_steers,
                        unconsumed_steers[-1].content_text,
                        announce=False,
                    )
                    continue
                if asst_reply_unseen_by_user:
                    # Assistant finished right as user yielded; let user read the reply immediately.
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
                active_asst = None
                _stop_assistant(run)
            return PairResult(handoff=u_yield, source="user", turns=turns)
    finally:
        if active_asst is not None:
            _stop_assistant(active_asst)


__all__ = [
    "PairParticipant",
    "PairResult",
    "PairRole",
    "run_pair",
    "run_pair_sync",
]
