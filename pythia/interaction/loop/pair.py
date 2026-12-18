"""Two-model pair loop: a ``user`` context (with ``icron``) driving an ``assistant`` context.

Both contexts own their own :class:`InteractionContext`, :class:`Model`,
:class:`Environment`, :class:`TurnHost`, and compaction state. Normal
``end_turn`` replies from the user-side context are bridged as
:class:`UserInteraction` inputs to the assistant-side context, and the
assistant's ``end_turn`` replies are bridged back to the user-side context.

When the user-side context calls ``icron.yield_(note)`` with no pending local
``icron`` job (requiring ``Icron(external_supervisor=True)``), the pair yields
upward to its caller/supervisor as a standard :class:`Yield`, and may be
resumed later by calling :func:`run_pair` again on the same participants.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Literal, Optional

from ..context import InteractionContext
from ..environment import Environment
from ..items import Message
from ..model import Model, SampleParams
from ..runtime_config import InteractionConfigSnapshot
from ..user import UserInteraction
from .icron import Icron, Wakeup
from .kernel import STOPPED, TurnHost, run_turn
from .supervision import Yield, turn_yield


PairRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class PairParticipant:
    """One side of a two-model interaction pair."""

    context: InteractionContext
    model: Model
    environment: Environment
    config: InteractionConfigSnapshot
    host: TurnHost
    sample_params: Optional[SampleParams] = None


@dataclass(frozen=True)
class PairResult:
    """How a :func:`run_pair` invocation paused or ended."""

    handoff: Yield
    source: PairRole
    turns: int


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


def run_pair(
    user: PairParticipant,
    assistant: PairParticipant,
    icron: Icron,
    *,
    incoming_text: Optional[str] = None,
    max_turns: Optional[int] = None,
    wait_for_wake: Optional[Callable[[], Optional[Wakeup]]] = None,
    on_exchange: Optional[Callable[[PairRole, str], None]] = None,
) -> PairResult:
    """Drive a ``(user, assistant)`` pair until ``user`` yields upward, stops, or hits ``max_turns``.

    - ``incoming_text`` (if given) is appended to ``user.context`` as a
      :class:`UserInteraction` before the first turn; omit it to continue from
      an already-seeded ``user.context``.
    - A normal ``user`` ``end_turn`` bridges ``final_text`` into ``assistant``,
      runs one ``assistant`` turn, and bridges ``assistant``'s ``final_text``
      back into ``user``.
    - A ``user`` ``icron.yield_(note)`` with a pending local ``icron`` job
      waits for that wake-up and resumes ``user`` without messaging
      ``assistant``. With no local job pending, :func:`run_pair` returns a
      ``yielded`` :class:`PairResult` upward so an outer supervisor can inspect,
      stop, or later resume the pair.
    """
    if not isinstance(user, PairParticipant):
        raise TypeError("user must be a PairParticipant.")
    if not isinstance(assistant, PairParticipant):
        raise TypeError("assistant must be a PairParticipant.")
    if not isinstance(icron, Icron):
        raise TypeError("icron must be an Icron instance.")
    if not icron.external_supervisor:
        raise ValueError("run_pair requires Icron(external_supervisor=True).")
    if max_turns is not None and (
        isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns <= 0
    ):
        raise ValueError("max_turns must be a positive integer or None.")
    if incoming_text is not None:
        if not isinstance(incoming_text, str) or not incoming_text.strip():
            raise ValueError("incoming_text must be a non-empty string or None.")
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
            if on_exchange is not None:
                on_exchange("user", u_turn.final_text)
            assistant.host.append(
                assistant.context,
                UserInteraction((Message("user", u_turn.final_text),)).context_items(),
            )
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
            if on_exchange is not None:
                on_exchange("assistant", a_turn.final_text)
            job_text = a_turn.final_text
            user.host.append(
                user.context,
                UserInteraction((Message("user", job_text),)).context_items(),
            )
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


__all__ = [
    "PairParticipant",
    "PairResult",
    "PairRole",
    "run_pair",
]
