"""Unit tests for pythia.interaction.loop.pair (run_pair & run_pair_sync) and example_pair."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import select
import tempfile
import threading
import time
import unittest
from unittest import mock

from pythia.interaction import (
    Environment,
    Icron,
    IcronLimits,
    Init,
    Instructions,
    InteractionConfigSnapshot,
    InteractionContext,
    Message,
    ModelSample,
    PairParticipant,
    PairResult,
    Reasoning,
    ToolCall,
    ToolOutcome,
    ToolSpec,
    Tool,
    TurnHost,
    Urgency,
    UserInteractionBoundary,
    load_interaction_save,
    run_pair,
    run_pair_sync,
)
from pythia.interaction import example_pair
from pythia.interaction._cli_save import full_log_path, public_log_path
from pythia.interaction.environment import current_cancel


class _MemHost(TurnHost):
    def __init__(self, *, stop_after_appends: int | None = None) -> None:
        self.appends = 0
        self._stop_after = stop_after_appends
        self.stopped = False

    def append(self, context, items) -> None:
        context.extend(items)
        self.appends += 1
        if self._stop_after is not None and self.appends >= self._stop_after:
            self.stopped = True

    def should_stop(self) -> bool:
        return self.stopped


class _ScriptedModel:
    def __init__(self, *samples: ModelSample, on_sample=None) -> None:
        self._samples = list(samples)
        self._on_sample = on_sample
        self.seen_contexts = []
        self.seen_tools = []

    def sample(self, context, *, tools=(), sample_params=None):
        del sample_params
        if self._on_sample is not None:
            self._on_sample(len(self.seen_contexts), context)
        self.seen_contexts.append(context.model_items())
        self.seen_tools.append(tuple(t.name for t in tools))
        if not self._samples:
            raise AssertionError("scripted model ran out of samples")
        return self._samples.pop(0)


def _icron_call(call_id: str, **payload) -> ToolCall:
    return ToolCall("icron", call_id, json.dumps(payload))


def _simple_tool(name: str, handler) -> Tool:
    return Tool(
        spec=ToolSpec(name=name, description=f"Test tool {name}.", parameters={"type": "object", "properties": {}}),
        handler=lambda _args, *, timeout_seconds=None: handler(),
    )


class PairLoopTests(unittest.TestCase):
    def test_validation_rejects_icron_without_external_supervisor_and_bad_args(self):
        icron = Icron()
        self.addCleanup(icron.close)
        host = _MemHost()
        part = PairParticipant(
            InteractionContext(),
            _ScriptedModel(),
            Environment(),
            InteractionConfigSnapshot(),
            host,
        )
        with self.assertRaisesRegex(ValueError, "external_supervisor=True"):
            run_pair(part, part, icron, incoming_text="hi")
        with self.assertRaisesRegex(ValueError, "external_supervisor=True"):
            run_pair_sync(part, part, icron, incoming_text="hi")

        sup = Icron(external_supervisor=True)
        self.addCleanup(sup.close)
        for runner in (run_pair, run_pair_sync):
            with self.assertRaisesRegex(ValueError, "max_turns"):
                runner(part, part, sup, incoming_text="hi", max_turns=0)
            with self.assertRaisesRegex(ValueError, "incoming_text"):
                runner(part, part, sup, incoming_text="   ")
        with self.assertRaisesRegex(TypeError, "steer_urgency"):
            run_pair(part, part, sup, incoming_text="hi", steer_urgency="immediate")  # type: ignore[arg-type]

    def test_ping_pong_upward_yield_isolation_and_supervisor_resume(self):
        for runner in (run_pair, run_pair_sync):
            with self.subTest(runner=runner.__name__):
                self._run_ping_pong_case(runner)

    def _run_ping_pong_case(self, runner):
        icron = Icron(external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        m_user = _ScriptedModel(
            # Round 1: user model reasons privately, sends message to assistant.
            ModelSample((
                Reasoning("private user thought", ("u-sum",), encrypted_content="u-enc"),
                Message("assistant", "Please check the build."),
            )),
            # After assistant replies, user yields upward to supervisor.
            ModelSample((
                _icron_call("y1", call="yield_('Build passed; ready for supervisor.')"),
            )),
            # Round 2 (resumed by supervisor): user sends follow-up to assistant.
            ModelSample((Message("assistant", "Now check tests."),)),
            # After second assistant reply, user yields upward again.
            ModelSample((
                _icron_call("y2", call="yield_('Tests passed too.')"),
            )),
        )
        m_asst = _ScriptedModel(
            ModelSample((
                Reasoning("private asst thought", ("a-sum",), encrypted_content="a-enc"),
                Message("assistant", "Build is green."),
            )),
            ModelSample((Message("assistant", "All 42 tests pass."),)),
        )

        ctx_u = InteractionContext((Init(model="u"), Instructions("User role.")))
        ctx_a = InteractionContext((Init(model="a"), Instructions("Assistant role.")))
        host_u, host_a = _MemHost(), _MemHost()
        user = PairParticipant(ctx_u, m_user, Environment((icron.tool(),)), InteractionConfigSnapshot(), host_u)
        asst = PairParticipant(ctx_a, m_asst, Environment(), InteractionConfigSnapshot(), host_a)
        exchanges = []
        peer_persisted_before_callback = []

        def _record_exchange(role: str, text: str) -> None:
            exchanges.append((role, text))
            peer_ctx = ctx_a if role == "user" else ctx_u
            peer_persisted_before_callback.append(any(
                isinstance(i, Message) and i.role == "user" and i.content_text == text
                for i in peer_ctx.items
            ))

        # First invocation: 1 peer exchange, then upward yield to supervisor.
        res1 = runner(
            user, asst, icron,
            incoming_text="Verify the build.",
            on_exchange=_record_exchange,
        )
        self.assertIsInstance(res1, PairResult)
        self.assertEqual(res1.source, "user")
        self.assertEqual(res1.turns, 1)
        self.assertEqual(res1.handoff.kind, "yielded")
        self.assertEqual(res1.handoff.yield_text, "Build passed; ready for supervisor.")
        self.assertEqual(exchanges, [
            ("user", "Please check the build."),
            ("assistant", "Build is green."),
        ])
        self.assertEqual(peer_persisted_before_callback, [True, True])
        # Private reasoning never crosses between contexts.
        self.assertFalse(any(isinstance(i, Reasoning) and i.encrypted_content == "u-enc" for i in ctx_a.items))
        self.assertFalse(any(isinstance(i, Reasoning) and i.encrypted_content == "a-enc" for i in ctx_u.items))

        # Supervisor resumes the exact same pair with a follow-up task.
        res2 = runner(
            user, asst, icron,
            incoming_text="Great, now verify tests too.",
            on_exchange=lambda role, text: exchanges.append((role, text)),
        )
        self.assertEqual(res2.source, "user")
        self.assertEqual(res2.turns, 1)
        self.assertEqual(res2.handoff.kind, "yielded")
        self.assertEqual(res2.handoff.yield_text, "Tests passed too.")
        self.assertEqual(exchanges[-2:], [
            ("user", "Now check tests."),
            ("assistant", "All 42 tests pass."),
        ])
        # Assistant context kept full continuity across both invocations.
        asst_user_msgs = [i.content_text for i in ctx_a.items if isinstance(i, Message) and i.role == "user"]
        self.assertEqual(asst_user_msgs, ["Please check the build.", "Now check tests."])

    def test_local_icron_job_yield_resumes_user_without_messaging_assistant(self):
        icron = Icron(limits=IcronLimits(min_delay=0.01), external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        m_user = _ScriptedModel(
            # Schedule a quick local timer and yield on it -> must NOT call assistant.
            ModelSample((
                _icron_call("s1", call="schedule('Timer check.', after=0.05)"),
                _icron_call("y1", call="yield_('Waiting for local timer.')"),
            )),
            # After local wake-up, message assistant.
            ModelSample((Message("assistant", "Timer fired; proceed."),)),
            # Then yield upward with no local job pending.
            ModelSample((_icron_call("y2", call="yield_('All finished.')"),)),
        )
        m_asst = _ScriptedModel(
            ModelSample((Message("assistant", "Proceeded."),)),
        )

        ctx_u = InteractionContext((Init(model="u"),))
        ctx_a = InteractionContext((Init(model="a"),))
        user = PairParticipant(ctx_u, m_user, Environment((icron.tool(),)), InteractionConfigSnapshot(), _MemHost())
        asst = PairParticipant(ctx_a, m_asst, Environment(), InteractionConfigSnapshot(), _MemHost())

        res = run_pair(user, asst, icron, incoming_text="Wait briefly, then tell assistant.")
        self.assertEqual((res.source, res.turns, res.handoff.kind, res.handoff.yield_text),
                         ("user", 1, "yielded", "All finished."))
        self.assertEqual(len(m_asst.seen_contexts), 1)
        self.assertTrue(any(
            isinstance(i, Message) and i.role == "user" and "Timer check." in i.content_text
            for i in ctx_u.items
        ))

    def test_max_turns_stops_cleanly_and_is_resumable_without_new_input(self):
        icron = Icron(external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        m_user = _ScriptedModel(
            ModelSample((Message("assistant", "Step 1"),)),
            ModelSample((_icron_call("y1", call="yield_('Done after resume.')"),)),
        )
        m_asst = _ScriptedModel(
            ModelSample((Message("assistant", "Done step 1"),)),
        )
        ctx_u = InteractionContext((Init(model="u"),))
        ctx_a = InteractionContext((Init(model="a"),))
        user = PairParticipant(ctx_u, m_user, Environment((icron.tool(),)), InteractionConfigSnapshot(), _MemHost())
        asst = PairParticipant(ctx_a, m_asst, Environment(), InteractionConfigSnapshot(), _MemHost())

        res1 = run_pair(user, asst, icron, incoming_text="Start", max_turns=1)
        self.assertEqual((res1.source, res1.turns, res1.handoff.kind, res1.handoff.final_text),
                         ("assistant", 1, "ended", "Done step 1"))
        # Assistant reply was already appended to user.context, so resuming needs no incoming_text.
        res2 = run_pair(user, asst, icron, incoming_text=None)
        self.assertEqual((res2.source, res2.turns, res2.handoff.kind, res2.handoff.yield_text),
                         ("user", 0, "yielded", "Done after resume."))

    def test_icron_wakes_user_during_active_assistant_runs_tools_and_steers_assistant(self):
        icron = Icron(limits=IcronLimits(min_delay=0.01), external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        asst_tool_entered = threading.Event()
        allow_asst_tool_return = threading.Event()
        events = []

        def _user_inspect():
            events.append("user_tool")
            return ToolOutcome(output="assistant still active in workspace")

        def _asst_first_tool():
            events.append("asst_tool_1_start")
            asst_tool_entered.set()
            allow_asst_tool_return.wait(timeout=5.0)
            events.append("asst_tool_1_end")
            return ToolOutcome(output="tool 1 finished")

        def _asst_skipped_tool():
            events.append("asst_tool_2_ran_unexpectedly")
            return ToolOutcome(output="should have been skipped by IMMEDIATE steer")

        def _asst_after_steer_tool():
            events.append("asst_after_steer_tool")
            return ToolOutcome(output="cleaned up after steer")

        m_user = _ScriptedModel(
            # Turn 1: schedule check-in, then message assistant.
            ModelSample((
                _icron_call("s1", call="schedule('Check on assistant progress.', after=0.04)"),
            )),
            ModelSample((
                Message("assistant", "Start the long refactor."),
            )),
            # Check-in woken by icron while assistant is active: run arbitrary local tool first!
            ModelSample((
                ToolCall("user_inspect", "u_t1", "{}"),
            )),
            # After inspecting, emit plain steer message to redirect assistant.
            ModelSample((
                Message("assistant", "Stop refactoring and run cleanup instead."),
            )),
            # After assistant finishes its steered turn, yield upward.
            ModelSample((
                _icron_call("y1", call="yield_('Steered assistant and verified completion.')"),
            )),
        )
        m_asst = _ScriptedModel(
            # Sample 1: emit 2 tool calls; tool 1 blocks until user's steer is pushed,
            # so tool 2 is skipped by Urgency.IMMEDIATE and steer enters before sample 2.
            ModelSample((
                ToolCall("asst_tool_1", "a_t1", "{}"),
                ToolCall("asst_tool_2", "a_t2", "{}"),
            )),
            # Sample 2 (after receiving Steer): assistant executes arbitrary follow-up tool call!
            ModelSample((
                ToolCall("asst_after_steer", "a_t3", "{}"),
            )),
            # Sample 3: assistant finishes the same turn cleanly.
            ModelSample((
                Message("assistant", "Ran cleanup as requested."),
            )),
        )

        ctx_u = InteractionContext((Init(model="u"),))
        ctx_a = InteractionContext((Init(model="a"),))
        user = PairParticipant(
            ctx_u, m_user,
            Environment((icron.tool(), _simple_tool("user_inspect", _user_inspect))),
            InteractionConfigSnapshot(), _MemHost(),
        )
        asst = PairParticipant(
            ctx_a, m_asst,
            Environment((
                _simple_tool("asst_tool_1", _asst_first_tool),
                _simple_tool("asst_tool_2", _asst_skipped_tool),
                _simple_tool("asst_after_steer", _asst_after_steer_tool),
            )),
            InteractionConfigSnapshot(), _MemHost(),
        )
        exchanges = []

        def _on_exchange(role: str, text: str) -> None:
            exchanges.append((role, text))
            if role == "user" and text == "Stop refactoring and run cleanup instead.":
                # Unblock assistant's first tool call once the steer has been queued.
                allow_asst_tool_return.set()

        res = run_pair(
            user, asst, icron,
            incoming_text="Have assistant refactor and monitor it.",
            steer_urgency=Urgency.IMMEDIATE,
            on_exchange=_on_exchange,
        )
        self.assertTrue(asst_tool_entered.is_set())
        self.assertEqual((res.source, res.turns, res.handoff.kind, res.handoff.yield_text),
                         ("user", 1, "yielded", "Steered assistant and verified completion."))
        self.assertEqual(exchanges, [
            ("user", "Start the long refactor."),
            ("user", "Stop refactoring and run cleanup instead."),
            ("assistant", "Ran cleanup as requested."),
        ])
        # User tool ran during active assistant turn; tool 2 was skipped; assistant ran a tool after the steer.
        self.assertEqual(events, [
            "asst_tool_1_start",
            "user_tool",
            "asst_tool_1_end",
            "asst_after_steer_tool",
        ])
        # Wake-up landed in user.context (never assistant.context).
        self.assertTrue(any(
            isinstance(i, Message) and i.role == "user" and "Check on assistant progress." in i.content_text
            for i in ctx_u.items
        ))
        self.assertFalse(any(
            isinstance(i, Message) and "Check on assistant progress." in i.content_text
            for i in ctx_a.items
        ))
        # Steer entered assistant's active turn without adding a second UserInteractionBoundary.
        boundaries = [i for i in ctx_a.items if isinstance(i, UserInteractionBoundary)]
        self.assertEqual(len(boundaries), 1)
        asst_user_msgs = [i.content_text for i in ctx_a.items if isinstance(i, Message) and i.role == "user"]
        self.assertEqual(asst_user_msgs, [
            "Start the long refactor.",
            "Stop refactoring and run cleanup instead.",
        ])

    def test_user_checkin_yield_with_local_job_lets_assistant_continue_undisturbed(self):
        icron = Icron(limits=IcronLimits(min_delay=0.01, min_every=0.05), external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        release_asst = threading.Event()

        def _user_check():
            # Once user inspects during check-in, let assistant finish right after user yields.
            threading.Timer(0.03, release_asst.set).start()
            return ToolOutcome(output="assistant looks healthy")

        def _asst_work():
            release_asst.wait(timeout=5.0)
            return ToolOutcome(output="work finished")

        m_user = _ScriptedModel(
            ModelSample((
                _icron_call("s1", call="schedule('Periodic check.', after=0.03, every=0.5)"),
            )),
            ModelSample((Message("assistant", "Run long job."),)),
            # Check-in while assistant runs: inspect, then yield keeping repeating job -> assistant continues.
            ModelSample((ToolCall("user_check", "u_c1", "{}"),)),
            ModelSample((_icron_call("y1", call="yield_('Assistant healthy; keep waiting.')"),)),
            # After assistant finishes normally, cancel repeating job and yield upward.
            ModelSample((
                _icron_call("c1", code="for j in icron.jobs(): icron.cancel(j.job_id)"),
                _icron_call("y2", call="yield_('Long job verified.')"),
            )),
        )
        m_asst = _ScriptedModel(
            ModelSample((ToolCall("asst_work", "a_w1", "{}"),)),
            ModelSample((Message("assistant", "Long job done."),)),
        )

        ctx_u = InteractionContext((Init(model="u"),))
        ctx_a = InteractionContext((Init(model="a"),))
        user = PairParticipant(
            ctx_u, m_user,
            Environment((icron.tool(), _simple_tool("user_check", _user_check))),
            InteractionConfigSnapshot(), _MemHost(),
        )
        asst = PairParticipant(
            ctx_a, m_asst,
            Environment((_simple_tool("asst_work", _asst_work),)),
            InteractionConfigSnapshot(), _MemHost(),
        )

        res = run_pair(user, asst, icron, incoming_text="Start and monitor long job.")
        self.assertEqual((res.source, res.turns, res.handoff.kind, res.handoff.yield_text),
                         ("user", 1, "yielded", "Long job verified."))
        # Assistant never received any steer; only the original prompt.
        asst_user_msgs = [i.content_text for i in ctx_a.items if isinstance(i, Message) and i.role == "user"]
        self.assertEqual(asst_user_msgs, ["Run long job."])

    def test_user_checkin_upward_yield_stops_active_assistant_cleanly(self):
        icron = Icron(limits=IcronLimits(min_delay=0.01), external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        cancelled_seen = threading.Event()

        def _stuck_tool():
            token = current_cancel()
            assert token is not None
            ready, _, _ = select.select([token.fileno()], [], [], 5.0)
            if ready or token.cancelled:
                cancelled_seen.set()
                return ToolOutcome(output="cancelled by pair stop", success=False)
            return ToolOutcome(output="timed out waiting for cancel", success=False)

        m_user = _ScriptedModel(
            ModelSample((_icron_call("s1", call="schedule('Abort if still stuck.', after=0.03)"),)),
            ModelSample((Message("assistant", "Run stuck command."),)),
            # Check-in wakes with no remaining local jobs -> upward yield stops assistant!
            ModelSample((_icron_call("y1", call="yield_('Aborted stuck assistant.')"),)),
        )
        m_asst = _ScriptedModel(
            ModelSample((ToolCall("stuck_tool", "a_s1", "{}"),)),
        )

        ctx_u = InteractionContext((Init(model="u"),))
        ctx_a = InteractionContext((Init(model="a"),))
        user = PairParticipant(ctx_u, m_user, Environment((icron.tool(),)), InteractionConfigSnapshot(), _MemHost())
        asst = PairParticipant(ctx_a, m_asst, Environment((_simple_tool("stuck_tool", _stuck_tool),)), InteractionConfigSnapshot(), _MemHost())

        res = run_pair(user, asst, icron, incoming_text="Monitor stuck command.")
        self.assertTrue(cancelled_seen.is_set())
        self.assertEqual((res.source, res.turns, res.handoff.kind, res.handoff.yield_text),
                         ("user", 0, "yielded", "Aborted stuck assistant."))

    def test_preempt_urgency_cancels_in_flight_assistant_tool_and_delivers_steer(self):
        icron = Icron(limits=IcronLimits(min_delay=0.01), external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        cancelled_seen = threading.Event()

        def _slow_tool():
            token = current_cancel()
            assert token is not None
            ready, _, _ = select.select([token.fileno()], [], [], 5.0)
            if ready or token.cancelled:
                cancelled_seen.set()
                return ToolOutcome(output="command cancelled", success=False)
            return ToolOutcome(output="finished without cancel")

        m_user = _ScriptedModel(
            ModelSample((_icron_call("s1", call="schedule('Preempt slow command.', after=0.03)"),)),
            ModelSample((Message("assistant", "Run slow command."),)),
            ModelSample((Message("assistant", "Cancel that slow command and summarize instead."),)),
            ModelSample((_icron_call("y1", call="yield_('Preempted and got summary.')"),)),
        )
        m_asst = _ScriptedModel(
            ModelSample((ToolCall("slow_tool", "a_slow", "{}"),)),
            ModelSample((Message("assistant", "Cancelled command; here is the summary."),)),
        )

        ctx_u = InteractionContext((Init(model="u"),))
        ctx_a = InteractionContext((Init(model="a"),))
        user = PairParticipant(ctx_u, m_user, Environment((icron.tool(),)), InteractionConfigSnapshot(), _MemHost())
        asst = PairParticipant(ctx_a, m_asst, Environment((_simple_tool("slow_tool", _slow_tool),)), InteractionConfigSnapshot(), _MemHost())

        res = run_pair(
            user, asst, icron,
            incoming_text="Run and preempt if slow.",
            steer_urgency=Urgency.PREEMPT,
        )
        self.assertTrue(cancelled_seen.is_set())
        self.assertEqual((res.source, res.turns, res.handoff.kind, res.handoff.yield_text),
                         ("user", 1, "yielded", "Preempted and got summary."))

    def test_queued_urgency_lets_assistant_finish_tool_batch_before_steer(self):
        icron = Icron(limits=IcronLimits(min_delay=0.01), external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        allow_tool_1_finish = threading.Event()
        events = []

        def _tool_1():
            events.append("tool_1_start")
            allow_tool_1_finish.wait(timeout=5.0)
            events.append("tool_1_end")
            return ToolOutcome(output="t1 ok")

        def _tool_2():
            events.append("tool_2_ran")
            return ToolOutcome(output="t2 ok")

        m_user = _ScriptedModel(
            ModelSample((_icron_call("s1", call="schedule('Queue steer.', after=0.03)"),)),
            ModelSample((Message("assistant", "Run batch."),)),
            ModelSample((Message("assistant", "After batch, report totals."),)),
            ModelSample((_icron_call("y1", call="yield_('Queued steer verified.')"),)),
        )
        m_asst = _ScriptedModel(
            ModelSample((
                ToolCall("tool_1", "c1", "{}"),
                ToolCall("tool_2", "c2", "{}"),
            )),
            ModelSample((Message("assistant", "Both tools ran; totals reported."),)),
        )
        ctx_u = InteractionContext((Init(model="u"),))
        ctx_a = InteractionContext((Init(model="a"),))
        user = PairParticipant(ctx_u, m_user, Environment((icron.tool(),)), InteractionConfigSnapshot(), _MemHost())
        asst = PairParticipant(
            ctx_a, m_asst,
            Environment((
                _simple_tool("tool_1", _tool_1),
                _simple_tool("tool_2", _tool_2),
            )),
            InteractionConfigSnapshot(), _MemHost(),
        )

        def _on_exchange(role: str, text: str) -> None:
            if role == "user" and text == "After batch, report totals.":
                allow_tool_1_finish.set()

        res = run_pair(
            user, asst, icron,
            incoming_text="Run batch with queued steer.",
            steer_urgency=Urgency.QUEUED,
            on_exchange=_on_exchange,
        )
        self.assertEqual((res.source, res.turns, res.handoff.kind, res.handoff.yield_text),
                         ("user", 1, "yielded", "Queued steer verified."))
        # Under QUEUED urgency, tool_2 in the batch still ran before the steer entered.
        self.assertEqual(events, ["tool_1_start", "tool_1_end", "tool_2_ran"])
        asst_user_msgs = [i.content_text for i in ctx_a.items if isinstance(i, Message) and i.role == "user"]
        self.assertEqual(asst_user_msgs, ["Run batch.", "After batch, report totals."])

    def test_max_turns_on_run_pair_sync(self):
        icron = Icron(external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)
        m_user = _ScriptedModel(
            ModelSample((Message("assistant", "Step 1"),)),
            ModelSample((_icron_call("y1", call="yield_('Done sync resume.')"),)),
        )
        m_asst = _ScriptedModel(ModelSample((Message("assistant", "Done 1"),)))
        user = PairParticipant(InteractionContext((Init(model="u"),)), m_user, Environment((icron.tool(),)), InteractionConfigSnapshot(), _MemHost())
        asst = PairParticipant(InteractionContext((Init(model="a"),)), m_asst, Environment(), InteractionConfigSnapshot(), _MemHost())
        res1 = run_pair_sync(user, asst, icron, incoming_text="Go", max_turns=1)
        self.assertEqual((res1.source, res1.turns, res1.handoff.kind), ("assistant", 1, "ended"))
        res2 = run_pair_sync(user, asst, icron, incoming_text=None)
        self.assertEqual((res2.source, res2.turns, res2.handoff.kind, res2.handoff.yield_text),
                         ("user", 0, "yielded", "Done sync resume."))

    def test_assistant_finishing_during_user_checkin_steers_reply_into_user(self):
        icron = Icron(limits=IcronLimits(min_delay=0.01), external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        user_in_checkin_tool = threading.Event()
        asst_can_finish = threading.Event()
        asst_done_steered = threading.Event()

        def _user_checkin_tool():
            user_in_checkin_tool.set()
            asst_can_finish.set()
            # Give assistant worker a moment to finish and push its reply as a steer into user!
            asst_done_steered.wait(timeout=2.0)
            return ToolOutcome(output="checkin inspection done")

        def _asst_tool():
            asst_can_finish.wait(timeout=5.0)
            return ToolOutcome(output="assistant work done")

        m_user = _ScriptedModel(
            ModelSample((_icron_call("s1", call="schedule('Quick check.', after=0.03)"),)),
            ModelSample((Message("assistant", "Do the task."),)),
            # Check-in wakes while assistant is active; runs tool while assistant finishes.
            ModelSample((ToolCall("user_checkin_tool", "u_chk", "{}"),)),
            # Next sample in the SAME check-in turn already sees assistant's finished reply!
            ModelSample((_icron_call("y1", call="yield_('Saw finished assistant reply inside check-in.')"),)),
        )
        m_asst = _ScriptedModel(
            ModelSample((ToolCall("asst_tool", "a_t", "{}"),)),
            ModelSample((Message("assistant", "Task already completed!"),)),
        )

        ctx_u = InteractionContext((Init(model="u"),))
        ctx_a = InteractionContext((Init(model="a"),))
        user = PairParticipant(
            ctx_u, m_user,
            Environment((icron.tool(), _simple_tool("user_checkin_tool", _user_checkin_tool))),
            InteractionConfigSnapshot(), _MemHost(),
        )
        asst = PairParticipant(
            ctx_a, m_asst,
            Environment((_simple_tool("asst_tool", _asst_tool),)),
            InteractionConfigSnapshot(), _MemHost(),
        )
        exchanges = []
        persisted_before_cb = []

        def _on_exchange(role: str, text: str) -> None:
            exchanges.append((role, text))
            if role == "assistant":
                persisted_before_cb.append(any(
                    isinstance(i, Message) and i.role == "user" and i.content_text == text
                    for i in ctx_u.items
                ))

        # Signal asst_done_steered once assistant has finished its final sample.
        orig_sample = m_asst.sample
        def _wrapped_asst_sample(*args, **kwargs):
            out = orig_sample(*args, **kwargs)
            if out.last_assistant_text == "Task already completed!":
                threading.Timer(0.02, asst_done_steered.set).start()
            return out
        m_asst.sample = _wrapped_asst_sample  # type: ignore[method-assign]

        res = run_pair(user, asst, icron, incoming_text="Start task.", on_exchange=_on_exchange)
        self.assertTrue(user_in_checkin_tool.is_set())
        self.assertEqual((res.source, res.turns, res.handoff.kind, res.handoff.yield_text),
                         ("user", 1, "yielded", "Saw finished assistant reply inside check-in."))
        self.assertEqual(exchanges, [
            ("user", "Do the task."),
            ("assistant", "Task already completed!"),
        ])
        self.assertEqual(persisted_before_cb, [True])
        # Sample 3 of user (index 3) saw "Task already completed!" inside the same check-in turn.
        last_seen_user_msgs = [
            i.content_text for i in m_user.seen_contexts[-1]
            if isinstance(i, Message) and i.role == "user"
        ]
        self.assertIn("Task already completed!", last_seen_user_msgs)

    def test_run_pair_sync_does_not_wake_user_during_active_assistant(self):
        icron = Icron(limits=IcronLimits(min_delay=0.01), external_supervisor=True)
        self.addCleanup(icron.close)
        icron.start(lambda: None)

        events = []

        def _asst_slow_tool():
            events.append("asst_start")
            time.sleep(0.08)
            events.append("asst_end")
            return ToolOutcome(output="done")

        m_user = _ScriptedModel(
            ModelSample((_icron_call("s1", call="schedule('Fires while assistant runs.', after=0.02)"),)),
            ModelSample((Message("assistant", "Run synchronously."),)),
            ModelSample((_icron_call("y1", call="yield_('Done sync.')"),)),
            # Queued wake-up from the earlier job is delivered only after user yields.
            ModelSample((_icron_call("y2", call="yield_('Done after delayed wake.')"),)),
            on_sample=lambda idx, _ctx: events.append(f"user_sample_{idx}"),
        )
        m_asst = _ScriptedModel(
            ModelSample((ToolCall("asst_slow", "a1", "{}"),)),
            ModelSample((Message("assistant", "Sync reply."),)),
        )
        ctx_u = InteractionContext((Init(model="u"),))
        ctx_a = InteractionContext((Init(model="a"),))
        user = PairParticipant(ctx_u, m_user, Environment((icron.tool(),)), InteractionConfigSnapshot(), _MemHost())
        asst = PairParticipant(ctx_a, m_asst, Environment((_simple_tool("asst_slow", _asst_slow_tool),)), InteractionConfigSnapshot(), _MemHost())

        res = run_pair_sync(user, asst, icron, incoming_text="Start sync.")
        self.assertEqual((res.source, res.turns, res.handoff.kind, res.handoff.yield_text),
                         ("user", 1, "yielded", "Done after delayed wake."))
        # User never ran while assistant was active; delayed wake arrived only afterward.
        self.assertEqual(
            events,
            ["user_sample_0", "user_sample_1", "asst_start", "asst_end", "user_sample_2", "user_sample_3"],
        )

    def test_example_pair_cli_runs_and_writes_cli_saves(self):
        m_user = _ScriptedModel(
            ModelSample((Message("assistant", "Check workspace."),)),
            ModelSample((_icron_call("y1", call="yield_('Verified.')"),)),
        )
        m_asst = _ScriptedModel(
            ModelSample((Message("assistant", "Workspace looks clean."),)),
        )
        models = [m_user, m_asst]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            save_dir = root / "saves"
            stdout = io.StringIO()
            with mock.patch.object(example_pair, "model_from_binding", side_effect=lambda *_a, **_kw: models.pop(0)), \
                    contextlib.redirect_stdout(stdout):
                rc = example_pair.main([
                    "--user-model", "gpt-6.3-astra-medium",
                    "--assistant-model", "gpt-6.3-astra-high",
                    "--cwd", str(root),
                    "--save-dir", str(save_dir),
                    "Inspect this workspace.",
                ])
            self.assertEqual(rc, 0)
            out = stdout.getvalue()
            self.assertIn("[user]\nCheck workspace.", out)
            self.assertIn("[assistant]\nWorkspace looks clean.", out)
            self.assertIn("[pair] source=user kind=yielded turns=1: Verified.", out)
            # User has default tools + icron; assistant has strictly the 4 codex-classic tools.
            self.assertEqual(
                m_user.seen_tools[0],
                ("exec_command", "write_stdin", "update_plan", "apply_patch", "icron"),
            )
            self.assertEqual(
                m_asst.seen_tools[0],
                ("exec_command", "write_stdin", "update_plan", "apply_patch"),
            )
            # Both CLI saves (public + private) exist and load cleanly.
            for name in ("user", "assistant"):
                prefix = save_dir / name
                self.assertTrue(public_log_path(prefix).is_file())
                self.assertTrue(full_log_path(prefix).is_file())
                loaded = load_interaction_save(full_log_path(prefix))
                self.assertGreater(len(loaded.items), 0)

    def test_example_pair_cli_sync_flag(self):
        m_user = _ScriptedModel(
            ModelSample((Message("assistant", "Ping."),)),
            ModelSample((_icron_call("y1", call="yield_('Sync ok.')"),)),
        )
        m_asst = _ScriptedModel(
            ModelSample((Message("assistant", "Pong."),)),
        )
        models = [m_user, m_asst]

        with tempfile.TemporaryDirectory() as td:
            stdout = io.StringIO()
            with mock.patch.object(example_pair, "model_from_binding", side_effect=lambda *_a, **_kw: models.pop(0)), \
                    contextlib.redirect_stdout(stdout):
                rc = example_pair.main([
                    "--user-model", "gpt-6.1-sol",
                    "--assistant-model", "gpt-6-luna",
                    "--cwd", td,
                    "--sync",
                    "Ping assistant.",
                ])
            self.assertEqual(rc, 0)
            self.assertIn("[pair] source=user kind=yielded turns=1: Sync ok.", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
