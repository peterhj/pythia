"""Unit tests for pythia.interaction.loop.pair and pythia.interaction.example_pair."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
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
    TurnHost,
    load_interaction_save,
    run_pair,
)
from pythia.interaction import example_pair
from pythia.interaction._cli_save import full_log_path, public_log_path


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
    def __init__(self, *samples: ModelSample) -> None:
        self._samples = list(samples)
        self.seen_contexts = []
        self.seen_tools = []

    def sample(self, context, *, tools=(), sample_params=None):
        del sample_params
        self.seen_contexts.append(context.model_items())
        self.seen_tools.append(tuple(t.name for t in tools))
        if not self._samples:
            raise AssertionError("scripted model ran out of samples")
        return self._samples.pop(0)


def _icron_call(call_id: str, **payload) -> ToolCall:
    return ToolCall("icron", call_id, json.dumps(payload))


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

        sup = Icron(external_supervisor=True)
        self.addCleanup(sup.close)
        with self.assertRaisesRegex(ValueError, "max_turns"):
            run_pair(part, part, sup, incoming_text="hi", max_turns=0)
        with self.assertRaisesRegex(ValueError, "incoming_text"):
            run_pair(part, part, sup, incoming_text="   ")

    def test_ping_pong_upward_yield_isolation_and_supervisor_resume(self):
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
        res1 = run_pair(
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
        res2 = run_pair(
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


if __name__ == "__main__":
    unittest.main()
