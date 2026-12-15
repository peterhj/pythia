"""Unit tests for per-item timestamps across items, save/public log, compaction, context, and adapters."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
from typing import Optional
import unittest

from pythia.interaction import chat_completions, gemini_interactions, messages, responses
from pythia.interaction.compaction import CompactionLog
from pythia.interaction.context import InteractionContext
from pythia.interaction.environment import Environment, Tool, ToolOutcome, ToolSpec
from pythia.interaction.items import (
    INTERACTION_ITEM_TYPES,
    CompactionMetadata,
    ContextPrefix,
    Init,
    Instructions,
    Message,
    ModelFailure,
    ModelSampleBoundary,
    ModelToolCall,
    ModelToolResult,
    OpaqueCompaction,
    Reasoning,
    SampleMetadata,
    ToolCall,
    ToolResult,
    Tools,
    TurnSummary,
    UserInteractionBoundary,
    UserToolCall,
    UserToolResult,
    utc_now_timestamp,
)
from pythia.interaction.loop import TurnHost, run_turn
from pythia.interaction.model import ModelSample
from pythia.interaction.runtime_config import InteractionConfig
from pythia.interaction.save import (
    SaveError,
    interaction_item_from_dict,
    interaction_item_to_dict,
    load_interaction_save,
    public_log_line,
    public_log_lines,
    resume_interaction_save,
    save_interaction_save,
)
from pythia.interaction.tokens import TokenRecord
from pythia.interaction.usage import TokenUsage

_TS1 = "2026-12-15T14:20:05.123456Z"
_TS2 = "2026-12-15T14:20:09.654321Z"
_TS3 = "2026-12-15T14:20:11.000001Z"


def _sample_all_19_items(ts: Optional[str] = None) -> list:
    usage = TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=4)
    tok = TokenRecord(prefix_offset=4, prefix_token_ids=(1, 2), sample_token_ids=(3, 4))
    spec = ToolSpec("echo", "echo text", {"type": "object", "properties": {}})
    items = [
        Init(prefix_id="ctx_test", model="test-model"),
        Instructions("Be concise."),
        Tools((spec,)),
        Message("user", "hello"),
        Reasoning("thinking", summary=("sum",)),
        ToolCall("echo", "c1", "{}"),
        ToolResult("c1", "ok", True),
        ModelToolCall("google_search", "m1", '{"q":"x"}', api="gemini-interactions", payload_json='{"k":"v"}'),
        ModelToolResult("m1", "res", True, name="google_search", api="gemini-interactions", payload_json='{"r":1}'),
        UserToolCall(ToolCall("echo", "u1", "{}")),
        UserToolResult(ToolResult("u1", "ok", True)),
        ModelSampleBoundary(),
        SampleMetadata(usage=usage, elapsed_seconds=1.25, tokens=tok),
        CompactionMetadata(usage=usage, protocol="coldstart", elapsed_seconds=0.1, request_attempts=0),
        ModelFailure(category="transport", message="timeout", elapsed_seconds=0.5),
        TurnSummary(input_tokens_sum=10, output_tokens_sum=5, sample_count=1, elapsed_seconds=2.0),
        UserInteractionBoundary(),
        OpaqueCompaction(payload="enc", protocol="responses"),
        ContextPrefix((Message("user", "condensed"),)),
    ]
    assert {type(it) for it in items} == set(INTERACTION_ITEM_TYPES)
    return [replace(it, timestamp=ts) if ts is not None else it for it in items]


class ItemTimestampTests(unittest.TestCase):
    def test_all_19_items_validation_equality_hash_repr_and_last_key_encoding(self) -> None:
        untimed = _sample_all_19_items(None)
        timed = _sample_all_19_items(_TS1)
        self.assertEqual(len(timed), 19)
        now_s = utc_now_timestamp()
        self.assertEqual(len(now_s), 27)
        self.assertTrue(now_s.endswith("Z"))

        for u, t in zip(untimed, timed):
            self.assertIsNone(u.timestamp)
            self.assertEqual(t.timestamp, _TS1)
            # Equality, hashing, and repr ignore timestamp.
            self.assertEqual(u, t)
            if not isinstance(u, Tools):
                self.assertEqual(hash(u), hash(t))
            self.assertEqual(repr(u), repr(t))
            self.assertNotIn(_TS1, repr(t))

            # Top-level dict writes "timestamp" LAST; untimed omits it.
            du = interaction_item_to_dict(u)
            dt = interaction_item_to_dict(t)
            self.assertNotIn("timestamp", du)
            self.assertEqual(list(dt.keys())[-1], "timestamp")
            self.assertEqual(dt["timestamp"], _TS1)

            # Round-trip decode preserves exact timestamp (and None when untimed).
            rt_u = interaction_item_from_dict(du)
            rt_t = interaction_item_from_dict(dt)
            self.assertIsNone(rt_u.timestamp)
            self.assertEqual(rt_t.timestamp, _TS1)
            self.assertEqual(rt_u, rt_t)

        # Nested items never carry timestamps even if their in-memory dataclass does.
        utc_item = UserToolCall(ToolCall("echo", "u1", "{}", timestamp=_TS2), timestamp=_TS1)
        utr_item = UserToolResult(ToolResult("u1", "ok", True, timestamp=_TS2), timestamp=_TS1)
        cp_item = ContextPrefix((Message("user", "x", timestamp=_TS2),), timestamp=_TS1)
        self.assertNotIn("timestamp", interaction_item_to_dict(utc_item)["call"])
        self.assertNotIn("timestamp", interaction_item_to_dict(utr_item)["result"])
        self.assertNotIn("timestamp", interaction_item_to_dict(cp_item)["prefix_items"][0])
        self.assertEqual(interaction_item_to_dict(cp_item)["timestamp"], _TS1)

        # Invalid timestamps rejected on construction and decode.
        for bad in ("2026-12-15T14:20:05Z", "2026-02-30T14:20:05.000000Z", "2026-12-15T14:20:05.123456+00:00", "not-a-ts"):
            with self.assertRaises(ValueError):
                Message("user", "hi", timestamp=bad)
            with self.assertRaises(SaveError):
                interaction_item_from_dict({"type": "message", "role": "user", "content": "hi", "timestamp": bad})
        for bad_type in (12345, True, ["ts"]):
            with self.assertRaises(TypeError):
                Message("user", "hi", timestamp=bad_type)  # type: ignore[arg-type]
            with self.assertRaises(SaveError):
                interaction_item_from_dict({"type": "message", "role": "user", "content": "hi", "timestamp": bad_type})

    def test_public_log_parity_and_compaction_check_with_timestamps(self) -> None:
        timed = _sample_all_19_items(_TS1)
        raw_lines = b"".join(
            (json.dumps(interaction_item_to_dict(it), ensure_ascii=False) + "\n").encode("utf-8")
            for it in timed
        )
        for reasoning_mode in ("nil", "assistant"):
            from_bytes = public_log_lines(raw_lines, reasoning_mode, thinking=True)
            from_items = [public_log_line(it, reasoning_mode, thinking=True) for it in timed]
            self.assertEqual(from_bytes, from_items)

        # Verify SampleMetadata(tokens=...) and ModelToolCall(payload=...) keep timestamp when redacted in public log.
        usage = TokenUsage(input_tokens=5, output_tokens=2, total_tokens=7, cached_input_tokens=0)
        sm = SampleMetadata(
            usage=usage,
            tokens=TokenRecord(prefix_offset=0, prefix_token_ids=(0,), sample_token_ids=(1, 2)),
            timestamp=_TS1,
        )
        sm_pub = json.loads(public_log_line(sm).decode("utf-8"))
        self.assertNotIn("tokens", sm_pub)
        self.assertEqual(sm_pub["timestamp"], _TS1)
        self.assertEqual(list(sm_pub.keys())[-1], "timestamp")

        # CompactionLog.check accepts timed vs untimed equivalence seamlessly.
        with tempfile.TemporaryDirectory(prefix="pythia_ts_comp_") as td:
            p = Path(td) / "sess.jsonl"
            untimed_ctx = InteractionContext((Init("c1"), Message("user", "hi"), UserInteractionBoundary()))
            save_interaction_save(p, untimed_ctx)
            timed_ctx = InteractionContext(
                (
                    Init("c1", timestamp=_TS1),
                    Message("user", "hi", timestamp=_TS2),
                    UserInteractionBoundary(timestamp=_TS2),
                )
            )
            CompactionLog(path=p, cwd=Path(td)).check(timed_ctx)

    def test_context_stamping_preserves_loaded_untimed_and_stamps_live_turn(self) -> None:
        ticks = iter(
            [
                "2026-12-15T14:00:00.000000Z",
                "2026-12-15T14:00:05.000000Z",
                "2026-12-15T14:00:07.000000Z",
                "2026-12-15T14:00:10.000000Z",
                "2026-12-15T14:00:14.000000Z",
                "2026-12-15T14:00:14.100000Z",
            ]
        )
        clock = lambda: next(ticks)

        with tempfile.TemporaryDirectory(prefix="pythia_ts_ctx_") as td:
            save_p = Path(td) / "legacy.jsonl"
            # Untimed legacy save loaded via resume_interaction_save keeps timestamp=None.
            save_interaction_save(save_p, InteractionContext((Init("c1"), Message("user", "old"))))
            resumed = resume_interaction_save(save_p)
            self.assertIsNone(resumed.context[0].timestamp)
            self.assertIsNone(resumed.context[1].timestamp)

            # Live turn via InteractionContext(clock=...) stamps user msg, sample batch, each tool result, summary.
            ctx = InteractionContext(clock=clock)
            ctx.extend((Init("live"), Message("user", "run two tools"), UserInteractionBoundary()))
            self.assertEqual(ctx[0].timestamp, "2026-12-15T14:00:00.000000Z")
            self.assertEqual(ctx[1].timestamp, ctx[2].timestamp)

            class _TwoToolModel:
                name = "fake"

                def __init__(self) -> None:
                    self._step = 0

                def sample(self, context, *, tools=(), sample_params=None) -> ModelSample:
                    del context, tools, sample_params
                    self._step += 1
                    if self._step == 1:
                        return ModelSample(
                            items=(
                                Reasoning("plan"),
                                ToolCall("t", "id1", '{"x":1}'),
                                ToolCall("t", "id2", '{"x":2}'),
                            ),
                            stop_reason="tool_use",
                            usage=TokenUsage(input_tokens=5, output_tokens=3, total_tokens=8),
                            elapsed_seconds=5.0,
                        )
                    return ModelSample(
                        items=(Message("assistant", "done"),),
                        stop_reason="end_turn",
                        usage=TokenUsage(input_tokens=10, output_tokens=2, total_tokens=12),
                        elapsed_seconds=4.0,
                    )

            env = Environment(
                tools=(
                    Tool(
                        spec=ToolSpec("t", "tool", {"type": "object", "properties": {}}),
                        handler=lambda args, *, timeout_seconds=None: ToolOutcome(f"ok:{args.get('x')}", True),
                    ),
                )
            )
            class _Host(TurnHost):
                def append(self, context, items) -> None:
                    context.extend(items)

            res = run_turn(ctx, _TwoToolModel(), env, InteractionConfig().snapshot(), _Host())
            self.assertEqual(res.kind, "ended")

            # Sample 1 items (Reasoning, ToolCall id1, ToolCall id2, SampleMetadata, ModelSampleBoundary) share ts 14:00:05.
            sample1_ts = [it.timestamp for it in ctx.items[3:8]]
            self.assertEqual(sample1_ts, ["2026-12-15T14:00:05.000000Z"] * 5)
            # Each ToolResult gets its own individual timestamp (14:00:07, 14:00:10).
            self.assertEqual(ctx.items[8].timestamp, "2026-12-15T14:00:07.000000Z")
            self.assertEqual(ctx.items[9].timestamp, "2026-12-15T14:00:10.000000Z")
            # Final sample (Message, SampleMetadata, ModelSampleBoundary) shares 14:00:14; TurnSummary gets 14:00:14.1.
            self.assertEqual([it.timestamp for it in ctx.items[10:13]], ["2026-12-15T14:00:14.000000Z"] * 3)
            self.assertEqual(ctx.items[13].timestamp, "2026-12-15T14:00:14.100000Z")

            # Pre-stamped items are preserved as-is by extend().
            custom = Message("user", "pre", timestamp=_TS3)
            ctx2 = InteractionContext(clock=lambda: _TS1)
            ctx2.append(custom)
            self.assertEqual(ctx2[0].timestamp, _TS3)

            # Save & reload preserves every timestamp verbatim.
            out_p = Path(td) / "live.jsonl"
            save_interaction_save(out_p, ctx)
            reloaded = load_interaction_save(out_p)
            self.assertEqual([it.timestamp for it in reloaded.items], [it.timestamp for it in ctx.items])

    def test_provider_request_encoding_is_byte_identical_with_timestamps(self) -> None:
        base_items = [
            Init("p1", model="m"),
            Instructions("System rule."),
            Message("user", "Find x"),
            UserInteractionBoundary(),
            Reasoning("thinking", summary=("step",)),
            ToolCall("read", "c1", '{"path":"a.py"}'),
            SampleMetadata(usage=TokenUsage(10, 5, 15), elapsed_seconds=1.0),
            ModelSampleBoundary(),
            ToolResult("c1", "x = 1\n", True),
            Message("assistant", "x is 1"),
            SampleMetadata(usage=TokenUsage(15, 4, 19), elapsed_seconds=0.8),
            ModelSampleBoundary(),
            TurnSummary(input_tokens_sum=25, output_tokens_sum=9, sample_count=2, elapsed_seconds=2.0),
        ]
        untimed_ctx = InteractionContext(base_items)
        timed_ctx = InteractionContext([replace(it, timestamp=_TS1) for it in base_items])
        u_model = untimed_ctx.model_items()
        t_model = timed_ctx.model_items()

        encoders = {
            "responses_system": lambda items: responses._encode_context_items(items, system_role="system"),
            "responses_codex": lambda items: responses._encode_context_items(items, system_role="developer"),
            "messages": messages._encode_context,
            "chat_completions": chat_completions._encode_context_messages,
            "gemini_interactions": gemini_interactions._encode_context,
        }
        for name, fn in encoders.items():
            with self.subTest(adapter=name):
                bu = json.dumps(fn(u_model), sort_keys=True, ensure_ascii=False)
                bt = json.dumps(fn(t_model), sort_keys=True, ensure_ascii=False)
                self.assertEqual(bu, bt)
                self.assertNotIn(_TS1, bt)


if __name__ == "__main__":
    unittest.main()
