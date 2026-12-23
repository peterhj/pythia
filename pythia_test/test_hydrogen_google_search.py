import asyncio
import io
import json
import os
import stat
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from pythia.interaction import cli
from pythia.interaction._cli_save import CliSave
from pythia.interaction._cli_save import prepare_cli_save
from pythia.interaction.context import InteractionContext
from pythia.interaction.hydrogen_google_search import (
    DEFAULT_THINKING_LEVEL,
    DEFAULT_TIMEOUT_SECONDS,
    HELIUM_MODEL_SELECTOR,
    HELIUM_NAME,
    HELIUM_OPTION,
    HISTORY_LOG_NAME,
    HISTORY_SCHEMA_VERSION,
    ICRON_SENTENCE,
    MAX_QUERY_CHARS,
    MODEL_SELECTOR,
    NAME,
    OPTION,
    SEARCH_INSTRUCTIONS,
    HydrogenGoogleSearch,
    HydrogenGoogleSearchConfig,
    HydrogenGoogleSearchError,
    SearchResult,
    SearchSource,
    hydrogen_google_search_help,
    prepare_hydrogen_google_search,
)
from pythia.interaction.model_catalog_config import parse_model_catalog
from pythia.interaction.items import Init
from pythia.interaction.items import Instructions
from pythia.interaction.items import Message
from pythia.interaction.items import ModelFailure
from pythia.interaction.items import ModelSampleBoundary
from pythia.interaction.items import ModelToolCall
from pythia.interaction.items import ModelToolResult
from pythia.interaction.items import Reasoning
from pythia.interaction.items import SampleMetadata
from pythia.interaction.items import ToolCall
from pythia.interaction.items import UserInteractionBoundary
from pythia.interaction.loop import Icron
from pythia.interaction.model import ModelCancelled, ModelError, ModelRefusal, ModelSample
from pythia.interaction.model_catalog import BUILTIN_MODEL_CATALOG
from pythia.interaction.model_catalog_config import parse_model_catalog
from pythia.interaction.node import contexts as node_contexts
from pythia.interaction.save import InteractionSaveWriter
from pythia.interaction.save import interaction_item_from_dict
from pythia.interaction.usage import TokenUsage


class _FakeHTTPResponse:
    def __init__(self, body: dict, status: int = 200):
        self._raw = json.dumps(body).encode("utf-8")
        self.status = status
        self.headers = {"Content-Type": "application/json"}

    def read(self) -> bytes:
        return self._raw

    def close(self) -> None:
        pass


class _RecordingOpener:
    def __init__(self, *responses: _FakeHTTPResponse):
        self._responses = list(responses)
        self.requests = []
        self.headers = []
        self.timeouts = []

    def __call__(self, request, timeout=None):
        self.requests.append(json.loads(request.data.decode("utf-8")))
        self.headers.append(dict(request.header_items()))
        self.timeouts.append(timeout)
        response = self._responses.pop(0)
        if callable(response):
            return response(request, timeout)
        return response


SEARCH_RESPONSE = {
    "status": "completed",
    "usage": {
        "total_tokens": 991,
        "total_input_tokens": 241,
        "total_cached_tokens": 0,
        "total_output_tokens": 84,
        "total_tool_use_tokens": 0,
        "total_thought_tokens": 666,
        "grounding_tool_count": [{"type": "google_search", "count": 1}],
    },
    "steps": [
        {
            "signature": "",
            "summary": [{"type": "text", "text": "Checking Euro 2024 final."}],
            "type": "thought",
        },
        {
            "id": "call_s1",
            "signature": "U0VBUkNIX0NBTEw=",
            "type": "google_search_call",
            "arguments": {"queries": ["UEFA Euro 2024 winner", "UEFA Euro 2024 final score"]},
            "search_type": "web_search",
        },
        {
            "call_id": "call_s1",
            "signature": "U0VBUkNIX1JFU1VMVA==",
            "type": "google_search_result",
            "result": [{"search_suggestions": "<div>widget</div>"}],
        },
        {
            "signature": "U0lHX0FGVEVS",
            "type": "thought",
        },
        {
            "type": "model_output",
            "content": [
                {
                    "type": "text",
                    "text": "Spain won UEFA Euro 2024, beating England 2\u20131 in Berlin.",
                    "annotations": [
                        {
                            "type": "url_citation",
                            "start_index": 0,
                            "end_index": 24,
                            "url": "https://example.org/euro-2024",
                            "title": "example.org",
                        },
                        {
                            "type": "url_citation",
                            "start_index": 26,
                            "end_index": 57,
                            "url": "https://example.org/euro-2024",
                            "title": "example.org",
                        },
                        {
                            "type": "url_citation",
                            "start_index": 26,
                            "end_index": 57,
                            "url": "https://uefa.example/final",
                            "title": "uefa.example",
                        },
                    ],
                }
            ],
        },
    ],
}


class PrepareConfigTests(unittest.TestCase):
    def test_requires_icron_and_gemini_api_key(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-test"}, clear=False):
            with self.assertRaisesRegex(HydrogenGoogleSearchError, "requires icron"):
                prepare_hydrogen_google_search(icron_enabled=False)

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(HydrogenGoogleSearchError, "GEMINI_API_KEY is not set"):
                prepare_hydrogen_google_search(icron_enabled=True)

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-test"}, clear=False):
            config = prepare_hydrogen_google_search(icron_enabled=True)
            self.assertEqual(config.endpoint.model, MODEL_SELECTOR)
            self.assertEqual(config.endpoint.api_key, "k-test")
            self.assertTrue(config.endpoint.binding.endpoint.google_search)
            self.assertEqual(len(config.endpoint.model_tools), 1)
            self.assertEqual(
                config.endpoint.model_tools[0].request_tool(),
                {"type": "google_search"},
            )
            self.assertEqual(config.endpoint.request_timeout_seconds, DEFAULT_TIMEOUT_SECONDS)
            self.assertEqual(config.default_thinking_level, DEFAULT_THINKING_LEVEL)

    def test_honors_catalog_overrides(self):
        catalog = parse_model_catalog(
            "[catalog]\nversion = 4\n"
            "[model.gemini-4-hydrogen]\n"
            "override = true\n"
            "endpoint.api = gemini-interactions\n"
            "endpoint.url = https://example.invalid/v1/interactions\n"
            "endpoint.model = gemini-4-hydrogen\n"
            "endpoint.auth = env:CUSTOM_GEMINI_KEY\n"
            "endpoint.google_search = false\n"
            "timeouts.request_seconds = 45\n",
            source="test.ini",
            base=BUILTIN_MODEL_CATALOG,
        )
        with mock.patch.dict(os.environ, {"CUSTOM_GEMINI_KEY": "custom-key"}, clear=False):
            config = prepare_hydrogen_google_search(icron_enabled=True, catalog=catalog)
        self.assertEqual(config.endpoint.url, "https://example.invalid/v1/interactions")
        self.assertEqual(config.endpoint.api_key, "custom-key")
        self.assertTrue(config.endpoint.binding.endpoint.google_search)
        self.assertEqual(config.endpoint.request_timeout_seconds, 45.0)


class SearchExecutionTests(unittest.TestCase):
    def _helper(self, opener, **kwargs):
        config = prepare_hydrogen_google_search(icron_enabled=True, api_key="test-key")
        return HydrogenGoogleSearch(config, opener=opener, **kwargs)

    def test_request_payload_decoding_and_formatting(self):
        opener = _RecordingOpener(_FakeHTTPResponse(SEARCH_RESPONSE))
        helper = self._helper(opener)
        result = helper.search("Who won UEFA Euro 2024?", timeout=33.0)

        self.assertEqual(len(opener.requests), 1)
        req = opener.requests[0]
        self.assertEqual(req["model"], "gemini-4-hydrogen")
        self.assertIs(req["store"], False)
        self.assertEqual(req["system_instruction"], SEARCH_INSTRUCTIONS)
        self.assertEqual(req["tools"], [{"type": "google_search"}])
        self.assertEqual(
            req["input"],
            [{"type": "user_input", "content": [{"type": "text", "text": "Who won UEFA Euro 2024?"}]}],
        )
        self.assertEqual(req["generation_config"], {"thinking_level": "low"})
        self.assertEqual(opener.headers[0].get("X-goog-api-key"), "test-key")
        self.assertEqual(opener.timeouts[0], 33.0)

        self.assertIsInstance(result, SearchResult)
        self.assertEqual(result.text, "Spain won UEFA Euro 2024, beating England 2\u20131 in Berlin.")
        self.assertEqual(result.queries, ("UEFA Euro 2024 winner", "UEFA Euro 2024 final score"))
        self.assertEqual(
            result.sources,
            (
                SearchSource(title="example.org", url="https://example.org/euro-2024"),
                SearchSource(title="uefa.example", url="https://uefa.example/final"),
            ),
        )
        self.assertEqual(len(result.citations), 3)
        self.assertEqual(result.usage.input_tokens, 241)
        self.assertEqual(result.usage.output_tokens, 750)
        self.assertFalse(result.truncated)

        rendered = str(result)
        self.assertIn("Spain won UEFA Euro 2024", rendered)
        self.assertIn("Queries:\n- UEFA Euro 2024 winner\n- UEFA Euro 2024 final score", rendered)
        self.assertIn(
            "Sources:\n[1] example.org <https://example.org/euro-2024>\n"
            "[2] uefa.example <https://uefa.example/final>",
            rendered,
        )

    def test_thinking_level_and_max_output_tokens_and_truncation(self):
        truncated_resp = {
            "status": "incomplete",
            "usage": {"total_input_tokens": 50, "total_output_tokens": 10, "total_tokens": 60},
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Partial answer"}]}],
        }
        opener = _RecordingOpener(_FakeHTTPResponse(truncated_resp))
        helper = self._helper(opener)
        result = helper.search(
            "Deep question",
            thinking_level="high",
            max_output_tokens=2048,
        )
        req = opener.requests[0]
        self.assertEqual(
            req["generation_config"],
            {"max_output_tokens": 2048, "thinking_level": "high"},
        )
        self.assertTrue(result.truncated)
        self.assertIn("[Output truncated at max_output_tokens.]", str(result))

    def test_validation_and_error_handling(self):
        opener = _RecordingOpener()
        helper = self._helper(opener)
        with self.assertRaises(TypeError):
            helper.search(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            helper.search("   ")
        with self.assertRaises(ValueError):
            helper.search("x" * (MAX_QUERY_CHARS + 1))
        with self.assertRaises(ValueError):
            helper.search("ok", thinking_level="max")
        with self.assertRaises(ValueError):
            helper.search("ok", max_output_tokens=0)
        with self.assertRaises(ValueError):
            helper.search("ok", max_output_tokens=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            helper.search("ok", timeout=0)

        # Empty assistant response raises HydrogenGoogleSearchError.
        empty_resp = {
            "status": "incomplete",
            "usage": {"total_input_tokens": 20, "total_output_tokens": 0, "total_tokens": 20},
            "steps": [],
        }
        helper2 = self._helper(_RecordingOpener(_FakeHTTPResponse(empty_resp)))
        with self.assertRaisesRegex(HydrogenGoogleSearchError, "empty response"):
            helper2.search("ok")

        # Transient HTTP 503 is not silently retried (transient_retries=0 -> 1 attempt).
        opener503 = _RecordingOpener(_FakeHTTPResponse({"error": {"message": "busy"}}, status=503))
        helper3 = self._helper(opener503)
        with self.assertRaises(HydrogenGoogleSearchError):
            helper3.search("ok")
        self.assertEqual(len(opener503.requests), 1)

        # Closed helper refuses new calls.
        helper.close()
        helper.close()  # idempotent
        with self.assertRaisesRegex(HydrogenGoogleSearchError, "closed"):
            helper.search("ok")


class IcronIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.icron = Icron()

    def tearDown(self):
        self.icron.close()

    def test_icron_provide_help_exec_and_parallel_gather(self):
        barrier = threading.Barrier(2, timeout=5.0)
        calls = []

        class _ConcurrentModel:
            def __init__(self, endpoint):
                self.endpoint = endpoint
                self.closed = False

            def sample(self, context, *, tools=(), sample_params=None):
                del tools, sample_params
                user_text = [m.content_text for m in context.items if isinstance(m, Message)][-1]
                calls.append(user_text)
                if user_text.startswith("par:"):
                    barrier.wait()
                return ModelSample(
                    items=(Message(role="assistant", content=f"Result for {user_text}"),),
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                )

            def close(self):
                self.closed = True

        config = prepare_hydrogen_google_search(icron_enabled=True, api_key="test-key")
        helper = HydrogenGoogleSearch(config, model_factory=_ConcurrentModel)
        self.icron.provide(
            NAME,
            helper,
            sentence=ICRON_SENTENCE,
            reference=lambda: hydrogen_google_search_help(helper),
        )
        self.icron.start(deliver=lambda: None)
        try:
            self.assertIn(ICRON_SENTENCE, self.icron.tool().spec.description)
            for topic in (NAME, f"{NAME}()", f"{NAME}.search"):
                help_text = self.icron.help(topic)
                self.assertIn("await hydrogen_google_search(", help_text)
                self.assertIn("gemini-4-hydrogen", help_text)

            handler = self.icron.tool().handler
            # Single async search via icron exec
            out1 = handler({
                "call": "exec(wait=10)",
                "code": "r = await hydrogen_google_search('single query')\nprint(r)",
            })
            self.assertTrue(out1.success)
            self.assertIn("Result for single query", out1.output)

            # Two searches run truly concurrently via asyncio.gather (verified by barrier)
            out2 = handler({
                "call": "exec(wait=10)",
                "code": (
                    "rs = await asyncio.gather("
                    "hydrogen_google_search('par:one'), "
                    "hydrogen_google_search('par:two'))\n"
                    "for r in rs:\n"
                    "    print(r.text)"
                ),
            })
            self.assertTrue(out2.success)
            self.assertIn("Result for par:one", out2.output)
            self.assertIn("Result for par:two", out2.output)
            self.assertEqual(set(calls), {"single query", "par:one", "par:two"})

            # In-code help(hydrogen_google_search) works
            out3 = handler({"code": "help(hydrogen_google_search)"})
            self.assertTrue(out3.success)
            self.assertIn("stateless web-search helper", out3.output)
        finally:
            helper.close()

    def test_cancellation_closes_only_cancelled_model_and_close_aborts_active(self):
        started = {}
        unblock = {}
        closed_tags = []

        class _BlockingModel:
            def __init__(self, endpoint):
                del endpoint
                self.tag = None
                self.ev = threading.Event()

            def sample(self, context, *, tools=(), sample_params=None):
                del tools, sample_params
                tag = [m.content_text for m in context.items if isinstance(m, Message)][-1]
                self.tag = tag
                unblock[tag] = self.ev
                started[tag].set()
                self.ev.wait(timeout=5.0)
                if tag in closed_tags:
                    raise ModelCancelled("cancelled")
                return ModelSample(
                    items=(Message(role="assistant", content=f"ok:{tag}"),),
                    stop_reason="end_turn",
                )

            def close(self):
                if self.tag is not None and self.tag not in closed_tags:
                    closed_tags.append(self.tag)
                self.ev.set()

        started["cancel-me"] = threading.Event()
        started["keep-me"] = threading.Event()
        config = prepare_hydrogen_google_search(icron_enabled=True, api_key="test-key")
        helper = HydrogenGoogleSearch(config, model_factory=_BlockingModel)

        async def scenario():
            t1 = asyncio.create_task(helper("cancel-me"))
            t2 = asyncio.create_task(helper("keep-me"))
            await asyncio.to_thread(started["cancel-me"].wait, 5.0)
            await asyncio.to_thread(started["keep-me"].wait, 5.0)
            t1.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t1
            self.assertIn("cancel-me", closed_tags)
            self.assertNotIn("keep-me", closed_tags)
            unblock["keep-me"].set()
            r2 = await t2
            self.assertEqual(r2.text, "ok:keep-me")

        asyncio.run(scenario())

        # Now test helper.close() aborting an active search.
        started["abort-me"] = threading.Event()

        async def abort_scenario():
            t = asyncio.create_task(helper("abort-me"))
            await asyncio.to_thread(started["abort-me"].wait, 5.0)
            helper.close()
            with self.assertRaises(HydrogenGoogleSearchError):
                await t

        asyncio.run(abort_scenario())
        self.assertIn("abort-me", closed_tags)


class CLIIntegrationTests(unittest.TestCase):
    def test_flag_parsing(self):
        parse = cli._build_parser().parse_args
        self.assertIs(parse([]).enable_experimental_hydrogen_google_search, False)
        self.assertIs(parse([OPTION]).enable_experimental_hydrogen_google_search, True)
        self.assertIs(parse([OPTION, "False"]).enable_experimental_hydrogen_google_search, False)
        self.assertIs(parse([OPTION, "true"]).enable_experimental_hydrogen_google_search, True)

    def test_launch_validation_and_reboot_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            save = Path(tmp) / "test.jsonl"
            # Fails when icron is disabled.
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-test"}, clear=False):
                with redirect_stderr(err):
                    rc = cli.main([
                        "--model", "gemini-4-carbon-high",
                        "--save", str(save),
                        "--toolset", "codex",
                        OPTION,
                        "--rebooted=check",
                    ])
            self.assertEqual(rc, 1)
            self.assertIn("requires icron", err.getvalue())

            # Fails when GEMINI_API_KEY is missing.
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
                with redirect_stderr(err):
                    rc = cli.main([
                        "--model", "gemini-4-carbon-high",
                        "--save", str(save),
                        OPTION,
                        "--rebooted=check",
                    ])
            self.assertEqual(rc, 1)
            self.assertIn("GEMINI_API_KEY is not set", err.getvalue())

            # Succeeds on --rebooted=check when configured.
            err = io.StringIO()
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-test"}, clear=False):
                with redirect_stderr(err):
                    rc = cli.main([
                        "--model", "gemini-4-carbon-high",
                        "--headless",
                        "--save", str(save),
                        OPTION,
                        "--rebooted=check",
                    ])
            self.assertEqual(rc, 0, err.getvalue())

    def test_startup_notice_and_default_off_unchanged(self):
        config = prepare_hydrogen_google_search(icron_enabled=True, api_key="k-test")
        helper = HydrogenGoogleSearch(config)
        self.assertIn("experimental hydrogen_google_search is enabled in icron", helper.notice(local_tools=True))
        self.assertIn("unsandboxed local tools", helper.notice(local_tools=True))
        self.assertNotIn("unsandboxed local tools", helper.notice(local_tools=False))

        # Off by default: icron tool description does not mention hydrogen_google_search.
        plain_icron = Icron()
        try:
            self.assertNotIn(NAME, plain_icron.tool().spec.description)
        finally:
            plain_icron.close()


    def test_headless_cli_runs_hydrogen_google_search_via_icron(self):
        from pythia.interaction.items import ToolCall

        class _StubMainModel:
            def __init__(self):
                self.calls = 0
                self.seen_tool_names = []
                self.closed = False

            def sample(self, context, *, tools=(), sample_params=None):
                del sample_params
                self.calls += 1
                self.seen_tool_names.append([t.name for t in tools])
                if self.calls == 1:
                    return ModelSample(
                        items=(
                            ToolCall(
                                name="icron",
                                call_id="c1",
                                arguments_json=json.dumps({
                                    "call": "exec(wait=10)",
                                    "code": "print(await services.hydrogen_google_search('Euro 2024 winner'))",
                                }),
                            ),
                        ),
                        stop_reason="tool_use",
                    )
                # Confirm the grounded result reached the main context.
                tool_outputs = [
                    getattr(item, "output", "")
                    for item in context.items
                    if getattr(item, "call_id", None) == "c1"
                ]
                assert any("Spain won UEFA Euro 2024" in out for out in tool_outputs), tool_outputs
                return ModelSample(
                    items=(Message(role="assistant", content="Spain won Euro 2024."),),
                    stop_reason="end_turn",
                )

            def close(self):
                self.closed = True

        stub_main = _StubMainModel()
        search_opener = _RecordingOpener(_FakeHTTPResponse(SEARCH_RESPONSE))
        orig_cls = cli.HydrogenGoogleSearch
        created_helpers = []

        def _make_helper(config, *, trace=None, history_path=None):
            helper = orig_cls(
                config,
                opener=search_opener,
                trace=trace,
                history_path=history_path,
            )
            created_helpers.append(helper)
            return helper

        with tempfile.TemporaryDirectory() as tmp:
            save = Path(tmp) / "session.jsonl"
            history_file = Path(tmp) / "session._private" / HISTORY_LOG_NAME
            err = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-test"}, clear=False),
                mock.patch.object(cli, "_build_model", return_value=stub_main),
                mock.patch.object(cli, "HydrogenGoogleSearch", side_effect=_make_helper),
                redirect_stderr(err),
            ):
                rc = cli.main([
                    "--model", "gemini-4-carbon-high",
                    "--headless",
                    "--save", str(save),
                    "--prompt", "Who won Euro 2024?",
                    OPTION,
                ])
            saved_text = save.read_text(encoding="utf-8")
            self.assertTrue(history_file.is_file())
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(history_file.stat().st_mode), 0o600)
            history_lines = history_file.read_text(encoding="utf-8").splitlines()
        self.assertEqual(rc, 0, err.getvalue())
        self.assertEqual(stub_main.calls, 2)
        self.assertIn("icron", stub_main.seen_tool_names[0])
        self.assertNotIn("google_search", stub_main.seen_tool_names[0])
        self.assertEqual(len(search_opener.requests), 1)
        self.assertEqual(search_opener.requests[0]["model"], "gemini-4-hydrogen")
        self.assertEqual(search_opener.requests[0]["tools"], [{"type": "google_search"}])
        self.assertIn("experimental hydrogen_google_search is enabled in icron", err.getvalue())
        self.assertIn(HISTORY_LOG_NAME, err.getvalue())
        self.assertIn("Spain won Euro 2024.", saved_text)
        self.assertIn("Spain won UEFA Euro 2024", saved_text)
        self.assertEqual(len(history_lines), 1)
        record = json.loads(history_lines[0])
        self.assertEqual(record["schema_version"], HISTORY_SCHEMA_VERSION)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["model"], "gemini-4-hydrogen")
        self.assertEqual(record["thinking_level"], "low")
        self.assertEqual(record["stop_reason"], "end_turn")
        decoded_items = [interaction_item_from_dict(d) for d in record["items"]]
        ctx = InteractionContext(items=decoded_items)
        self.assertIsInstance(ctx.items[0], Init)
        self.assertTrue(any(isinstance(i, ModelToolResult) for i in ctx.items))
        self.assertTrue(any(isinstance(i, SampleMetadata) for i in ctx.items))
        self.assertEqual(len(created_helpers), 1)
        self.assertTrue(created_helpers[0].closed)
        self.assertTrue(stub_main.closed)



class HistoryLogTests(unittest.TestCase):
    def _config(self):
        return prepare_hydrogen_google_search(icron_enabled=True, api_key="k-test")

    def test_success_record_round_trips_to_interaction_context(self):
        opener = _RecordingOpener(_FakeHTTPResponse(SEARCH_RESPONSE))
        with tempfile.TemporaryDirectory() as tmp:
            history_path = Path(tmp) / HISTORY_LOG_NAME
            helper = HydrogenGoogleSearch(
                self._config(),
                opener=opener,
                history_path=history_path,
            )
            # Lazy creation: nothing on disk before the first call.
            self.assertFalse(history_path.exists())
            # Help text and icron sentence must not expose private history paths.
            self.assertNotIn("history.jsonl", ICRON_SENTENCE)
            self.assertNotIn("_private", ICRON_SENTENCE)
            help_text = hydrogen_google_search_help(helper)
            self.assertNotIn("history.jsonl", help_text)
            self.assertNotIn("_private", help_text)
            self.assertIn(str(history_path), helper.notice(local_tools=False))

            result = helper.search(
                "  Who won UEFA Euro 2024?  ",
                thinking_level="medium",
                max_output_tokens=2048,
                timeout=33.5,
            )
            self.assertIn("Spain won UEFA Euro 2024", result.text)
            self.assertTrue(history_path.is_file())
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(history_path.stat().st_mode), 0o600)

            lines = history_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(record["schema_version"], HISTORY_SCHEMA_VERSION)
            self.assertEqual(len(record["call_id"]), 32)
            self.assertTrue(record["started_at"].endswith("Z"))
            self.assertTrue(record["completed_at"].endswith("Z"))
            self.assertGreaterEqual(record["elapsed_seconds"], 0.0)
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["model"], "gemini-4-hydrogen")
            self.assertEqual(record["thinking_level"], "medium")
            self.assertEqual(record["max_output_tokens"], 2048)
            self.assertEqual(record["timeout_seconds"], 33.5)
            self.assertEqual(record["stop_reason"], "end_turn")
            self.assertNotIn("error", record)

            # Canonical InteractionItem list decodes cleanly into InteractionContext.
            items = [interaction_item_from_dict(entry) for entry in record["items"]]
            ctx = InteractionContext(items=items)
            self.assertIsInstance(ctx.items[0], Init)
            self.assertEqual(ctx.items[0].model, "gemini-4-hydrogen")
            self.assertIsInstance(ctx.items[1], Instructions)
            self.assertIsInstance(ctx.items[2], Message)
            self.assertEqual(ctx.items[2].role, "user")
            self.assertEqual(ctx.items[2].content_text, "Who won UEFA Euro 2024?")
            self.assertIsInstance(ctx.items[3], UserInteractionBoundary)
            self.assertTrue(any(isinstance(i, Reasoning) for i in ctx.items))
            self.assertTrue(any(isinstance(i, ModelToolCall) and i.name == "google_search" for i in ctx.items))
            tool_results = [i for i in ctx.items if isinstance(i, ModelToolResult)]
            self.assertEqual(len(tool_results), 1)
            self.assertIn("U0VBUkNIX1JFU1VMVA==", tool_results[0].payload_json or "")
            assistant_msgs = [i for i in ctx.items if isinstance(i, Message) and i.role == "assistant"]
            self.assertEqual(len(assistant_msgs), 1)
            self.assertEqual(len(assistant_msgs[0].experimental_citations), 3)
            metas = [i for i in ctx.items if isinstance(i, SampleMetadata)]
            self.assertEqual(len(metas), 1)
            self.assertEqual(metas[0].usage.input_tokens, 241)
            self.assertEqual(metas[0].usage.output_tokens, 750)
            self.assertIsInstance(ctx.items[-1], ModelSampleBoundary)
            self.assertIsNone(helper.take_history_warning())

    def test_preflight_validation_and_closed_and_reboot_check_write_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            history_path = Path(tmp) / HISTORY_LOG_NAME
            helper = HydrogenGoogleSearch(self._config(), history_path=history_path)
            with self.assertRaises(ValueError):
                helper.search("   ")
            with self.assertRaises(ValueError):
                helper.search("ok", thinking_level="ultra")
            with self.assertRaises(ValueError):
                helper.search("ok", max_output_tokens=0)
            helper.close()
            with self.assertRaises(HydrogenGoogleSearchError):
                helper.search("ok")
            self.assertFalse(history_path.exists())

            # --rebooted=check must not create _private/ or history.jsonl.
            save = Path(tmp) / "reboot_check.jsonl"
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-test"}, clear=False):
                rc = cli.main([
                    "--headless",
                    "--save", str(save),
                    "--rebooted=check",
                    OPTION,
                ])
            self.assertEqual(rc, 0)
            self.assertFalse((Path(tmp) / "reboot_check._private").exists())

    def test_concurrent_gather_appends_distinct_non_interleaved_lines(self):
        count = 6
        barrier = threading.Barrier(count, timeout=5.0)

        class _ParallelModel:
            def sample(self, context, *, tools=(), sample_params=None):
                del tools, sample_params
                query = [m.content_text for m in context.items if isinstance(m, Message)][-1]
                barrier.wait()
                return ModelSample(
                    items=(Message(role="assistant", content=f"Answer for {query}"),),
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                    elapsed_seconds=0.12,
                )

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            history_path = Path(tmp) / HISTORY_LOG_NAME
            helper = HydrogenGoogleSearch(
                self._config(),
                model_factory=lambda _ep: _ParallelModel(),
                history_path=history_path,
            )

            async def run():
                return await asyncio.gather(
                    *(helper(f"query-{i}") for i in range(count))
                )

            results = asyncio.run(run())
            self.assertEqual(len(results), count)
            raw_lines = history_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), count)
            records = [json.loads(line) for line in raw_lines]
            self.assertEqual(len({r["call_id"] for r in records}), count)
            recorded_queries = set()
            for r in records:
                self.assertEqual(r["status"], "ok")
                items = [interaction_item_from_dict(d) for d in r["items"]]
                user_msg = [i for i in items if isinstance(i, Message) and i.role == "user"][-1]
                recorded_queries.add(user_msg.content_text)
            self.assertEqual(recorded_queries, {f"query-{i}" for i in range(count)})

    def test_error_and_empty_response_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            history_path = Path(tmp) / HISTORY_LOG_NAME

            # 1. ModelRefusal with ModelFailure + completed Reasoning item.
            class _RefusalModel:
                def sample(self, context, *, tools=(), sample_params=None):
                    del context, tools, sample_params
                    err = ModelRefusal({"type": "blocked", "category": "SAFETY"})
                    err.completed_items = (Reasoning(content="", summary=("checked",)),)
                    err.failure = ModelFailure(
                        category="refusal",
                        message="blocked by safety",
                        provider="gemini-interactions",
                        model="gemini-4-hydrogen",
                        error_code="SAFETY",
                    )
                    raise err

                def close(self):
                    pass

            helper_err = HydrogenGoogleSearch(
                self._config(),
                model_factory=lambda _ep: _RefusalModel(),
                history_path=history_path,
            )
            with self.assertRaises(HydrogenGoogleSearchError):
                helper_err.search("blocked query")

            # 2. Empty assistant response preserves SampleMetadata / usage.
            class _EmptyModel:
                def sample(self, context, *, tools=(), sample_params=None):
                    del context, tools, sample_params
                    return ModelSample(
                        items=(Message(role="assistant", content="   "),),
                        stop_reason="end_turn",
                        usage=TokenUsage(input_tokens=111, output_tokens=22, total_tokens=133),
                        elapsed_seconds=0.5,
                    )

                def close(self):
                    pass

            helper_empty = HydrogenGoogleSearch(
                self._config(),
                model_factory=lambda _ep: _EmptyModel(),
                history_path=history_path,
            )
            with self.assertRaises(HydrogenGoogleSearchError):
                helper_empty.search("empty query")

            lines = history_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)

            rec1 = json.loads(lines[0])
            self.assertEqual(rec1["status"], "error")
            self.assertIsNone(rec1["stop_reason"])
            self.assertEqual(rec1["error"]["type"], "ModelRefusal")
            items1 = [interaction_item_from_dict(d) for d in rec1["items"]]
            ctx1 = InteractionContext(items=items1)
            self.assertTrue(any(isinstance(i, Reasoning) for i in ctx1.items))
            failures1 = [i for i in ctx1.items if isinstance(i, ModelFailure)]
            self.assertEqual(len(failures1), 1)
            self.assertEqual(failures1[0].category, "refusal")
            self.assertIsInstance(ctx1.items[-1], ModelSampleBoundary)

            rec2 = json.loads(lines[1])
            self.assertEqual(rec2["status"], "error")
            self.assertEqual(rec2["stop_reason"], "end_turn")
            self.assertEqual(rec2["error"]["type"], "HydrogenGoogleSearchError")
            self.assertIn("empty response", rec2["error"]["message"])
            items2 = [interaction_item_from_dict(d) for d in rec2["items"]]
            ctx2 = InteractionContext(items=items2)
            metas2 = [i for i in ctx2.items if isinstance(i, SampleMetadata)]
            self.assertEqual(len(metas2), 1)
            self.assertEqual(metas2[0].usage.input_tokens, 111)
            self.assertEqual(metas2[0].usage.output_tokens, 22)

    def test_task_cancellation_and_close_log_single_cancelled_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            history_path = Path(tmp) / HISTORY_LOG_NAME
            started = threading.Event()

            class _SlowModel:
                def __init__(self):
                    self.release = threading.Event()

                def sample(self, context, *, tools=(), sample_params=None):
                    del context, tools, sample_params
                    started.set()
                    self.release.wait(timeout=5.0)
                    err = ModelCancelled("request cancelled")
                    err.failure = ModelFailure(
                        category="request_cancelled",
                        message="request cancelled",
                    )
                    raise err

                def close(self):
                    self.release.set()

            helper = HydrogenGoogleSearch(
                self._config(),
                model_factory=lambda _ep: _SlowModel(),
                history_path=history_path,
            )

            async def run_cancel():
                task = asyncio.create_task(helper("cancel me"))
                await asyncio.to_thread(started.wait, 5.0)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            # asyncio.run shuts down its default thread-pool executor before returning,
            # so the cancelled worker thread has finished writing its history line.
            asyncio.run(run_cancel())
            self.assertEqual(len(history_path.read_text(encoding="utf-8").splitlines()), 1)

            # Now test helper.close() aborting an active search.
            started2 = threading.Event()
            done2 = threading.Event()

            class _SlowModel2:
                def __init__(self):
                    self.release = threading.Event()

                def sample(self, context, *, tools=(), sample_params=None):
                    del context, tools, sample_params
                    started2.set()
                    self.release.wait(timeout=5.0)
                    raise ModelError("aborted on close")

                def close(self):
                    self.release.set()

            helper2 = HydrogenGoogleSearch(
                self._config(),
                model_factory=lambda _ep: _SlowModel2(),
                history_path=history_path,
            )

            def _bg():
                try:
                    helper2.search("close me")
                except HydrogenGoogleSearchError:
                    pass
                finally:
                    done2.set()

            t = threading.Thread(target=_bg)
            t.start()
            self.assertTrue(started2.wait(timeout=5.0))
            helper2.close()
            self.assertTrue(done2.wait(timeout=5.0))
            t.join(timeout=5.0)

            lines = history_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            r1, r2 = (json.loads(line) for line in lines)
            self.assertEqual(r1["status"], "cancelled")
            self.assertEqual(r1["error"]["type"], "ModelCancelled")
            self.assertTrue(
                any(
                    isinstance(interaction_item_from_dict(d), ModelFailure)
                    for d in r1["items"]
                )
            )
            self.assertEqual(r2["status"], "cancelled")
            self.assertEqual(r2["error"]["type"], "ModelError")

    def test_crash_recovery_escaping_and_nonfatal_write_failures(self):
        class _EchoModel:
            def sample(self, context, *, tools=(), sample_params=None):
                del tools, sample_params
                q = [m.content_text for m in context.items if isinstance(m, Message)][-1]
                return ModelSample(
                    items=(Message(role="assistant", content=f"Reply\x1b[31m\u2028\u2029\n{q}"),),
                    stop_reason="end_turn",
                )

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Partial line recovery + terminal-escape & lone-surrogate single-line safety.
            history_path = Path(tmp) / HISTORY_LOG_NAME
            fd = os.open(history_path, os.O_WRONLY | os.O_CREAT, 0o600)
            try:
                os.write(fd, b'{"truncated": true')
            finally:
                os.close(fd)

            helper = HydrogenGoogleSearch(
                self._config(),
                model_factory=lambda _ep: _EchoModel(),
                history_path=history_path,
            )
            res = helper.search("hello \ud800 world")
            self.assertIn("Reply", res.text)
            raw_bytes = history_path.read_bytes()
            self.assertNotIn(b"\x1b", raw_bytes)
            self.assertNotIn("\u2028".encode("utf-8"), raw_bytes)
            self.assertNotIn("\u2029".encode("utf-8"), raw_bytes)
            lines = raw_bytes.decode("utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0], '{"truncated": true')
            parsed = json.loads(lines[1])
            self.assertEqual(parsed["status"], "ok")

            # 2. Symlink refusal degrades to one-shot warning without failing search.
            target = Path(tmp) / "real.jsonl"
            target.write_text("", encoding="utf-8")
            link = Path(tmp) / "link.history.jsonl"
            os.symlink(target, link)

            helper_sym = HydrogenGoogleSearch(
                self._config(),
                model_factory=lambda _ep: _EchoModel(),
                history_path=link,
            )
            res1 = helper_sym.search("first")
            res2 = helper_sym.search("second")
            self.assertIn("first", res1.text)
            self.assertIn("second", res2.text)
            # Buffered warning delivered once when a handler is attached later.
            seen_warnings = []
            helper_sym.set_history_warning_handler(seen_warnings.append)
            self.assertEqual(len(seen_warnings), 1)
            self.assertIn("history logging disabled", seen_warnings[0])
            self.assertIsNone(helper_sym.take_history_warning())

            # 3. Non-0600 file refusal on POSIX.
            if os.name == "posix":
                loose = Path(tmp) / "loose.history.jsonl"
                loose.write_text("", encoding="utf-8")
                os.chmod(loose, 0o644)
                helper_loose = HydrogenGoogleSearch(
                    self._config(),
                    model_factory=lambda _ep: _EchoModel(),
                    history_path=loose,
                )
                res_loose = helper_loose.search("loose check")
                self.assertIn("loose check", res_loose.text)
                warning = helper_loose.take_history_warning()
                self.assertIsNotNone(warning)
                self.assertIn("private (0600)", warning)
                self.assertIsNone(helper_loose.take_history_warning())

    def test_cli_resume_appends_legacy_migration_and_node_label(self):
        self.assertEqual(node_contexts._what(HISTORY_LOG_NAME), "history")

        def _make_stub_main(query_text):
            class _StubMain:
                def __init__(self):
                    self.calls = 0

                def sample(self, context, *, tools=(), sample_params=None):
                    del context, tools, sample_params
                    self.calls += 1
                    if self.calls == 1:
                        return ModelSample(
                            items=(
                                ToolCall(
                                    name="icron",
                                    call_id=f"c-{query_text}",
                                    arguments_json=json.dumps({
                                        "call": "exec(wait=10)",
                                        "code": f"print(await services.hydrogen_google_search({query_text!r}))",
                                    }),
                                ),
                            ),
                            stop_reason="tool_use",
                        )
                    return ModelSample(
                        items=(Message(role="assistant", content=f"Done {query_text}"),),
                        stop_reason="end_turn",
                    )

                def close(self):
                    pass

            return _StubMain()

        orig_cls = cli.HydrogenGoogleSearch
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Current-format save appends across initial run, --resume True, and --resume False.
            save = Path(tmp) / "multi.jsonl"
            history_file = Path(tmp) / "multi._private" / HISTORY_LOG_NAME
            for query, resume_flag in (("q1", "False"), ("q2", "True"), ("q3", "False")):
                opener = _RecordingOpener(_FakeHTTPResponse(SEARCH_RESPONSE))
                with (
                    mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-test"}, clear=False),
                    mock.patch.object(cli, "_build_model", return_value=_make_stub_main(query)),
                    mock.patch.object(
                        cli,
                        "HydrogenGoogleSearch",
                        side_effect=lambda cfg, *, trace=None, history_path=None, _op=opener: orig_cls(
                            cfg, opener=_op, trace=trace, history_path=history_path,
                        ),
                    ),
                    redirect_stderr(io.StringIO()),
                ):
                    rc = cli.main([
                        "--model", "gemini-4-carbon-high",
                        "--headless",
                        "--save", str(save),
                        "--resume", resume_flag,
                        "--prompt", f"Run {query}",
                        OPTION,
                    ])
                self.assertEqual(rc, 0)
            lines = history_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            logged_queries = []
            for line in lines:
                items = [interaction_item_from_dict(d) for d in json.loads(line)["items"]]
                logged_queries.append(
                    [i.content_text for i in items if isinstance(i, Message) and i.role == "user"][-1]
                )
            self.assertEqual(logged_queries, ["q1", "q2", "q3"])

            # 2. Legacy save (--auto-migrate-save=False) writes companion next to log,
            #    and migration moves it into PREFIX._private/.
            legacy_save = Path(tmp) / "legacy.jsonl"
            writer = InteractionSaveWriter(legacy_save)
            writer.save(InteractionContext(items=(Init(model="gemini-4-carbon-high"),)))
            legacy_history = legacy_save.with_suffix("." + HISTORY_LOG_NAME)
            self.assertEqual(
                CliSave(legacy_save).hydrogen_google_search_history_path,
                legacy_history,
            )
            opener = _RecordingOpener(_FakeHTTPResponse(SEARCH_RESPONSE))
            with (
                mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k-test"}, clear=False),
                mock.patch.object(cli, "_build_model", return_value=_make_stub_main("legacy-q")),
                mock.patch.object(
                    cli,
                    "HydrogenGoogleSearch",
                    side_effect=lambda cfg, *, trace=None, history_path=None, _op=opener: orig_cls(
                        cfg, opener=_op, trace=trace, history_path=history_path,
                    ),
                ),
                redirect_stderr(io.StringIO()),
            ):
                rc = cli.main([
                    "--model", "gemini-4-carbon-high",
                    "--headless",
                    "--save", str(legacy_save),
                    "--resume", "True",
                    "--auto-migrate-save", "False",
                    "--prompt", "Run legacy",
                    OPTION,
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(legacy_history.is_file())
            self.assertFalse((Path(tmp) / "legacy._private").exists())

            migrated = prepare_cli_save(legacy_save, resume=True, auto_migrate=True)
            self.assertFalse(legacy_history.exists())
            self.assertTrue(migrated.hydrogen_google_search_history_path.is_file())
            self.assertEqual(
                migrated.hydrogen_google_search_history_path,
                Path(tmp) / "legacy._private" / HISTORY_LOG_NAME,
            )
            migrated_lines = migrated.hydrogen_google_search_history_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(migrated_lines), 1)


class ServiceEndpointConfigTests(unittest.TestCase):
    def test_helium_allows_minimal_while_hydrogen_rejects_it(self):
        helium_cfg = prepare_hydrogen_google_search(
            icron_enabled=True,
            api_key="k-test",
            model_selector=HELIUM_MODEL_SELECTOR,
            service_name=HELIUM_NAME,
            option_name=HELIUM_OPTION,
        )
        self.assertEqual(helium_cfg.service_name, HELIUM_NAME)
        self.assertEqual(helium_cfg.endpoint.model, "gemini-helium")
        self.assertEqual(helium_cfg.default_thinking_level, "minimal")
        self.assertIn("minimal", helium_cfg.thinking_levels)
        helper = HydrogenGoogleSearch(helium_cfg, opener=_RecordingOpener(_FakeHTTPResponse(SEARCH_RESPONSE)))
        result = helper.search("test query", thinking_level="minimal")
        self.assertEqual(result.model, "gemini-helium")
        self.assertEqual(result.thinking_level, "minimal")
        help_text = hydrogen_google_search_help(helper, call_prefix="services.")
        self.assertIn("await services.helium_google_search(", help_text)
        self.assertIn("asyncio.gather(services.helium_google_search(", help_text)
        self.assertIn("minimal", help_text)
        self.assertIn("gemini-helium", help_text)
        self.assertNotIn("await helium_google_search(", help_text)

        with self.assertRaisesRegex(HydrogenGoogleSearchError, "thinking_level"):
            prepare_hydrogen_google_search(
                icron_enabled=True,
                api_key="k-test",
                default_thinking_level="minimal",
            )

    def test_catalog_services_section_reuses_endpoint_keys_and_stays_isolated(self):
        ini = """
[catalog]
version = 4

[services.helium_google_search]
model = gemini-helium-medium
endpoint.url = https://proxy.example/v1/interactions
endpoint.auth = env:CUSTOM_SEARCH_KEY
endpoint.model = gemini-helium
timeouts.request_seconds = 45

[services.hydrogen_google_search]
model = gemini-4-hydrogen
extra_sample_params.generation_config = {"thinking_level": "high"}
"""
        catalog = parse_model_catalog(ini, source="test.ini")
        self.assertNotIn("helium_google_search", [spec.name for spec in catalog.list_model_specs()])
        self.assertIn("helium_google_search", catalog.services)
        with mock.patch.dict(os.environ, {"CUSTOM_SEARCH_KEY": "proxy-k", "GEMINI_API_KEY": "gem-k"}):
            he = prepare_hydrogen_google_search(
                icron_enabled=True,
                catalog=catalog,
                model_selector=HELIUM_MODEL_SELECTOR,
                service_name=HELIUM_NAME,
                option_name=HELIUM_OPTION,
            )
            hy = prepare_hydrogen_google_search(
                icron_enabled=True,
                catalog=catalog,
            )
        self.assertEqual(he.endpoint.url, "https://proxy.example/v1/interactions")
        self.assertEqual(he.endpoint.api_key, "proxy-k")
        self.assertEqual(he.endpoint.request_timeout_seconds, 45.0)
        self.assertEqual(he.default_thinking_level, "medium")
        self.assertEqual(hy.default_thinking_level, "high")

        # Changing a credentialed endpoint.url without endpoint.auth is rejected.
        bad_url = """
[catalog]
version = 4

[services.helium_google_search]
endpoint.url = https://proxy.example/v1/interactions
"""
        with self.assertRaisesRegex(ValueError, "Invalid model catalog service section"):
            parse_model_catalog(bad_url, source="bad.ini")

        # Non-gemini-interactions service model is rejected.
        bad_api = """
[catalog]
version = 4

[services.hydrogen_google_search]
model = gpt-6-luna
"""
        bad_cat = parse_model_catalog(bad_api, source="bad-api.ini")
        with self.assertRaisesRegex(HydrogenGoogleSearchError, "gemini-interactions"):
            prepare_hydrogen_google_search(icron_enabled=True, catalog=bad_cat)


if __name__ == "__main__":
    unittest.main()
