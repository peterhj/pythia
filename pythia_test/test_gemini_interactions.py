"""The Gemini Interactions adapter (gemini_interactions), offline: scripted
openers stand in for the API. Live behavior, and the documentation it
contradicts, is in doc/interaction-gemini-api-plan.md."""

from __future__ import annotations

import io
import json
import os
import socket
import unittest
import urllib.error
from typing import Any
from unittest import mock

from pythia.interaction import Init
from pythia.interaction import Instructions
from pythia.interaction import InteractionConfig
from pythia.interaction import InteractionContext
from pythia.interaction import MediaPart
from pythia.interaction import Message
from pythia.interaction import ModelAuthenticationError
from pythia.interaction import ModelConfigurationError
from pythia.interaction import ModelContextWindowError
from pythia.interaction import ModelRateLimitError
from pythia.interaction import ModelRefusal
from pythia.interaction import ModelResponseError
from pythia.interaction import ModelSampleBoundary
from pythia.interaction import ModelThinkingBindingError
from pythia.interaction import ModelTimeoutError
from pythia.interaction import ModelTransportError
from pythia.interaction import OpaqueCompaction
from pythia.interaction import Reasoning
from pythia.interaction import RetryState
from pythia.interaction import SampleParams
from pythia.interaction import TextPart
from pythia.interaction import ToolCall
from pythia.interaction import ToolResult
from pythia.interaction import ToolSpec
from pythia.interaction import cli
from pythia.interaction.gemini_interactions import GeminiInteractionsEndpoint
from pythia.interaction.gemini_interactions import GeminiInteractionsModel
from pythia.interaction.gemini_interactions import THOUGHT_ENVELOPE
from pythia.interaction.gemini_interactions import _encode_context
from pythia.interaction.gemini_legacy import GeminiLegacyModel
from pythia.interaction.model_catalog import BUILTIN_MODEL_CATALOG
from pythia.interaction.model_catalog import GEMINI_INTERACTIONS_API_URL
from pythia.interaction.model_config import build_model


class _Response:
    def __init__(self, payload: Any, *, status: int = 200, headers=None):
        self.status, self.headers, self.payload = status, dict(headers or {}), payload
        self.closed = False

    def read(self) -> bytes:
        return self.payload if isinstance(self.payload, bytes) else json.dumps(self.payload).encode()

    def close(self) -> None:
        self.closed = True


class _Opener:
    """Answers each request with the next scripted response or error."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, request, *, timeout):
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    def body(self, index: int = -1) -> dict:
        return json.loads(self.requests[index].data)


def _http_error(status, body, headers=None):
    return urllib.error.HTTPError(GEMINI_INTERACTIONS_API_URL, status, "error", headers or {},
                                  io.BytesIO(json.dumps(body).encode()))


def _model(opener, name="gemini-3.8-flash", api="gemini", **bind):
    binding = BUILTIN_MODEL_CATALOG.bind(api, name, endpoint_auth="supplied", **bind)
    return GeminiInteractionsModel(GeminiInteractionsEndpoint(binding=binding, api_key="key-1"),
                                   opener=opener, retry_sleep=lambda seconds: None)


TOOLS = (ToolSpec("run_command", "Run a command.", {
    "type": "object", "properties": {"cmd": {"type": "string"}},
    "required": ["cmd"], "additionalProperties": False,
}),)
NO_RETRY = SampleParams(transient_retries=0)
TOOL_STEP = {"status": "requires_action", "steps": [
    {"type": "thought", "signature": "U0lHMQ==", "summary": [{"type": "text", "text": "**Plan**"}]},
    {"type": "function_call", "id": "call_1", "name": "run_command", "arguments": {"cmd": "ls a", "z": 1, "a": 2}},
    {"type": "function_call", "id": "call_2", "name": "run_command", "arguments": {"cmd": "ls b"}},
], "usage": {"total_input_tokens": 100, "total_cached_tokens": 40, "total_output_tokens": 10,
             "total_thought_tokens": 5, "total_tool_use_tokens": 0, "total_tokens": 115}}
ANSWER = {"status": "completed", "steps": [
    {"type": "thought", "signature": "U0lHMg=="},
    {"type": "model_output", "content": [{"type": "text", "text": "a has "}, {"type": "text", "text": "a.txt."}]},
]}


def _context(*items):
    return InteractionContext([Init(model="m"), Instructions("Be brief."), Message("user", "list"), *items])


def _thought(signature, *summary):
    return Reasoning(content="", summary=summary, encrypted_content=THOUGHT_ENVELOPE + signature)


class RequestTests(unittest.TestCase):
    def test_a_stateless_interaction_with_the_key_in_a_header(self):
        opener = _Opener(_Response(ANSWER))
        _model(opener).sample(_context(), tools=TOOLS, sample_params=NO_RETRY)
        request = opener.requests[0]
        self.assertEqual(request.full_url, GEMINI_INTERACTIONS_API_URL)
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("X-goog-api-key"), "key-1")
        self.assertNotIn("key-1", request.full_url)
        self.assertIsNone(request.get_header("Api-revision"))
        body = opener.body()
        self.assertEqual(body["model"], "gemini-3.8-flash")
        self.assertIs(body["store"], False)
        self.assertEqual(body["system_instruction"], "Be brief.")
        self.assertEqual(body["tools"], [{
            "type": "function", "name": "run_command", "description": "Run a command.",
            "parameters": TOOLS[0].parameters,
        }])
        self.assertEqual(body["input"], [{"type": "user_input", "content": [{"type": "text", "text": "list"}]}])
        # sgl-eval's least-restrictive override, for every adjustable category.
        self.assertEqual(body["safety_settings"], [
            {"type": category, "threshold": "off"} for category in
            ("harassment", "hate_speech", "sexually_explicit", "dangerous_content", "jailbreak")])
        self.assertNotIn("generation_config", body)

    def test_system_texts_join_and_tools_are_omitted_without_tools(self):
        context = InteractionContext([Init(model="m"), Instructions("One."), Message("developer", "Two."),
                                      Message("user", "hi")])
        opener = _Opener(_Response(ANSWER))
        _model(opener).sample(context, tools=(), sample_params=NO_RETRY)
        self.assertEqual(opener.body()["system_instruction"], "One.\n\nTwo.")
        self.assertNotIn("tools", opener.body())

    def test_presets_ask_for_summaries_and_their_level(self):
        opener = _Opener(_Response(ANSWER))
        _model(opener, "gemini-4-neon-xhigh").sample(
            _context(), tools=(), sample_params=SampleParams(max_output_tokens=900, transient_retries=0))
        self.assertEqual(opener.body()["model"], "gemini-4-neon")
        self.assertEqual(opener.body()["generation_config"], {
            "max_output_tokens": 900, "thinking_summaries": "auto", "thinking_level": "xhigh"})

    def test_a_round_trip_sends_thoughts_calls_and_results_back(self):
        model = _model(_Opener(_Response(TOOL_STEP)))
        context = _context()
        sample = model.sample(context, tools=TOOLS, sample_params=NO_RETRY)
        context.extend(sample.context_items())
        context.extend([ToolResult("call_1", "a.txt"), ToolResult("call_2", " \n", success=False)])
        opener = _Opener(_Response(ANSWER))
        model._opener = opener
        final = model.sample(context, tools=TOOLS, sample_params=NO_RETRY)
        self.assertEqual(opener.body()["input"], [
            {"type": "user_input", "content": [{"type": "text", "text": "list"}]},
            {"type": "thought", "signature": "U0lHMQ==", "summary": [{"type": "text", "text": "**Plan**"}]},
            # The model's key order, kept.
            {"type": "function_call", "id": "call_1", "name": "run_command",
             "arguments": {"cmd": "ls a", "z": 1, "a": 2}},
            {"type": "function_call", "id": "call_2", "name": "run_command", "arguments": {"cmd": "ls b"}},
            {"type": "function_result", "call_id": "call_1", "name": "run_command", "result": "a.txt"},
            # Blank output is "", which the API accepts.
            {"type": "function_result", "call_id": "call_2", "name": "run_command", "result": "",
             "is_error": True},
        ])
        self.assertEqual(final.last_assistant_text, "a has a.txt.")
        self.assertEqual(final.stop_reason, "end_turn")

    def test_other_reasoning_and_empty_answers_are_left_out(self):
        context = InteractionContext([
            Init(model="m"), Message("user", "q1"),
            Reasoning(content="claude's", content_signature="signed"),
            Reasoning(content="", summary=("legacy",), encrypted_content="gemini.thought_signature.v1:LEGACY"),
            Reasoning(content="", encrypted_content="gAAAA-openai"),
            Reasoning(content="", summary=("unsigned",)),
            Message("assistant", "answer one"), ModelSampleBoundary(),
            Message("user", "q2"),
            # An empty answer, which the turn loop retried: its thought goes too.
            _thought("EMPTY", "only thinking"), Message("assistant", ""), ModelSampleBoundary(),
            # A steer after the retry.
            Message("user", "q3"),
        ])
        opener = _Opener(_Response(ANSWER))
        _model(opener).sample(context, tools=(), sample_params=NO_RETRY)
        self.assertEqual(opener.body()["input"], [
            {"type": "user_input", "content": [{"type": "text", "text": "q1"}]},
            {"type": "model_output", "content": [{"type": "text", "text": "answer one"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "q2"}]},
            {"type": "user_input", "content": [{"type": "text", "text": "q3"}]},
        ])

    def test_images_go_inline_and_urls_are_refused(self):
        image = Message("user", (TextPart("color?"), MediaPart("data:image/png;base64,iVBORw0KGgo=")))
        opener = _Opener(_Response(ANSWER))
        _model(opener).sample(InteractionContext([Init(model="m"), image]), tools=(), sample_params=NO_RETRY)
        self.assertEqual(opener.body()["input"][0]["content"], [
            {"type": "text", "text": "color?"},
            {"type": "image", "data": "iVBORw0KGgo=", "mime_type": "image/png"},
        ])
        url = Message("user", (TextPart("see"), MediaPart("https://example.test/a.png")))
        with self.assertRaisesRegex(ModelConfigurationError, "inline only"):
            _model(_Opener()).sample(InteractionContext([Init(model="m"), url]), tools=(), sample_params=NO_RETRY)

    def test_items_that_cannot_be_encoded_are_refused(self):
        for items, pattern in (
                ([Message("user", "hi"), Message("system", "late")], "appears after"),
                ([Message("user", "hi"), OpaqueCompaction("x", protocol="messages")], "OpaqueCompaction")):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ModelConfigurationError, pattern):
                _model(_Opener())._build_request_payload(
                    InteractionContext([Init(model="m"), *items]), (), None)
        # A context never has one; the encoder checks all the same.
        with self.assertRaisesRegex(ModelConfigurationError, "no call before it"):
            _encode_context([Message("user", "hi"), ToolResult("nowhere", "x")])

    def test_extensions_merge_into_generation_config_and_replace_safety_settings(self):
        extra = {"generation_config": {"thinking_level": "low"},
                 "safety_settings": [{"type": "harassment", "threshold": "block_only_high"}],
                 "service_tier": "flex"}
        body = _model(_Opener())._build_request_payload(
            _context(), (), SampleParams(temperature=0.5, extra=extra))
        self.assertEqual(body["generation_config"], {"temperature": 0.5, "thinking_level": "low"})
        self.assertEqual(body["safety_settings"], extra["safety_settings"])
        self.assertEqual(body["service_tier"], "flex")
        with self.assertRaisesRegex(ModelConfigurationError, "typed sample params: temperature"):
            _model(_Opener())._build_request_payload(
                _context(), (), SampleParams(extra={"generation_config": {"temperature": 1}}))
        for reserved in ("store", "previous_interaction_id", "background", "system_instruction"):
            with self.subTest(reserved=reserved), self.assertRaises(ModelConfigurationError):
                _model(_Opener())._build_request_payload(_context(), (), SampleParams(extra={reserved: 1}))
        # Every API's own fields are refused sooner, by SampleParams itself.
        for reserved in ("input", "model", "tools"):
            with self.subTest(reserved=reserved), self.assertRaises(ValueError):
                SampleParams(extra={reserved: 1})


class ResponseTests(unittest.TestCase):
    def sample(self, payload, context=None):
        return _model(_Opener(_Response(payload))).sample(
            context or _context(), tools=TOOLS, sample_params=NO_RETRY)

    def test_steps_become_items_and_usage_counts_thoughts_as_output(self):
        sample = self.sample(TOOL_STEP)
        thought, first, second = sample.items
        self.assertEqual(thought, Reasoning(content="", summary=("**Plan**",),
                                            encrypted_content=THOUGHT_ENVELOPE + "U0lHMQ=="))
        self.assertEqual((first.call_id, first.arguments_json), ("call_1", '{"cmd":"ls a","z":1,"a":2}'))
        self.assertEqual(second.call_id, "call_2")
        self.assertEqual(sample.stop_reason, "tool_use")
        self.assertEqual((sample.usage.input_tokens, sample.usage.output_tokens, sample.usage.total_tokens,
                          sample.usage.cached_input_tokens), (100, 15, 115, 40))

    def test_statuses(self):
        self.assertEqual(self.sample(ANSWER).stop_reason, "end_turn")
        # NB 20261127: an incomplete interaction may come without steps.
        incomplete = self.sample({"status": "incomplete", "continuation_token": "token"})
        self.assertEqual((incomplete.stop_reason, incomplete.items),
                         ("max_tokens", (Message("assistant", ""),)))
        for payload, pattern in (
                ({"status": "incomplete", "steps": TOOL_STEP["steps"]}, "output limit after function calls"),
                ({"status": "requires_action", "steps": ANSWER["steps"]}, "no function call"),
                ({"status": "requires_continuation", "steps": []}, "unsupported status"),
                ({"steps": []}, "no status"),
                ({"status": "completed", "steps": [{"type": "future_server_step", "id": "g"}]},
                 "unsupported Gemini step"),
                ({"status": "completed", "steps": [{"type": "model_output", "content": [
                    {"type": "image", "data": "x"}]}]}, "unsupported content"),
                ({"status": "completed", "steps": [{"type": "thought"}]}, "no signature"),
                ({"status": "failed", "errors": [{"code": "malformed_function_call"}]},
                 r"failed \(malformed_function_call\)")):
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ModelResponseError, pattern) as caught:
                    self.sample(payload)
                self.assertIs(caught.exception.retry_state, RetryState.ELIGIBLE)

    def test_a_blocked_failed_interaction_is_a_refusal(self):
        with self.assertRaises(ModelRefusal) as caught:
            self.sample({"status": "failed", "errors": [{"code": "https://errors.test/safety"}]})
        self.assertEqual(caught.exception.category, "safety")
        self.assertEqual(caught.exception.failure.category, "refusal")
        self.assertIs(caught.exception.retry_state, RetryState.ELIGIBLE)

    def test_a_call_id_the_context_already_has_is_replaced(self):
        context = _context(ToolCall("run_command", "call_1", "{}"), ToolResult("call_1", "x"))
        sample = self.sample(TOOL_STEP, context)
        self.assertTrue(sample.tool_calls[0].call_id.startswith("gemini_call_"))
        self.assertEqual(sample.tool_calls[1].call_id, "call_2")


class ErrorTests(unittest.TestCase):
    def fail_with(self, error_type, *responses, params=NO_RETRY, env=False):
        binding = BUILTIN_MODEL_CATALOG.bind(
            "gemini", "gemini-3.8-flash", endpoint_auth="env:GEMINI_API_KEY" if env else "supplied")
        model = GeminiInteractionsModel(GeminiInteractionsEndpoint(binding=binding, api_key="key-1"),
                                        opener=_Opener(*responses), retry_sleep=lambda seconds: None)
        with self.assertRaises(error_type) as caught:
            model.sample(_context(), tools=(), sample_params=params)
        return caught.exception

    def test_a_bad_key_is_an_authentication_error(self):
        # NB 20261127: a google.rpc body in a list, and HTTP 400, not 401.
        body = [{"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "API key not valid.",
                           "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo",
                                        "reason": "API_KEY_INVALID"}]}}]
        error = self.fail_with(ModelAuthenticationError, _http_error(400, body), env=True)
        self.assertEqual((error.failure.error_code, error.failure.http_status, error.failure.auth_source),
                         ("API_KEY_INVALID", 400, "environment"))
        self.assertIn("update it and restart", error.failure.message)
        self.assertEqual(error.retry_class, "auth")
        error = self.fail_with(ModelAuthenticationError, _http_error(
            401, {"error": {"code": "authentication", "message": "x"}}))
        self.assertEqual(error.failure.error_code, "authentication")

    def test_rate_limits_say_whether_a_quota_is_spent(self):
        error = self.fail_with(ModelRateLimitError, _http_error(
            429, {"error": {"code": "quota_exceeded", "message": "x"}}, {"Retry-After": "7"}))
        self.assertEqual((error.failure.message, error.retry_after_seconds),
                         ("Gemini Interactions HTTP 429: quota exceeded", 7.0))
        error = self.fail_with(ModelRateLimitError, _http_error(
            429, {"error": {"code": "rate_limit_exceeded", "message": "x"}}))
        self.assertTrue(error.failure.message.endswith("rate limited"))

    def test_signature_errors_bind_thinking(self):
        # NB 20261127: invalid_request, not missing_thought_signature; either binds.
        for body in ({"error": {"code": "invalid_request", "message":
                                "Function call is missing a thought_signature in functionCall parts."}},
                     {"error": {"code": "missing_thought_signature", "message": "x"}}):
            with self.subTest(code=body["error"]["code"]):
                error = self.fail_with(ModelThinkingBindingError, _http_error(400, body))
                self.assertEqual(error.failure.category, "thinking_binding")

    def test_a_blocked_request_is_a_refusal(self):
        error = self.fail_with(ModelRefusal, _http_error(
            400, {"error": {"code": "safety", "message": "Request blocked"}}))
        self.assertEqual((error.kind, error.category), ("blocked", "safety"))
        self.assertEqual((error.failure.category, error.failure.http_status), ("refusal", 400))
        self.assertIs(error.retry_state, RetryState.ELIGIBLE)

    def test_other_failures_keep_their_retry_class(self):
        error = self.fail_with(ModelContextWindowError, _http_error(400, {"error": {
            "code": "invalid_request", "message": "The input token count exceeds the maximum number of tokens."}}))
        self.assertEqual(error.failure.category, "context_window")
        # NB 20261127: not_found, not model_not_found; not retried either way.
        error = self.fail_with(ModelTransportError, _http_error(
            404, {"error": {"code": "not_found", "message": "Model not found"}}))
        self.assertEqual((error.retry_class, error.failure.error_code), ("error", "not_found"))
        error = self.fail_with(ModelTransportError, _http_error(
            503, {"error": {"code": "service_unavailable", "message": "high demand"}}))
        self.assertEqual(error.retry_class, "transient")
        error = self.fail_with(ModelTimeoutError, urllib.error.URLError(socket.timeout("timed out")))
        self.assertEqual(error.failure.category, "request_timeout")

    def test_direct_callers_retry_transient_failures_after_retry_after(self):
        waits = []
        binding = BUILTIN_MODEL_CATALOG.bind("gemini", "gemini-3.8-flash", endpoint_auth="supplied")
        opener = _Opener(_http_error(503, {"error": {"code": "service_unavailable", "message": "x"}},
                                     {"Retry-After": "30"}), _Response(ANSWER))
        model = GeminiInteractionsModel(GeminiInteractionsEndpoint(binding=binding, api_key="key-1"),
                                        opener=opener, retry_sleep=waits.append)
        sample = model.sample(_context(), tools=(), sample_params=SampleParams(transient_retries=1))
        self.assertEqual((sample.request_attempts, sample.recovery, waits), (2, ("http_503_retry",), [30.0]))


class FrontendTests(unittest.TestCase):
    def test_the_cli_builds_either_gemini_adapter(self):
        parser = cli._build_parser()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "key-1"}):
            for flags, model_type, api, model_name, extra in (
                    (["--endpoint-api", "gemini", "--model", "gemini-3.8-flash"],
                     GeminiInteractionsModel, "gemini-interactions", "gemini-3.8-flash", {}),
                    (["--model", "gemini-4-hydrogen-xhigh"], GeminiInteractionsModel, "gemini-interactions",
                     "gemini-4-hydrogen", {"thinking_summaries": "auto", "thinking_level": "xhigh"}),
                    (["--model", "gemini-4-helium"], GeminiInteractionsModel, "gemini-interactions",
                     "gemini-helium", {"thinking_summaries": "auto"}),
                    (["--model", "gemini-4-helium-minimal"], GeminiInteractionsModel, "gemini-interactions",
                     "gemini-helium", {"thinking_summaries": "auto", "thinking_level": "minimal"}),
                    (["--model", "gemini-helium-xhigh"], GeminiInteractionsModel, "gemini-interactions",
                     "gemini-helium", {"thinking_summaries": "auto", "thinking_level": "xhigh"}),
                    (["--endpoint-api", "gemini-legacy", "--model", "gemini-4-hydrogen"],
                     GeminiLegacyModel, "gemini-legacy", "gemini-4-hydrogen", {}),
                    (["--endpoint-api", "gemini-legacy", "--model", "gemini-4-helium"],
                     GeminiLegacyModel, "gemini-legacy", "gemini-4-helium", {})):
                with self.subTest(flags=flags):
                    model = build_model(parser.parse_args(flags))
                    self.assertIsInstance(model, model_type)
                    self.assertEqual((model.binding.api, model.endpoint.model), (api, model_name))
                    self.assertEqual(model.endpoint.api_key, "key-1")
                    self.assertEqual(dict(model.binding.extra_sample_params.get("generation_config", {})),
                                     extra)
                    config = InteractionConfig.from_model(model)
                    self.assertEqual(config.get("timeouts_request_seconds"),
                                     model.endpoint.request_timeout_seconds)
            with self.assertRaisesRegex(ValueError, "--model is required"):
                build_model(parser.parse_args(["--endpoint-api", "gemini"]))
        with mock.patch.dict(os.environ, {}, clear=True), \
                self.assertRaisesRegex(ValueError, "credential is unavailable"):
            build_model(parser.parse_args(["--model", "gemini-4-neon"]))


if __name__ == "__main__":
    unittest.main()
