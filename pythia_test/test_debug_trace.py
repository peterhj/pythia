"""--debug-trace: verbatim, append-only request/response logs next to the save."""

from __future__ import annotations

import asyncio
import base64
from contextlib import redirect_stderr, redirect_stdout
import http.server
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import urllib.error
import urllib.request

from pythia.interaction import (
    CODEX_RESPONSES_API_URL, ChatCompletionsModel, CodexAuth, Environment, Init,
    InteractionContext, Message, MessagesModel, ModelError, ModelTransportError,
    PiCompactor, ResponsesOpaqueCompactor, ToolCall, ToolResult, cli,
    codex_quota, load_interaction_save,
)
from pythia.interaction import InteractionSaveWriter
from pythia.interaction import CommandRuntime, create_exec_command_tool
from pythia.interaction import _debug_trace
from pythia.interaction._account_http import AccountServiceError
from pythia.interaction._cli_save import full_log_path
from pythia.interaction._request_gate import cancellable_urlopen
from pythia.interaction._debug_trace import (
    DebugTrace, TracingOpener, debug_trace_paths, trace_operation,
)
from pythia.interaction.loop import TurnHost, kernel
from pythia.interaction.user_tools import UserToolIntent
from pythia_test.interaction_helpers import (
    chat_endpoint, codex_model, messages_endpoint, responses_endpoint,
)
from pythia_test.test_interaction_cli import _Model, _answer
from pythia_test.test_responses import (
    _FailingSSEResponse, _FakeSSEResponse, _ScriptedOpener, _account_id_token,
    _compaction_event, _completed_event, _http_error as _codex_http_error,
    _message_event,
)


TIMESTAMP = r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z$"
CHAT_OK = {"choices": [{"finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Hello."}}]}
MESSAGES_OK = {"type": "message", "role": "assistant", "stop_reason": "end_turn",
               "content": [{"type": "text", "text": "Done."}],
               "usage": {"input_tokens": 1, "output_tokens": 1}}
CHAT_URL = "http://127.0.0.1:9/v1/chat/completions"


def _rows(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _http_error(url, status, body=b"", headers=None):
    return urllib.error.HTTPError(url, status, "HTTP failure", dict(headers or {}), io.BytesIO(body))


class _JSONResponse:
    def __init__(self, payload, *, status=200, headers=None):
        self.status = status
        self.headers = dict({"Content-Type": "application/json"} if headers is None else headers)
        self.body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.closed = False

    def read(self, *args):
        return self.body

    def close(self):
        self.closed = True


class _AccountResponse(io.BytesIO):
    status = 200


class _SizelessResponse:
    """A response whose read() takes no size, like small adapter-test fakes."""

    def __init__(self, status, body):
        self.status = status
        self.headers = {}
        self.body = body

    def read(self):
        return self.body

    def close(self):
        pass


class _ScriptedHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        status, headers, body = self.server.script.pop(0)
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Server:
    """A loopback server replaying scripted (status, headers, body) responses."""

    def __init__(self, test, *script):
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ScriptedHandler)
        self.httpd.script = list(script)
        thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        thread.start()
        test.addCleanup(thread.join, 5)
        test.addCleanup(self.httpd.server_close)
        test.addCleanup(self.httpd.shutdown)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"


class _TraceTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.save = self.root / "session.jsonl"
        self.trace = DebugTrace.open(self.save)
        self.context = InteractionContext((Init("session-1"), Message("user", "hello")))

    def pairs(self):
        """Return (request, response) rows in request order, checking pairing."""
        requests = _rows(self.trace.request_path)
        responses = _rows(self.trace.response_path)
        self.assertEqual(len({row["id"] for row in requests}), len(requests))
        self.assertEqual(sorted(row["id"] for row in requests),
                         sorted(row["id"] for row in responses))
        by_id = {row["id"]: row for row in responses}
        for request in requests:
            response = by_id[request["id"]]
            self.assertEqual(request["type"], "http_request")
            self.assertEqual(response["type"], "http_response")
            for key in ("op", "retry", "t0", "method", "url"):
                self.assertEqual(response[key], request[key])
            self.assertRegex(request["t0"], TIMESTAMP)
            self.assertRegex(response["t1"], TIMESTAMP)
            self.assertLessEqual(request["t0"], response["t1"])
        return [(request, by_id[request["id"]]) for request in requests]

    def chat_model(self, *outcomes, api_key=None):
        inner = _ScriptedOpener(*outcomes)
        model = ChatCompletionsModel(
            chat_endpoint(api_url="http://127.0.0.1:9", api_key=api_key),
            opener=self.trace.opener(inner),
            retry_sleep=lambda _delay: None,
        )
        return model, inner

    def codex(self, *outcomes):
        inner = _ScriptedOpener(*outcomes)
        model = codex_model(
            responses_endpoint(
                api_url=CODEX_RESPONSES_API_URL, model="codex-test",
                bearer_token="FAKE-BEARER", account_id="account-1", api_provider="codex",
            ),
            opener=self.trace.opener(inner),
            retry_sleep=lambda _delay: None,
        )
        return model, inner


class TraceFileTests(unittest.TestCase):
    def test_paths_replace_the_save_extension_with_trace_suffixes(self):
        for save, stem in (
            ("/work/review.jsonl", "/work/review"),
            ("/work/review.json", "/work/review"),
            ("/work/review", "/work/review"),  # No extension: the suffixes are appended.
            ("/work/run.2026-10-01.jsonl", "/work/run.2026-10-01"),  # Only the last one.
            ("logs/review.jsonl", "logs/review"),
        ):
            with self.subTest(save=save):
                self.assertEqual(
                    debug_trace_paths(save),
                    (Path(stem + ".trace.req.jsonl"), Path(stem + ".trace.res.jsonl")),
                )

    def test_open_creates_private_logs_and_never_truncates(self):
        with tempfile.TemporaryDirectory() as directory:
            save = Path(directory) / "session.jsonl"
            trace = DebugTrace.open(save)
            for path in (trace.request_path, trace.response_path):
                self.assertEqual(path.read_bytes(), b"")
                if os.name == "posix":
                    self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            trace.request_path.write_bytes(b'{"type":"http_request"}\n')
            trace.response_path.write_bytes(b'{"type":"http_resp')  # Crashed mid-line.
            DebugTrace.open(save)
            DebugTrace.open(save)
            self.assertEqual(trace.request_path.read_bytes(), b'{"type":"http_request"}\n')
            self.assertEqual(trace.response_path.read_bytes(), b'{"type":"http_resp\n')

    def test_non_regular_destination_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            save = Path(directory) / "session.jsonl"
            debug_trace_paths(save)[1].mkdir()
            with self.assertRaisesRegex(ValueError, "regular file"):
                DebugTrace.open(save)


class TraceFailureTests(_TraceTestCase):
    def test_write_failure_disables_tracing_without_changing_the_exchange(self):
        model, inner = self.chat_model(_JSONResponse(CHAT_OK), _JSONResponse(CHAT_OK))
        failure = OSError(28, "No space left on device")
        with mock.patch.object(_debug_trace, "_private_opener", side_effect=failure):
            with trace_operation("sample"):
                self.assertEqual(model.sample(self.context).last_assistant_text, "Hello.")
        warning = self.trace.take_warning()
        self.assertIn("debug trace disabled", warning)
        self.assertIn("No space left on device", warning)
        self.assertIsNone(self.trace.take_warning())
        self.assertFalse(self.trace.enabled)
        with trace_operation("sample"):
            self.assertEqual(model.sample(self.context).last_assistant_text, "Hello.")
        self.assertEqual(len(inner.calls), 2)
        self.assertEqual(self.trace.request_path.read_bytes(), b"")
        self.assertEqual(self.trace.response_path.read_bytes(), b"")

    def test_exchanges_outside_an_operation_have_null_op_and_retry(self):
        model, _ = self.chat_model(_JSONResponse(CHAT_OK))
        model.sample(self.context)
        [(request, _)] = self.pairs()
        self.assertIsNone(request["op"])
        self.assertIsNone(request["retry"])


class EventTraceTests(unittest.TestCase):
    def test_incremental_bytes_explicit_scope_and_append(self):
        with tempfile.TemporaryDirectory() as root:
            save = Path(root) / 'ctx.jsonl'
            trace = DebugTrace.open(save, events=True, context_id=1, role='main')
            try:
                with trace.operation('compact', context_revision=12):
                    scope = _debug_trace.capture_trace_scope()
                    thread = threading.Thread(target=lambda: trace.event('native', scope=scope, data=b'\xff\x00'))
                    thread.start(); thread.join()
            finally:
                trace.close()
            rows = _rows(trace.event_path)
            self.assertEqual([r['sequence'] for r in rows], [1, 2, 3])
            self.assertEqual(base64.b64decode(rows[1]['payload_base64']), b'\xff\x00')
            self.assertEqual(rows[1]['op'], 'compact')
            self.assertEqual(rows[1]['context_revision'], 12)
            self.assertTrue(all(r['operation_id'] == rows[0]['operation_id'] for r in rows))
            self.assertFalse(trace._writer.is_alive())
            data = trace.event_path.read_bytes()
            other = DebugTrace.open(save, events=True)
            other.event('new_run'); other.close()
            self.assertTrue(trace.event_path.read_bytes().startswith(data))
            self.assertNotEqual(_rows(trace.event_path)[-1]['run_id'], rows[0]['run_id'])

    def test_a_tool_call_operation_records_the_call_and_its_wait(self):
        with tempfile.TemporaryDirectory() as root:
            debug = DebugTrace.open(Path(root) / 'ctx.jsonl', events=True)

            class Host(TurnHost):
                def append(self, context, items):
                    pass

                def show(self, items):
                    pass

                def trace(self, op, **tags):
                    return debug.operation(op, **tags)
            call = ToolCall(name='exec_command', call_id='c1',
                            arguments_json=json.dumps({'cmd': 'true', 'yield_time_ms': 20_000}))
            try:
                with CommandRuntime(root) as runtime:
                    environment = Environment((create_exec_command_tool(runtime, timeout_seconds=5.0),))
                    kernel.run_tool_calls([], environment, (call,), Host(),
                                          results_due=time.monotonic() + 1.0)
            finally:
                debug.close()
            rows = [r for r in _rows(debug.event_path) if r.get('op') == 'tool_call']
            self.assertEqual([r['type'] for r in rows], ['operation_begin', 'operation_end'])
            begin, end = rows
            self.assertEqual((end['call_id'], end['tool']), ('c1', 'exec_command'))
            self.assertTrue(0 < end['results_due_in_seconds'] <= 1.0, end)
            self.assertNotIn('wait_seconds', begin)  # added while the call ran
            self.assertEqual((end['wait_requested_seconds'], end['wait_limited_by']),
                             (20.0, 'results_due'))
            self.assertTrue(0 < end['wait_seconds'] <= 1.0, end)
            self.assertIsNone(end['exception_type'])

    @unittest.skipUnless(os.name == 'posix', 'POSIX private-file and symlink policy')
    def test_unsafe_existing_trace_files_are_not_chmodded_or_followed(self):
        with tempfile.TemporaryDirectory() as root:
            save = Path(root) / 'ctx.jsonl'
            request = debug_trace_paths(save)[0]
            target = Path(root) / 'target'
            target.write_text('unchanged')
            request.symlink_to(target)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                DebugTrace.open(save)
            self.assertEqual(target.read_text(), 'unchanged')
            request.unlink()
            request.write_text('public')
            if os.name == 'posix':
                os.chmod(request, 0o644)
                with self.assertRaisesRegex(ValueError, 'private'):
                    DebugTrace.open(save)
                self.assertEqual(request.stat().st_mode & 0o777, 0o644)

    def test_bounded_queue_does_not_wait_for_disk_and_warns_once(self):
        with tempfile.TemporaryDirectory() as root:
            trace = DebugTrace.open(Path(root) / 'ctx.jsonl', events=True)
            entered, release = threading.Event(), threading.Event()
            real_open = _debug_trace._private_opener
            def blocked(path, flags):
                if Path(path) == trace.event_path:
                    entered.set()
                    release.wait(5)
                return real_open(path, flags)
            try:
                with mock.patch.object(_debug_trace, '_private_opener', side_effect=blocked):
                    trace.event('first')
                    self.assertTrue(entered.wait(2))
                    with mock.patch.object(_debug_trace, 'MAX_EVENT_QUEUE_BYTES', 1):
                        started = time.monotonic()
                        trace.event('second')
                        self.assertLess(time.monotonic() - started, .5)
                    self.assertFalse(trace.enabled)
                    self.assertIn('incomplete', trace.take_warning())
                    self.assertIsNone(trace.take_warning())
                    release.set()
                    trace.close()
            finally:
                release.set(); trace.close()
            self.assertFalse(trace._writer.is_alive())

    def test_event_write_error_is_not_raised_into_the_model(self):
        with tempfile.TemporaryDirectory() as root:
            trace = DebugTrace.open(Path(root) / 'ctx.jsonl', events=True)
            with mock.patch.object(_debug_trace, '_private_opener', side_effect=OSError('disk failure')):
                trace.event('failure')
                trace.close()
            self.assertFalse(trace.enabled)
            self.assertIn('event write failed', trace.take_warning())
            self.assertIsNone(trace.take_warning())

    def test_concurrent_contexts_do_not_share_operation_or_retry_counters(self):
        with tempfile.TemporaryDirectory() as root:
            traces = [DebugTrace.open(Path(root) / f'{i}.jsonl', events=True, run_id='shared-run', context_id=i)
                      for i in (1, 2)]
            barrier = threading.Barrier(2)
            def exchange(trace):
                opener = trace.opener(lambda *_: _JSONResponse(CHAT_OK))
                self.assertIs(trace.opener(opener), opener)  # no double wrapping
                with trace.operation('sample'):
                    barrier.wait(3)
                    for _ in range(2):
                        with opener(urllib.request.Request(CHAT_URL, b'{}')) as response:
                            response.read()
            threads = [threading.Thread(target=exchange, args=(trace,)) for trace in traces]
            try:
                for thread in threads: thread.start()
                for thread in threads: thread.join(5)
                ids = []
                for index, trace in enumerate(traces, 1):
                    requests = _rows(trace.request_path)
                    self.assertEqual([r['retry'] for r in requests], [0, 1])
                    self.assertTrue(all(r['context_id'] == index for r in requests))
                    ids.append(requests[0]['operation_id'])
                self.assertNotEqual(*ids)
            finally:
                for trace in traces: trace.close()


class ModelExchangeTests(_TraceTestCase):
    def test_chat_request_and_response_are_verbatim_including_credentials(self):
        response = _JSONResponse(CHAT_OK, headers={
            "Content-Type": "application/json", "X-Request-Id": "req-1",
        })
        model, inner = self.chat_model(response, api_key="sk-FAKE-SECRET")
        with trace_operation("sample"):
            self.assertEqual(model.sample(self.context).last_assistant_text, "Hello.")
        self.assertTrue(response.closed)
        [(request, reply)] = self.pairs()
        sent, _ = inner.calls[0]
        self.assertEqual((request["op"], request["retry"], request["method"]),
                         ("sample", 0, "POST"))
        self.assertEqual(request["url"], CHAT_URL)
        self.assertEqual(request["payload"], sent.data.decode("utf-8"))
        self.assertIn(["Authorization", "Bearer sk-FAKE-SECRET"], request["headers"])
        self.assertEqual(reply["status"], 200)
        self.assertEqual(reply["headers"], [["Content-Type", "application/json"],
                                            ["X-Request-Id", "req-1"]])
        self.assertEqual(reply["payload"], response.body.decode("utf-8"))
        self.assertIsNone(reply["exception"])

    def test_characters_that_act_on_a_terminal_are_written_as_escapes(self):
        # The payloads stay verbatim as values. In the files, characters that
        # show as nothing or act on a terminal are JSON escapes, so viewing a
        # trace can't drive or garble the terminal.
        text = "rlo\u202e ls\u2028 nel\x85 tag\U000e0041 kept: é"
        body = json.dumps({"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": text}}]}, ensure_ascii=False).encode("utf-8")
        model, inner = self.chat_model(_JSONResponse(body))
        self.context.append(Message("user", text))
        with trace_operation("sample"):
            self.assertEqual(model.sample(self.context).last_assistant_text, text)
        [(request, reply)] = self.pairs()
        sent, _ = inner.calls[0]
        self.assertEqual(request["payload"], sent.data.decode("utf-8"))
        self.assertIn(text, request["payload"])
        self.assertEqual(reply["payload"], body.decode("utf-8"))
        for path in (self.trace.request_path, self.trace.response_path):
            with self.subTest(path=path.name):
                data = path.read_bytes()
                for char in "\u202e\u2028\x85\U000e0041":
                    self.assertNotIn(char.encode(), data)
                self.assertIn(b"rlo\\u202e ls\\u2028 nel\\u0085 tag\\udb40\\udc41 kept: \xc3\xa9", data)

    def test_messages_retry_keeps_the_error_payload_and_headers(self):
        url = "http://127.0.0.1:9/v1/messages"
        error_body = b'{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}'
        inner = _ScriptedOpener(
            _http_error(url, 429, error_body, {"Retry-After": "0"}),
            _JSONResponse(MESSAGES_OK),
        )
        model = MessagesModel(
            messages_endpoint("http://127.0.0.1:9", "model", api_key="FAKE-KEY",
                              max_output_tokens=100),
            opener=self.trace.opener(inner),
            retry_sleep=lambda _delay: None,
        )
        with trace_operation("sample"):
            self.assertEqual(model.sample(self.context).request_attempts, 2)
        (first, first_reply), (second, second_reply) = self.pairs()
        self.assertEqual([first["retry"], second["retry"]], [0, 1])
        self.assertEqual(first["url"], url)
        self.assertEqual(first["payload"], second["payload"])
        self.assertIn(["X-api-key", "FAKE-KEY"], first["headers"])
        self.assertEqual(first_reply["status"], 429)
        self.assertEqual(first_reply["payload"], error_body.decode())
        self.assertEqual(first_reply["headers"], [["Retry-After", "0"]])
        self.assertIsNone(first_reply["exception"])
        self.assertEqual(second_reply["status"], 200)

    def test_connection_failures_are_responses_with_exceptions(self):
        def refused():
            return urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

        model, _ = self.chat_model(refused(), refused(), refused())
        with trace_operation("sample"), self.assertRaises(ModelTransportError):
            model.sample(self.context)
        pairs = self.pairs()
        self.assertEqual([request["retry"] for request, _ in pairs], [0, 1, 2])
        for _, reply in pairs:
            self.assertIsNone(reply["status"])
            self.assertIsNone(reply["headers"])
            self.assertIsNone(reply["payload"])
            self.assertEqual(reply["exception"]["exc_type"], "URLError")
            self.assertIn("Connection refused", reply["exception"]["exc_val"])
            self.assertIn("Traceback", reply["exception"]["exc_tb"])

    def test_non_utf8_payloads_are_recorded_as_base64(self):
        body = b"\xff\xfe<html>proxy error</html>"
        model, _ = self.chat_model(_http_error(CHAT_URL, 400, body))
        with trace_operation("sample"), self.assertRaises(ModelTransportError):
            model.sample(self.context)
        [(_, reply)] = self.pairs()
        self.assertEqual(reply["status"], 400)
        self.assertIsNone(reply["payload"])
        self.assertEqual(base64.b64decode(reply["payload_base64"]), body)

    def test_outcomes_match_untraced_runs(self):
        context_window = b'{"error":{"message":"maximum context length exceeded"}}'

        def outcomes(wrap):
            results = []
            for outcome in (_JSONResponse(CHAT_OK), _http_error(CHAT_URL, 400, context_window)):
                model = ChatCompletionsModel(
                    chat_endpoint(api_url="http://127.0.0.1:9"),
                    opener=wrap(_ScriptedOpener(outcome)),
                    retry_sleep=lambda _delay: None,
                )
                try:
                    sample = model.sample(self.context)
                except ModelError as exc:
                    results.append((type(exc), str(exc), exc.failure))
                else:
                    results.append((sample.items, sample.usage,
                                    sample.request_attempts, sample.recovery))
            return results

        untraced = outcomes(lambda inner: inner)
        with trace_operation("sample"):
            traced = outcomes(self.trace.opener)
        self.assertEqual(traced, untraced)
        self.assertEqual(traced[1][2].category, "context_window")
        self.assertEqual(len(self.pairs()), 2)


class CodexExchangeTests(_TraceTestCase):
    def test_event_stream_is_recorded_as_consumed(self):
        response = _FakeSSEResponse(_message_event(0, "OK"), _completed_event(),
                                    headers={"x-codex-turn-state": "state-1"})
        model, inner = self.codex(response)
        with trace_operation("sample"):
            self.assertEqual(model.sample(self.context).last_assistant_text, "OK")
        self.assertTrue(response.closed)
        [(request, reply)] = self.pairs()
        sent, _ = inner.calls[0]
        self.assertEqual(request["url"], sent.full_url)
        self.assertEqual(request["payload"], sent.data.decode("utf-8"))
        self.assertIn(["Authorization", "Bearer FAKE-BEARER"], request["headers"])
        self.assertIn(["Chatgpt-account-id", "account-1"], request["headers"])
        self.assertEqual(reply["status"], 200)
        self.assertEqual(reply["headers"], [["x-codex-turn-state", "state-1"]])
        self.assertEqual(reply["payload"], b"".join(response._lines).decode("utf-8"))

    def test_http_error_body_is_complete_and_the_failure_is_unchanged(self):
        error_json = base64.b64encode(b'{"error":{"code":"token_expired"}}').decode()
        headers = {"x-error-json": error_json, "x-request-id": "req-1", "cf-ray": "ray-1"}
        # Larger than the adapter's 1 MiB error-body read.
        body = json.dumps({"error": {"code": "invalid_request", "message": "bad input"},
                           "padding": "x" * (1 << 20)}).encode()

        def failure(wrap):
            model = codex_model(
                responses_endpoint(
                    api_url=CODEX_RESPONSES_API_URL, model="codex-test",
                    bearer_token="FAKE-BEARER", api_provider="codex",
                ),
                opener=wrap(_ScriptedOpener(_codex_http_error(400, body=body, headers=headers))),
            )
            with self.assertRaises(ModelError) as raised:
                model.sample(self.context)
            return type(raised.exception), str(raised.exception), raised.exception.failure

        untraced = failure(lambda inner: inner)
        with trace_operation("sample"):
            traced = failure(self.trace.opener)
        self.assertEqual(traced, untraced)
        self.assertEqual(traced[2].auth_error_code, "token_expired")
        [(_, reply)] = self.pairs()
        self.assertEqual(reply["status"], 400)
        self.assertEqual(reply["payload"], body.decode())
        self.assertIn(["x-error-json", error_json], reply["headers"])
        self.assertIsNone(reply["exception"])

    def test_in_stream_failure_event_is_captured(self):
        failed = {"type": "response.failed", "response": {
            "error": {"code": "server_error", "message": "The model failed."},
        }}
        model, _ = self.codex(_FakeSSEResponse(_message_event(0, "partial"), failed))
        with trace_operation("sample"), self.assertRaises(ModelError) as raised:
            model.sample(self.context)
        self.assertEqual(raised.exception.failure.category, "response_failed")
        [(_, reply)] = self.pairs()
        self.assertEqual(reply["status"], 200)
        self.assertIn('"type":"response.failed"', reply["payload"])
        self.assertIn("The model failed.", reply["payload"])
        self.assertIsNone(reply["exception"])

    def test_mid_stream_timeout_keeps_the_partial_payload_and_exception(self):
        first = _FailingSSEResponse(_message_event(0, "partial"),
                                    failure=TimeoutError("The read operation timed out"))
        model, _ = self.codex(first, _FakeSSEResponse(_message_event(0, "OK"), _completed_event()))
        with trace_operation("sample"):
            sample = model.sample(self.context)
        self.assertEqual(sample.last_assistant_text, "OK")
        self.assertEqual(sample.recovery, ("stream_timeout_retry",))
        (first_request, first_reply), (second_request, second_reply) = self.pairs()
        self.assertEqual([first_request["retry"], second_request["retry"]], [0, 1])
        self.assertEqual(first_reply["status"], 200)
        self.assertEqual(first_reply["payload"], b"".join(first._lines).decode("utf-8"))
        self.assertEqual(first_reply["exception"]["exc_type"], "TimeoutError")
        self.assertEqual(first_reply["exception"]["exc_val"], "The read operation timed out")
        self.assertIsNone(second_reply["exception"])

    def test_read_fallback_and_non_iterable_bodies_behave_as_untraced(self):
        # The adapter answers a read(size) TypeError with read(); only the
        # last read attempt's failure belongs to the response.
        body = b'{"error":{"message":"overloaded"}}'
        model, _ = self.codex(_SizelessResponse(503, body),
                              _FakeSSEResponse(_message_event(0, "OK"), _completed_event()))
        with trace_operation("sample"):
            self.assertEqual(model.sample(self.context).recovery, ("http_503_retry",))
        (_, first_reply), _ = self.pairs()
        self.assertEqual((first_reply["status"], first_reply["payload"]), (503, body.decode()))
        self.assertIsNone(first_reply["exception"])

        def failure(wrap):
            model = codex_model(
                responses_endpoint(api_url=CODEX_RESPONSES_API_URL, model="codex-test",
                                   bearer_token="FAKE-BEARER", api_provider="codex"),
                opener=wrap(_ScriptedOpener(_SizelessResponse(200, b"{}"))),
            )
            with self.assertRaises(ModelError) as raised:
                model.sample(self.context)
            return type(raised.exception), str(raised.exception)

        untraced = failure(lambda inner: inner)
        self.assertEqual(failure(self.trace.opener), untraced)
        self.assertIn("iterable SSE stream", untraced[1])

    def test_oauth_refresh_is_traced_verbatim_under_its_own_op(self):
        auth_file = self.root / "auth.json"
        auth_file.write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {
            "access_token": "old-token", "refresh_token": "old-refresh",
            "id_token": _account_id_token("account-1"), "account_id": "account-1",
        }}), encoding="utf-8")
        refreshed = json.dumps({
            "access_token": "new-token", "refresh_token": "new-refresh",
            "id_token": _account_id_token("account-1"),
        }).encode("utf-8")
        model = codex_model(
            model="codex-test",
            auth_file=auth_file,
            opener=self.trace.opener(_ScriptedOpener(
                _codex_http_error(401), _codex_http_error(401),
                _FakeSSEResponse(_message_event(0, "refreshed"), _completed_event()),
            )),
            auth_opener=self.trace.opener(
                _ScriptedOpener(_FakeSSEResponse(status=200, body=refreshed)),
                op="auth_refresh",
            ),
            retry_sleep=lambda _delay: None,
        )
        with trace_operation("sample"):
            sample = model.sample(InteractionContext((Message("user", "hello"),)))
        self.assertEqual(sample.recovery,
                         ("credential_reload_unchanged", "http_401_retry", "oauth_refresh"))
        pairs = self.pairs()
        self.assertEqual([(request["op"], request["retry"]) for request, _ in pairs],
                         [("sample", 0), ("sample", 1), ("auth_refresh", 0), ("sample", 2)])
        self.assertEqual([reply["status"] for _, reply in pairs], [401, 401, 200, 200])
        self.assertEqual(
            [dict(request["headers"]).get("Authorization") for request, _ in pairs],
            ["Bearer old-token", "Bearer old-token", None, "Bearer new-token"],
        )
        refresh, refresh_reply = pairs[2]
        self.assertEqual(refresh["method"], "POST")
        self.assertEqual(refresh["url"], "https://auth.openai.com/oauth/token")
        self.assertEqual(json.loads(refresh["payload"])["refresh_token"], "old-refresh")
        self.assertEqual(refresh_reply["payload"], refreshed.decode("utf-8"))


class CompactionTraceTests(_TraceTestCase):
    def test_remote_compaction_requests_are_tagged_compact(self):
        model, _ = self.codex(_FakeSSEResponse(_compaction_event(0, "checkpoint"),
                                               _completed_event()))
        with trace_operation("compact"):
            ResponsesOpaqueCompactor(model).compact(self.context)
        [(request, reply)] = self.pairs()
        self.assertEqual((request["op"], request["retry"]), ("compact", 0))
        self.assertEqual(json.loads(request["payload"])["input"][-1],
                         {"type": "compaction_trigger"})
        self.assertIn(["X-codex-beta-features", "remote_compaction_v2"], request["headers"])
        self.assertEqual(reply["status"], 200)

    def test_pi_summary_requests_are_tagged_compact(self):
        summary = {"choices": [{"finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Summary."}}]}
        model, _ = self.chat_model(_JSONResponse(summary))
        with trace_operation("compact"):
            PiCompactor(model, keep_recent_tokens=0).compact(self.context)
        [(request, reply)] = self.pairs()
        self.assertEqual((request["op"], request["retry"]), ("compact", 0))
        self.assertEqual(json.loads(reply["payload"]), summary)

    def test_split_turn_summary_requests_share_the_compact_tag(self):
        summary = {"choices": [{"finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Summary."}}]}
        model, _ = self.chat_model(_JSONResponse(summary), _JSONResponse(summary))
        self.context.extend((
            Message("assistant", "Earlier answer."),
            Message("user", "Current request."),
            ToolCall("exec_command", "call-1", "{}"),
            ToolResult("call-1", "x" * 400),
        ))
        with trace_operation("compact"):
            PiCompactor(model, keep_recent_tokens=50).compact(self.context)
        # Sequential history and turn-prefix requests: retry counts start order.
        self.assertEqual(
            [(request["op"], request["retry"]) for request, _ in self.pairs()],
            [("compact", 0), ("compact", 1)],
        )


class AccountTraceTests(_TraceTestCase):
    def test_quota_get_is_traced_with_its_method_and_no_payload(self):
        body = json.dumps({"plan_type": "pro"}).encode("utf-8")
        response = _AccountResponse(body)
        with trace_operation("quota"):
            text = codex_quota.query_quota(
                CodexAuth("FAKE_ACCESS", "account-1"), timeout_seconds=5,
                opener=self.trace.opener(mock.Mock(return_value=response)),
            )
        self.assertIn("\nplan: pro\n", text)
        self.assertTrue(response.closed)
        [(request, reply)] = self.pairs()
        self.assertEqual((request["op"], request["retry"], request["method"]),
                         ("quota", 0, "GET"))
        self.assertEqual(request["url"], "https://chatgpt.com/backend-api/wham/usage")
        self.assertIsNone(request["payload"])
        self.assertIn(["Authorization", "Bearer FAKE_ACCESS"], request["headers"])
        self.assertEqual(reply["status"], 200)
        self.assertEqual(reply["payload"], body.decode("utf-8"))

    def test_account_error_bodies_are_captured_although_callers_never_read_them(self):
        body = b'{"detail":"Unauthorized"}'
        error = _http_error("https://chatgpt.com/backend-api/wham/usage", 401, body,
                            {"x-request-id": "req-7"})
        with trace_operation("quota"), self.assertRaises(AccountServiceError) as raised:
            codex_quota.query_quota(CodexAuth("FAKE_ACCESS"),
                                    opener=self.trace.opener(mock.Mock(side_effect=error)))
        self.assertEqual(str(raised.exception), "Account service HTTP 401 (request_id=req-7).")
        [(_, reply)] = self.pairs()
        self.assertEqual(reply["status"], 401)
        self.assertEqual(reply["headers"], [["x-request-id", "req-7"]])
        self.assertEqual(reply["payload"], body.decode("utf-8"))


class LoopbackTraceTests(_TraceTestCase):
    def test_real_urllib_responses_and_errors_are_traced_transparently(self):
        error_body = b'{"error":{"message":"bad request"}}'
        stream = b"".join(_FakeSSEResponse(_message_event(0, "streamed"), _completed_event())._lines)
        server = _Server(
            self,
            (400, [("Content-Type", "application/json"), ("X-Request-Id", "req-400")], error_body),
            (200, [("Content-Type", "application/json")], json.dumps(CHAT_OK).encode()),
            (200, [("Content-Type", "text/event-stream")], stream),
        )
        chat = ChatCompletionsModel(chat_endpoint(api_url=server.url),
                                    opener=self.trace.opener(urllib.request.urlopen),
                                    retry_sleep=lambda _delay: None)
        with trace_operation("sample"), self.assertRaises(ModelTransportError):
            chat.sample(self.context)
        with trace_operation("sample"):
            self.assertEqual(chat.sample(self.context).last_assistant_text, "Hello.")
        codex = codex_model(
            responses_endpoint(api_url=server.url, model="model", bearer_token="token",
                               api_provider="api"),
            opener=self.trace.opener(urllib.request.urlopen),
        )
        with trace_operation("sample"):
            self.assertEqual(codex.sample(self.context).last_assistant_text, "streamed")
        (error_request, error_reply), (_, ok_reply), (stream_request, stream_reply) = self.pairs()
        self.assertEqual(error_request["url"], f"{server.url}/v1/chat/completions")
        self.assertEqual(error_reply["status"], 400)
        self.assertEqual(error_reply["payload"], error_body.decode())
        self.assertIn(["X-Request-Id", "req-400"], error_reply["headers"])
        self.assertEqual(ok_reply["status"], 200)
        self.assertEqual(json.loads(ok_reply["payload"]), CHAT_OK)
        self.assertEqual(stream_request["url"], f"{server.url}/responses")
        self.assertIn(["Content-Type", "text/event-stream"], stream_reply["headers"])
        self.assertEqual(stream_reply["payload"], stream.decode())


class CLITraceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.save = self.root / "session.jsonl"
        # The CLI's traces are in its save's private directory.
        private = self.root / "session._private"
        self.request_log, self.response_log = private / "trace.req.jsonl", private / "trace.res.jsonl"
        self.event_log = private / "trace.events.jsonl"

    def main(self, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main(["--headless", "--cwd", str(self.root), "--save", str(self.save),
                             "--toolset=none", *argv])
        return code, stderr.getvalue()

    def test_flag_is_off_by_default(self):
        self.assertFalse(cli._build_parser().parse_args([]).debug_trace)
        self.assertTrue(cli._build_parser().parse_args(["--debug-trace"]).debug_trace)

    def test_headless_runs_append_both_logs_even_without_resume(self):
        ok = (200, [("Content-Type", "application/json")], json.dumps(CHAT_OK).encode())
        server = _Server(self, ok, ok)
        endpoint = ["--endpoint-api", "chat-completions",
                    "--endpoint-url", f"{server.url}/v1/chat/completions",
                    "--endpoint-auth", "none", "--endpoint-model", "test-model"]
        for prompt in ("first", "second"):
            code, stderr = self.main("--debug-trace", *endpoint, "--resume=False", "--prompt", prompt)
            self.assertEqual(code, 0, stderr)
            self.assertIn(f"Debug trace: {self.request_log} and {self.response_log}", stderr)
            self.assertIn(f"events: {self.event_log} ", stderr)
        requests, responses = _rows(self.request_log), _rows(self.response_log)
        self.assertEqual([json.loads(row["payload"])["messages"][-1]["content"]
                          for row in requests], ["first", "second"])
        self.assertEqual([(row["op"], row["retry"], row["method"]) for row in requests],
                         [("sample", 0, "POST")] * 2)
        self.assertEqual([row["id"] for row in responses], [row["id"] for row in requests])
        self.assertEqual([row["status"] for row in responses], [200, 200])
        # The save was replaced by the second run; the trace kept both.
        saved = load_interaction_save(self.save).items
        self.assertIn(Message("user", "second"), saved)
        self.assertNotIn(Message("user", "first"), saved)
        self.assertIn(Message("assistant", "Hello."), saved)

    def test_unusable_trace_destination_fails_before_the_model_is_built(self):
        self.request_log.parent.mkdir()
        self.request_log.mkdir()
        with mock.patch.object(cli, "build_model") as build:
            code, stderr = self.main("--debug-trace", "--prompt", "hello")
        self.assertEqual(code, 1)
        build.assert_not_called()
        self.assertIn("debug trace destination must be a regular file", stderr)
        self.assertFalse(self.save.exists())
        self.assertFalse(full_log_path(self.save).exists())

    def test_without_the_flag_no_logs_are_created(self):
        model = _Model(self.save, _answer())
        with mock.patch.object(cli, "build_model", side_effect=lambda args: model):
            code, stderr = self.main("--prompt", "hello")
        self.assertEqual(code, 0, stderr)
        self.assertFalse(self.request_log.exists())
        self.assertFalse(self.response_log.exists())
        self.assertNotIn("Debug trace", stderr)

    def test_model_rebuilds_and_account_tools_receive_traced_openers(self):
        trace = DebugTrace.open(self.save)
        args = cli._build_parser().parse_args([])
        with mock.patch.object(cli, "build_model") as build:
            cli._build_model(args, trace)
            cli._build_model(args, None)
        traced, plain = build.call_args_list
        self.assertEqual(plain, mock.call(args))
        self.assertIs(traced.kwargs['trace'], trace)
        from pythia.interaction import model_config
        with mock.patch.object(model_config, 'ChatCompletionsModel') as build:
            model_config.build_model(args, trace=trace)
        opener = build.call_args.kwargs['opener']
        codex_args = cli._build_parser().parse_args([
            '--endpoint-api', 'codex', '--model', 'codex-test',
            '--endpoint-auth', 'supplied', '--endpoint-api-key', 'FAKE-KEY'])
        with mock.patch.object(model_config, 'CodexResponsesModel') as build:
            model_config.build_model(codex_args, trace=trace)
        auth_opener = build.call_args.kwargs['auth_opener']
        self.assertIsInstance(opener, TracingOpener)
        # The adapters' cancellable default underneath (see _request_gate).
        self.assertIs(opener.inner, cancellable_urlopen)
        self.assertIsNone(opener.op)
        self.assertEqual(auth_opener.op, "auth_refresh")
        # Account requests keep their non-redirecting opener underneath.
        self.assertTrue(any(type(handler).__name__ == "_NoRedirect"
                            for handler in auth_opener.inner.__self__.handlers))

        def execute(calls):
            return SimpleNamespace(items=(ToolResult(calls[0].call_id, "snapshot"),))

        state = cli._UIState(headless=True, trace=trace)
        with mock.patch.object(cli, "create_user_environment") as create:
            create.return_value.execute_tool_calls.side_effect = execute
            asyncio.run(cli._user_tool(
                UserToolIntent("quota", "{}"), None, InteractionContext((Init(model="m"),)),
                state, InteractionSaveWriter(self.save), args, Environment(), mock.Mock(),
            ))
        account_opener = create.call_args.kwargs["opener"]
        self.assertIsInstance(account_opener, TracingOpener)
        self.assertIsNone(account_opener.op)
        self.assertEqual(type(account_opener.inner.__self__).__name__, "OpenerDirector")

    def test_trace_failure_is_reported_once_as_a_notice(self):
        trace = DebugTrace.open(self.save)
        state = cli._UIState(headless=True, trace=trace)
        trace._fail("Warning: debug trace disabled; could not write X: boom")
        with redirect_stderr(io.StringIO()) as stderr:
            for _ in range(2):
                with cli._traced_operation(state, "sample"):
                    pass
        self.assertEqual(stderr.getvalue().count("debug trace disabled"), 1)


if __name__ == "__main__":
    unittest.main()
