"""All-Python fixtures: never download, discover, or execute Claude."""
import concurrent.futures
from dataclasses import replace
import json
import http.client
import socket
import os
import re
import signal
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from pythia.interaction.claude_relay import ClaudeRelayEndpoint, ClaudeRelayModel
from pythia.interaction.claude_relay import _model as relay_model
from pythia.interaction.context import InteractionContext
from pythia.interaction.default_environment import DefaultEnvironment
from pythia.interaction.environment import ToolSpec
from pythia.interaction.items import Instructions, Message, ToolCall, ToolResult, Tools, SampleMetadata, ModelSampleBoundary, ContextPrefix
from pythia.interaction.loop import TurnHost, run_turn
from pythia.interaction.model import ModelError, ModelConfigurationError, RetryState, SampleParams, TokenUsage
from pythia.interaction.claude_relay._cli_protocol import Assembler, NativeToolInputRewritten, decode
from pythia.interaction.claude_relay._context import Snapshot
from pythia.interaction.claude_relay._mcp import Mailbox, MCPServer, NativeToolRejected
from pythia.interaction.claude_relay._runtime import PREAMBLE, Runtime, system_prompt
from pythia.interaction.compaction import PiCompactor, CompactionError, CompactionSettings, auto_compaction_due
from pythia.interaction.compaction import run_compaction
from pythia.interaction.runtime_config import InteractionConfigSnapshot
from pythia.interaction.model_catalog import EndpointSpec, BUILTIN_MODEL_CATALOG
from pythia.interaction.model_config import build_parser, build_model, prepare_namespace, relay_endpoint
from pythia.interaction.save import interaction_item_to_dict, load_interaction_save
from pythia.interaction.model_catalog_config import parse_model_catalog
from pythia.interaction.timeouts import (
    DEFAULT_CLAUDE_RELAY_GENERATION_TIMEOUT_SECONDS, DEFAULT_CLAUDE_RELAY_IDLE_TIMEOUT_SECONDS,
    DEFAULT_CLAUDE_RELAY_PARKED_TIMEOUT_SECONDS, DEFAULT_CLAUDE_RELAY_STARTUP_TIMEOUT_SECONDS,
    DEFAULT_CLAUDE_RELAY_STOP_TIMEOUT_SECONDS, MAX_TIMEOUT_SECONDS,
)

ROOT = Path(__file__).resolve().parents[1]
RELAY = ROOT / 'claude-relay/claude_relay.py'
FIXTURE = ROOT / 'pythia_test/fixtures/claude_relay_cli.py'
TOOLS = (ToolSpec('echo', 'Return a value', {'type': 'object', 'properties': {'value': {'type': 'integer'}}}),)
DEFAULT_TOOLS = {'exec_command', 'write_stdin', 'apply_patch', 'update_plan'}
# The fixture's 'rewritten-tool-input' call: the note as its model streamed it
# (literal \u2013 text), and as its CLI records and calls it.
STREAMED_NOTE = 'lines 1\\u20132, kept \\\\u2013'
NATIVE_NOTE = 'lines 1\u20132, kept \\\\u2013'


class PackageTests(unittest.TestCase):
    def test_public_exports_and_private_modules_stay_in_package(self):
        import importlib
        import pythia.interaction as public
        import pythia.interaction.claude_relay as package
        self.assertEqual(package.__all__, ['ClaudeRelayEndpoint', 'ClaudeRelayModel'])
        self.assertIs(public.ClaudeRelayEndpoint, package.ClaudeRelayEndpoint)
        self.assertIs(public.ClaudeRelayModel, package.ClaudeRelayModel)
        directory = Path(package.__file__).parent
        for name in ('_model', '_runtime', '_cli_protocol', '_mcp', '_context', '_sampling', '_diagnostics', '_trace', '_recovery'):
            module = importlib.import_module(f'pythia.interaction.claude_relay.{name}')
            self.assertEqual(Path(module.__file__).parent, directory)
        self.assertEqual(ClaudeRelayModel.__module__, 'pythia.interaction.claude_relay._model')


class HostToolPolicyTests(unittest.TestCase):
    def test_auto_main_and_worker_tools_are_not_filtered_by_backend(self):
        from pythia.interaction.auto import _environment_factory
        with tempfile.TemporaryDirectory() as root:
            for api in ('claude-relay', 'chat-completions'):
                args = SimpleNamespace(model_api=api, cwd=root, enable_workspace=True)
                for role in (1, 2):
                    with self.subTest(api=api, role=role), _environment_factory(role, args, ()) as environment:
                        self.assertEqual({tool.name for tool in environment.tool_specs}, DEFAULT_TOOLS)
                watcher = _environment_factory(-1, args, ())
                self.assertEqual(watcher.tool_specs, ())  # watcher keeps its existing role boundary

    def test_mixed_auto_roles_do_not_remove_host_tools_from_main(self):
        from pythia.interaction import auto
        from pythia.interaction._auto_config import resolve_config
        catalog = parse_model_catalog('''[catalog]
version=4
[model.fixture-http]
endpoint.api=chat-completions
endpoint.model=fixture-http
endpoint.url=http://127.0.0.1:1/v1/chat/completions
endpoint.auth=none
[model.fixture-relay]
endpoint.api=claude-relay
endpoint.model=fixture-relay
''')
        class IdleModel:
            def sample(self, *args, **kwargs):
                raise AssertionError('No model request expected')
        with tempfile.TemporaryDirectory() as root:
            for main, watcher in (('fixture-http', 'fixture-relay'), ('fixture-relay', 'fixture-http')):
                settings = resolve_config(overrides={'cwd': root}, catalog=catalog, roles=(1, -1),
                                          role_models={1: main, -1: watcher})
                path = Path(root) / main
                session = auto._Session(path, settings, model_factory=lambda *_: IdleModel())
                try:
                    session.start()
                    self.assertEqual(session.bindings[1].api, 'claude-relay' if main == 'fixture-relay' else 'chat-completions')
                    for role, expected in ((1, {*DEFAULT_TOOLS, 'yield'}), (-1, {'resume', 'read_context'})):
                        context = load_interaction_save(path / 'contexts' / f'{role}.jsonl')
                        tools = next(item for item in context if isinstance(item, Tools))
                        self.assertEqual({tool.name for tool in tools.specs}, expected)
                finally:
                    session.close()


class MailboxTests(unittest.TestCase):
    def test_result_before_callback_and_identical_calls(self):
        box = Mailbox(TOOLS, wait_seconds=2)
        box.register([('a', 'echo', {'value': 1}), ('b', 'echo', {'value': 1})])
        box.release({'a': ('one', True), 'b': ('two', False)})
        self.assertEqual(box.call('b', 'echo', {'value': 1})['content'][0]['text'], 'two')
        self.assertFalse(box.all_returned())
        self.assertFalse(box.call('a', 'echo', {'value': 1})['isError'])
        self.assertTrue(box.all_returned())
        with self.assertRaises(ModelError):
            box.call('a', 'echo', {'value': 1})

    def test_callback_before_registration_and_retirement(self):
        box = Mailbox(TOOLS, wait_seconds=2)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(box.call, 'a', 'echo', {'value': 1})
            box.register([('a', 'echo', {'value': 1})])
            self.assertFalse(future.done())
            box.release({'a': ('done', True)})
            self.assertEqual(future.result(2)['content'][0]['text'], 'done')
        box.close()
        with self.assertRaises(ModelError):
            box.call('x', 'echo', {})

    def test_missing_native_id_is_never_correlated_by_arguments(self):
        box = Mailbox(TOOLS)
        box.register([('a', 'echo', {'value': 1})])
        with self.assertRaisesRegex(ModelError, 'native tool-use ID'):
            box.call(None, 'echo', {'value': 1})

    def test_a_batch_clock_starts_at_its_first_callback_or_its_registration(self):
        box = Mailbox(TOOLS, wait_seconds=2)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(box.call, 'a', 'echo', {'value': 1})
            deadline = time.monotonic() + 2
            while 'a' not in box.arrivals and time.monotonic() < deadline:
                time.sleep(.001)
            time.sleep(.02)
            box.register([('a', 'echo', {'value': 1}), ('b', 'echo', {'value': 2})])
            arrived, registered = box.arrivals['a'], box.slots['a']['registered']
            self.assertLess(arrived, registered)
            self.assertEqual(box.batch_started(['a', 'b']), arrived)
            box.release({'a': ('one', True), 'b': ('two', True)})
            future.result(2)
        # A callback still to come is bounded by the registration, also once it arrives.
        late = Mailbox(TOOLS, wait_seconds=2)
        late.register([('c', 'echo', {'value': 3})])
        registered = late.slots['c']['registered']
        self.assertEqual(late.batch_started(['c']), registered)
        late.release({'c': ('three', True)})
        late.call('c', 'echo', {'value': 3})
        self.assertEqual(late.batch_started(['c']), registered)
        self.assertIsNone(late.batch_started(['unknown']))

    def test_a_callback_may_carry_the_clis_rewrite_of_the_streamed_input(self):
        events = []
        trace = SimpleNamespace(register=lambda calls: None, scope=lambda ident=None: {},
                                emit=lambda kind, **fields: events.append((kind, fields)))
        box = Mailbox(TOOLS, wait_seconds=2, trace=trace)
        streamed = {'value': 1, 'note': STREAMED_NOTE}
        box.register([('a', 'echo', streamed), ('b', 'echo', streamed), ('c', 'echo', {'value': 2})],
                     rewritten=('a', 'b', 'c'))  # as the CLI's snapshots showed them
        self.assertIsNone(box.slots['c']['native_args'])  # nothing to rewrite
        box.release({'a': ('one', True), 'b': ('two', True), 'c': ('three', True)})
        self.assertEqual(box.call('a', 'echo', {'value': 1, 'note': NATIVE_NOTE})['content'][0]['text'], 'one')
        self.assertEqual(box.call('b', 'echo', streamed)['content'][0]['text'], 'two')
        self.assertEqual(box.call('c', 'echo', {'value': 2})['content'][0]['text'], 'three')
        claims = [(fields['native_tool_use_id'], fields.get('native_input_rewrite'))
                  for kind, fields in events if kind == 'mailbox_claim']
        self.assertEqual(claims, [('a', True), ('b', None), ('c', None)])
        # A call whose snapshots showed no rewrite must come as streamed.
        box = Mailbox(TOOLS, wait_seconds=2)
        box.register([('a', 'echo', streamed)])
        self.assertIsNone(box.slots['a']['native_args'])
        with self.assertRaises(NativeToolInputRewritten):
            box.call('a', 'echo', {'value': 1, 'note': NATIVE_NOTE})
        prefix = 'Native CLI rewrote tool call a (echo) beyond its known \\uXXXX decoding, in its MCP call: '
        for other, detail in (({'value': 1, 'note': NATIVE_NOTE.replace('\\\\u2013', '\\\u2013')},  # another rewrite
                               'argument note has a non-ASCII character at line 1, column 18, where a backslash '
                               'was expected (18 characters, 23 expected)'),
                              ({'value': 2, 'note': NATIVE_NOTE}, 'argument value is a different number')):
            box = Mailbox(TOOLS, wait_seconds=2)
            box.register([('a', 'echo', streamed)], rewritten=('a',))
            with self.subTest(other=other), self.assertRaises(ModelError) as caught:
                box.call('a', 'echo', other)
            self.assertEqual(str(caught.exception), prefix + detail)  # its calls may run as streamed
            self.assertEqual(caught.exception.error_code, 'native_tool_input_rewritten')
            self.assertIs(box.failure, caught.exception)


class ProtocolTests(unittest.TestCase):
    def test_rejects_invalid_json_and_partial_message(self):
        for line in (b'not JSON\n', b'{"type":"assistant","type":"result"}\n', b'{"type":"assistant","x":NaN}\n',
                     b'{"type":"assistant","x":1e999}\n'):
            with self.assertRaises(ModelError):
                decode(line)
        assembler = Assembler()
        with self.assertRaises(ModelError):
            assembler.feed({'type': 'stream_event', 'event': {'type': 'message_stop'}})

    def test_non_http_binding_rejects_api_credentials_and_urls(self):
        endpoint = BUILTIN_MODEL_CATALOG.bind('claude-relay', 'native-model').endpoint
        self.assertIsNone(endpoint.url)
        self.assertEqual(endpoint.auth, 'runtime')
        for url, auth in (("https://example.com", 'runtime'), (None, 'env:API_KEY'), (None, 'none')):
            with self.assertRaises(ValueError):
                EndpointSpec('claude-relay', url, 'native-model', auth)
        with self.assertRaises(ValueError):
            EndpointSpec('messages', 'https://example.com', 'native-model', 'runtime')

    def test_catalog_non_http_model_needs_no_fake_url(self):
        catalog = parse_model_catalog('[catalog]\nversion=4\n[model.relay-test]\nendpoint.api=claude-relay\nendpoint.model=fixture-model\n')
        binding = catalog.bind(None, 'relay-test')
        self.assertEqual(binding.api, 'claude-relay')
        self.assertIsNone(binding.endpoint.url)
        self.assertEqual(binding.endpoint.auth, 'runtime')


class ColdImportTests(unittest.TestCase):
    def test_calls_to_listed_tools_show_their_callable_names(self):
        context = InteractionContext((
            Message('user', 'go'), ToolCall('echo', 'c1', '{"value":1}'), ToolCall('retired', 'c2', '{}'),
            ToolResult('c1', 'one'), ToolResult('c2', 'two', False)))
        snapshot = Snapshot.build(context, TOOLS)
        prompt = json.loads(snapshot.prompt({'echo': 'mcp__pythia__echo'}))
        self.assertEqual(prompt['format'], 'pythia.claude-relay.text.v2')
        self.assertEqual([(row['id'], row['name']) for row in prompt['history'] if row['kind'] == 'call'],
                         [('c1', 'mcp__pythia__echo'), ('c2', 'retired')])  # not listed: not callable
        # The records, which the warm handoff compares, keep the Pythia names.
        self.assertEqual([json.loads(row).get('name') for row in snapshot.records], [None, 'echo', 'retired', None, None])
        self.assertEqual([row['name'] for row in json.loads(snapshot.prompt())['history'] if row['kind'] == 'call'],
                         ['echo', 'retired'])

    def test_the_preamble_gives_the_callable_names_only_with_tools(self):
        preamble, instructions = system_prompt(
            'Use echo.', {'echo': 'mcp__pythia__echo', 'other': 'mcp__pythia__other'}).split('\n\n', 1)
        self.assertEqual(instructions, 'Use echo.')
        self.assertTrue(preamble.startswith(PREAMBLE))
        self.assertIn('Call tools only by their full names in your tool list, such as mcp__pythia__echo.', preamble)
        self.assertIn('without the mcp__pythia__ prefix', preamble)
        self.assertEqual(system_prompt(None, {}), PREAMBLE + '\n\n')  # as before: no tools, no names


class RelayTimeoutConfigTests(unittest.TestCase):
    """Relay deadlines: launch option, then catalog, then default. No HTTP timeout."""

    CATALOG = ('[catalog]\nversion=4\n[model.relay-test]\nendpoint.api=claude-relay\n'
               'endpoint.model=fixture-model\ntimeouts.generation_seconds=2400\n'
               'timeouts.parked_seconds=3600\ntimeouts.startup_seconds=45\ntimeouts.stop_seconds=2.5\n')

    def args(self, model, *flags, catalog=None):
        return prepare_namespace(build_parser('test').parse_args([
            '--model', model, '--claude-relay-launcher', '/nonexistent/claude_relay.py',
            '--claude-relay-socket', '/nonexistent/broker.sock', '--claude-relay-server-uid', '1000',
            '--claude-relay-cli-version', '2.1.0-fixture', *flags]), catalog)

    def deadlines(self, endpoint):
        return (endpoint.generation_timeout_seconds, endpoint.parked_timeout_seconds,
                endpoint.startup_timeout_seconds, endpoint.stop_timeout_seconds)

    def test_catalog_deadlines_reach_the_endpoint_and_launch_options_win(self):
        catalog = parse_model_catalog(self.CATALOG)
        args = self.args('relay-test', catalog=catalog)
        self.assertEqual(self.deadlines(relay_endpoint(args, args.model_binding)), (2400, 3600, 45, 2.5))
        args = self.args('relay-test', '--claude-relay-generation-timeout', '30',
                         '--claude-relay-stop-timeout', '1', catalog=catalog)
        self.assertEqual(self.deadlines(relay_endpoint(args, args.model_binding)), (30, 3600, 45, 1))
        # Without catalog values the defaults are unchanged.
        args = self.args('fixture-model', '--endpoint-api', 'claude-relay')
        self.assertEqual(self.deadlines(relay_endpoint(args, args.model_binding)), (
            DEFAULT_CLAUDE_RELAY_GENERATION_TIMEOUT_SECONDS, DEFAULT_CLAUDE_RELAY_PARKED_TIMEOUT_SECONDS,
            DEFAULT_CLAUDE_RELAY_STARTUP_TIMEOUT_SECONDS, DEFAULT_CLAUDE_RELAY_STOP_TIMEOUT_SECONDS))
        self.assertEqual(self.deadlines(ClaudeRelayEndpoint('fixture-model', '/a', '/b', 1000, '2.1.0')),
                         self.deadlines(relay_endpoint(args, args.model_binding)))
        for value in ('0', str(MAX_TIMEOUT_SECONDS * 2)):
            with self.subTest(value=value), self.assertRaises(ModelConfigurationError):
                args = self.args('fixture-model', '--endpoint-api', 'claude-relay',
                                 '--claude-relay-parked-timeout', value)
                relay_endpoint(args, args.model_binding)

    def test_native_tool_timeout_is_whole_seconds_with_a_default_of_an_hour(self):
        endpoint = ClaudeRelayEndpoint('fixture-model', '/a', '/b', 1000, '2.1.0')
        # An hour, so that a process parked after a yield waits as long as its
        # cache lives (doc/claude-relay-warm-yield-plan.md): its results are due
        # no sooner than the idle deadline, and pythia's own wait outlasts it.
        self.assertEqual(endpoint.native_tool_timeout_seconds, 3600)
        self.assertGreaterEqual(endpoint.native_tool_timeout_seconds - relay_model.RESULTS_MARGIN_SECONDS,
                                DEFAULT_CLAUDE_RELAY_IDLE_TIMEOUT_SECONDS)
        self.assertEqual(DEFAULT_CLAUDE_RELAY_PARKED_TIMEOUT_SECONDS, 3605)
        self.assertGreater(endpoint.parked_timeout_seconds, endpoint.native_tool_timeout_seconds)
        args = self.args('relay-test', catalog=parse_model_catalog(self.CATALOG))
        self.assertEqual(relay_endpoint(args, args.model_binding).native_tool_timeout_seconds, 3600)
        self.assertEqual(replace(endpoint, native_tool_timeout_seconds=20).native_tool_timeout_seconds, 20)
        for value in (0, -1, 1.5, 75.0, True, '75', int(MAX_TIMEOUT_SECONDS) + 1):
            with self.subTest(value=value), self.assertRaises(ModelConfigurationError):
                replace(endpoint, native_tool_timeout_seconds=value)

    def test_http_request_timeouts_do_not_apply(self):
        args = self.args('relay-test', '--request-timeout-seconds', '60',
                         catalog=parse_model_catalog(self.CATALOG))
        with self.assertRaisesRegex(ValueError, 'timeouts.generation_seconds'):
            build_model(args)
        model = ClaudeRelayModel(ClaudeRelayEndpoint('fixture-model', '/a', '/b', 1000, '2.1.0'))
        self.addCleanup(model.close)
        with self.assertRaisesRegex(ModelConfigurationError, 'request_timeout_seconds'):
            model.sample(InteractionContext(), sample_params=SampleParams(request_timeout_seconds=5))
        self.assertIsNone(model._runtime)


class MCPTransportTests(unittest.TestCase):
    def setUp(self):
        self.box = Mailbox(TOOLS, wait_seconds=2)
        self.server = MCPServer(self.box)
        self.addCleanup(self.server.close)

    def post(self, value, *, token=None, extra=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server.server_port, timeout=3)
        headers = {'Authorization': 'Bearer ' + (self.server.token if token is None else token),
                   'Content-Type': 'application/json', **(extra or {})}
        try:
            connection.request('POST', '/mcp', json.dumps(value).encode(), headers)
            response = connection.getresponse()
            data = response.read()
            return response.status, json.loads(data) if data else None
        finally:
            connection.close()

    def test_auth_origin_initialization_and_json_response_subset(self):
        init = {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize',
                'params': {'protocolVersion': '2025-03-26', 'capabilities': {},
                           'clientInfo': {'name': 'test', 'version': '1'}}}
        self.assertEqual(self.post(init, token='wrong')[0], 401)
        self.assertFalse(self.box.closed)
        self.assertEqual(self.post(init, extra={'Origin': 'http://attacker.invalid'})[0], 403)
        code, result = self.post(init)
        self.assertEqual(code, 200)
        self.assertEqual(result['result']['protocolVersion'], '2025-03-26')
        headers = {'MCP-Protocol-Version': '2025-03-26'}
        self.assertEqual(self.post({'jsonrpc': '2.0', 'method': 'notifications/initialized'}, extra=headers)[0], 202)
        _, result = self.post({'jsonrpc': '2.0', 'id': 'catalog', 'method': 'tools/list'}, extra=headers)
        self.assertEqual(result['result']['tools'][0]['name'], 'echo')

    def test_native_discovery_refusal_allows_standard_initialize_fallback(self):
        code, result = self.post({'jsonrpc': '2.0', 'id': 0, 'method': 'server/discover',
                                  'params': {'_meta': {'io.modelcontextprotocol/protocolVersion': '2026-07-28'}}},
                                 extra={'MCP-Protocol-Version': '2026-07-28'})
        self.assertEqual(code, 200)
        self.assertEqual(result['error']['code'], -32601)
        self.assertFalse(self.box.closed)
        self.assertIsNone(self.server.protocol)
        self.test_auth_origin_initialization_and_json_response_subset()

    def test_discovery_does_not_authorize_uninitialized_calls_or_new_protocol(self):
        _, result = self.post({'jsonrpc': '2.0', 'id': 0, 'method': 'server/discover'})
        self.assertEqual(result['error']['code'], -32601)
        _, result = self.post({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'},
                              extra={'MCP-Protocol-Version': '2026-07-28'})
        self.assertIn('error', result)
        self.assertTrue(self.box.closed)

    def test_close_unblocks_incomplete_http_request(self):
        with socket.create_connection(('127.0.0.1', self.server.server.server_port), timeout=2) as peer:
            peer.sendall(b'POST /mcp HTTP/1.1\r\n')
            deadline = time.monotonic() + 2
            while not self.server.connections and time.monotonic() < deadline:
                time.sleep(.01)
            self.server.close()
            self.assertFalse(self.server.workers)

    def test_a_cancel_notice_is_acknowledged_and_ends_nothing(self):
        self.test_auth_origin_initialization_and_json_response_subset()
        headers = {'MCP-Protocol-Version': '2025-03-26'}
        notice = {'jsonrpc': '2.0', 'method': 'notifications/cancelled',
                  'params': {'requestId': 7, 'reason': 'SdkError: Request timed out'}}
        self.assertEqual(self.post(notice, extra=headers), (202, None))
        self.assertFalse(self.box.closed)
        # With an ID it is a request, and no supported method.
        _, result = self.post({**notice, 'id': 8}, extra=headers)
        self.assertEqual(result['error']['code'], -32601)
        self.assertTrue(self.box.closed)


@unittest.skipIf(os.getuid() == 0, 'non-root fixture process required')
class ModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.socket = self.root / 'control/broker.sock'
        self.broker = subprocess.Popen([str(RELAY), '--relay-serve', '--relay-socket', str(self.socket),
                                       '--relay-allow-uid', str(os.getuid()), '--relay-wrapper', str(FIXTURE),
                                       '--relay-stop-grace', '0.2'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(self.stop_broker)
        deadline = time.monotonic() + 5
        while not self.socket.exists() and self.broker.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(self.socket.exists())
        self.endpoint = ClaudeRelayEndpoint('fixture-model', str(RELAY), str(self.socket), os.getuid(), '2.1.0-fixture',
                                            generation_timeout_seconds=5, stop_timeout_seconds=2)
        self.model = ClaudeRelayModel(self.endpoint)
        self.addCleanup(self.model.close)

    def stop_broker(self):
        if self.broker.poll() is None:
            self.broker.terminate()
        self.broker.communicate(timeout=5)

    def test_complete_two_call_handoff_and_per_message_usage(self):
        context = InteractionContext((Instructions(''), Message('user', 'two')))
        sample = self.model.sample(context, tools=TOOLS)
        self.assertEqual(len(sample.tool_calls), 2)
        self.assertEqual(sample.usage.total_tokens, 15)
        self.assertNotEqual(sample.tool_calls[0].call_id, sample.tool_calls[1].call_id)
        context.extend(sample.context_items())
        context.append(SampleMetadata(TokenUsage()))  # audit-only edits do not invalidate a handoff
        time.sleep(.03)
        context.extend([ToolResult(sample.tool_calls[0].call_id, 'one'), ToolResult(sample.tool_calls[1].call_id, 'two', False)])
        runtime = self.model._runtime
        final = self.model.sample(context, tools=TOOLS)
        self.assertEqual(final.last_assistant_text, 'one|two')
        self.assertEqual(final.usage.total_tokens, 9)
        self.assertIs(self.model._runtime, runtime)  # kept for the next turn
        self.assertTrue(runtime.idle)

    def test_tool_batches_carry_results_due_but_never_save_it(self):
        context = InteractionContext((Instructions(''), Message('user', 'two')))
        before = time.monotonic()
        sample = self.model.sample(context, tools=TOOLS)
        after = time.monotonic()
        # The relay gave the native client its tool timeout, an hour by default.
        self.assertEqual(self.fixture_state(self.model._runtime)['mcp_tool_timeout'], '3600000')
        # And turned off the client's abort of a call silent for 300 s, so the
        # timeout alone applies (doc/claude-relay-warm-yield-plan.md, probe P5).
        self.assertEqual(self.fixture_state(self.model._runtime)['mcp_tool_idle_timeout'], '0')
        budget = self.endpoint.native_tool_timeout_seconds - relay_model.RESULTS_MARGIN_SECONDS
        self.assertEqual(budget, 3595)
        # The fixture calls back after its message: the clock started in between.
        self.assertGreaterEqual(sample.results_due, before + budget)
        self.assertLessEqual(sample.results_due, after + budget)
        saved = json.dumps([interaction_item_to_dict(item) for item in sample.context_items()])
        self.assertNotIn('results_due', saved)
        context.extend(sample.context_items())
        context.extend(ToolResult(call.call_id, 'done') for call in sample.tool_calls)
        final = self.model.sample(context, tools=TOOLS)
        self.assertIsNone(final.results_due)
        # A shorter parked wait bounds the batch too; a run without tools sets no timeout.
        self.model.close()
        self.model = ClaudeRelayModel(replace(self.endpoint, parked_timeout_seconds=50))
        self.addCleanup(self.model.close)
        before = time.monotonic()
        sample = self.model.sample(InteractionContext((Instructions(''), Message('user', 'two'))), tools=TOOLS)
        self.assertGreaterEqual(sample.results_due, before + 45)
        self.assertLessEqual(sample.results_due, time.monotonic() + 45)
        self.model.sample(InteractionContext((Message('user', 'text-only'),)))
        self.assertIsNone(self.fixture_state()['mcp_tool_timeout'])

    def test_tool_calls_without_arguments_are_handed_off(self):
        # The fixture streams their input as 2.1.289 does: one empty JSON delta.
        context = InteractionContext((Instructions(''), Message('user', 'empty-arguments')))
        sample = self.model.sample(context, tools=TOOLS)
        self.assertEqual([call.arguments_json for call in sample.tool_calls], ['{}', '{}'])
        context.extend(sample.context_items())
        context.extend([ToolResult(sample.tool_calls[0].call_id, 'one'), ToolResult(sample.tool_calls[1].call_id, 'two')])
        self.assertEqual(self.model.sample(context, tools=TOOLS).last_assistant_text, 'one|two')
        self.assertTrue(self.model._runtime.idle)  # kept for the next turn

    def test_a_refusal_fails_with_its_reason(self):
        for prompt, expected in (('refused', 'Request refused (category=cyber): Synthetic refusal explanation.'),
                                 ('refused-without-details', 'Request refused (no reason given)')):
            with self.subTest(prompt=prompt):
                with self.assertRaises(ModelError) as caught:
                    self.model.sample(InteractionContext((Message('user', prompt),)))
                failure = caught.exception.failure
                self.assertEqual((failure.category, failure.error_code), ('NativeRefusal', 'refusal'))
                self.assertTrue(failure.message.startswith(expected + ' (phase='), failure.message)
                self.assertIsNone(self.model._runtime)

    def test_a_cold_import_shows_calls_under_their_callable_names(self):
        context = InteractionContext((Instructions('Use echo.'), Message('user', 'two')))
        sample = self.model.sample(context, tools=TOOLS)
        context.extend(sample.context_items())
        context.extend(ToolResult(call.call_id, 'done') for call in sample.tool_calls)
        context.append(Message('user', 'after results'))
        self.model.retire()  # a new process: a cold import
        final = self.model.sample(context, tools=TOOLS)
        self.assertEqual(final.last_assistant_text, 'cold:after results')
        state = self.fixture_state()
        self.assertEqual(state['history_call_names'], ['mcp__pythia__echo'] * 2)
        self.assertIn('such as mcp__pythia__echo.', state['system_preamble'])
        # Under a catalog without echo, its calls keep the Pythia name: not callable.
        context.extend(final.context_items())
        context.append(Message('user', 'other catalog'))
        self.model.sample(context, tools=(ToolSpec('other', 'Other.', {'type': 'object', 'properties': {}}),))
        state = self.fixture_state()
        self.assertEqual(state['history_call_names'], ['echo'] * 2)
        self.assertIn('such as mcp__pythia__other.', state['system_preamble'])

    def test_a_native_tool_name_rejection_is_reported_as_such(self):
        # The fixture rejects the call the observed way, before the message completes.
        cases = {'bare-tool-name': ('NativeToolRejected', 'native_tool_name_rejected',
                                    'Native CLI rejected a call to echo: no such tool; '
                                    'its callable name is mcp__pythia__echo'),
                 'unknown-tool-name': ('NativeToolRejected', 'native_tool_name_rejected',
                                       'Native CLI rejected a call to Bash: no such tool'),
                 # Any other rejection keeps the ordinary validation's error,
                 # a protocol error.
                 'tool-input-rejected': ('MCPError', 'native_protocol',
                                         'Native tool result has an unknown or duplicate call ID')}
        for prompt, (category, code, message) in cases.items():
            with self.subTest(prompt=prompt):
                with self.assertRaises(ModelError) as caught:
                    self.model.sample(InteractionContext((Message('user', prompt),)), tools=TOOLS)
                failure = caught.exception.failure
                self.assertEqual((failure.category, failure.error_code), (category, code))
                self.assertTrue(failure.message.startswith(message + ' (phase='), failure.message)
                self.assertEqual(caught.exception.completed_items, ())  # nothing published, nothing run
                self.assertIsNone(self.model._runtime)
                # Either vouches for sampling again, its process confirmed gone,
                # both of class response.
                self.assertIs(caught.exception.retry_state, RetryState.ELIGIBLE)
                self.assertEqual(caught.exception.retry_class, 'response')

    def test_a_rejection_is_blocked_unless_its_teardown_is_confirmed(self):
        close = Runtime.close

        def failing(runtime):
            close(runtime)
            raise RuntimeError('private cleanup details')

        def unconfirmed(runtime):
            close(runtime)
            runtime.retirement_complete = False
        for teardown, note in ((failing, '; cleanup failed (RuntimeError)'),
                               (unconfirmed, '; cleanup unconfirmed')):
            with self.subTest(note=note):
                with mock.patch.object(Runtime, 'close', teardown), \
                        self.assertRaises(NativeToolRejected) as caught:
                    self.model.sample(InteractionContext((Message('user', 'bare-tool-name'),)), tools=TOOLS)
                self.assertIs(caught.exception.retry_state, RetryState.BLOCKED)
                message = caught.exception.failure.message
                self.assertTrue(message.endswith(note), message)
                self.assertNotIn('private cleanup details', message)

    def test_a_cut_native_message_is_discarded_and_the_clis_retry_adopted(self):
        # The fixture cuts a message the observed way (no message_delta), then
        # streams a new one, or gives a complete record as a non-streaming retry.
        for prompt in ('stream-cut-retry', 'stream-cut-fallback'):
            with self.subTest(prompt=prompt):
                sample = self.model.sample(InteractionContext((Message('user', prompt),)))
                self.assertEqual(sample.last_assistant_text, 'cold:' + prompt)
                self.assertNotIn('cut thinking', repr(sample.items))  # nothing from the cut message
                self.assertEqual(sample.usage.total_tokens, 9)
                self.assertTrue(self.model._runtime.idle)  # kept for the next turn

    def sample_through_rewrite(self, context, **options):
        """Sample 'rewritten-tool-input', holding the retirement until the CLI's
        callback (with its rewritten arguments) is claimed: claimed, error, pid."""
        retire, seen = self.model.retire, []
        def after_the_callback():
            runtime, deadline = self.model._runtime, time.monotonic() + 5
            while True:
                with runtime.mailbox.condition:
                    claimed = runtime.mailbox.slots['toolu_rewrite']['claimed']
                if claimed or time.monotonic() > deadline:
                    break
                time.sleep(.005)
            seen.append((claimed, runtime.error, self.fixture_state(runtime)['pid']))
            retire()
        with mock.patch.object(self.model, 'retire', side_effect=after_the_callback):
            sample = self.model.sample(context, **options)
        return sample, seen

    def test_a_call_the_cli_rewrote_runs_as_streamed_and_the_next_sample_cold_imports(self):
        context = InteractionContext((Instructions(''), Message('user', 'rewritten-tool-input')))
        sample, seen = self.sample_through_rewrite(context, tools=TOOLS)
        [(claimed, error, pid)] = seen
        self.assertTrue(claimed)  # its MCP callback, with the CLI's arguments, matched
        self.assertIsNone(error)
        [call] = sample.tool_calls
        self.assertEqual(json.loads(call.arguments_json), {'value': 1, 'note': STREAMED_NOTE})
        self.assertIsNone(sample.results_due)  # that CLI gets no results: no native clock
        self.assertIsNone(self.model._runtime)  # retired: its history holds its own copy
        context.extend(sample.context_items())
        context.append(ToolResult(call.call_id, 'done'))
        final = self.model.sample(context, tools=TOOLS)
        self.assertEqual(final.last_assistant_text, 'cold:rewritten-tool-input')
        state = self.fixture_state()
        self.assertNotEqual(state['pid'], pid)
        self.assertEqual(state['history_call_arguments'], [{'value': 1, 'note': STREAMED_NOTE}])
        self.assertEqual(state['history_result_ids'], [call.call_id])

    def test_a_call_the_cli_kept_as_streamed_keeps_the_warm_process(self):
        # Its input holds an escape the rule decodes, but the CLI's copies kept
        # it, so its history is the stream's: the turn goes on in the process.
        context = InteractionContext((Instructions(''), Message('user', 'rewritten-tool-input-kept')))
        sample = self.model.sample(context, tools=TOOLS)
        [call] = sample.tool_calls
        self.assertEqual(json.loads(call.arguments_json), {'value': 1, 'note': 'rlo \\u202e kept'})
        self.assertIsNotNone(sample.results_due)  # the native clock applies
        self.assertIsNotNone(self.model._runtime)
        pid = self.fixture_state()['pid']
        context.extend(sample.context_items())
        context.append(ToolResult(call.call_id, 'done'))
        final = self.model.sample(context, tools=TOOLS)
        self.assertEqual(final.last_assistant_text, 'kept:done')
        self.assertEqual(self.fixture_state()['pid'], pid)

    def test_a_rewrite_beyond_the_known_rule_fails_naming_the_call_and_where(self):
        with self.assertRaises(ModelError) as caught:
            self.model.sample(InteractionContext((Message('user', 'rewritten-tool-input-beyond'),)), tools=TOOLS)
        failure = caught.exception.failure
        self.assertEqual((failure.category, failure.error_code), ('NativeToolInputRewritten', 'native_tool_input_rewritten'))
        self.assertTrue(failure.message.startswith(
            'Native CLI rewrote tool call toolu_rewrite (mcp__pythia__echo) beyond its known \\uXXXX decoding, in its '
            'snapshot: argument note has a non-ASCII character at line 1, column 18, where a backslash was expected '
            '(18 characters, 23 expected); no tool calls may execute (phase='), failure.message)
        self.assertNotIn('lines', failure.message)  # none of the input itself
        self.assertEqual(caught.exception.completed_items, ())  # nothing published, nothing run
        self.assertIsNone(self.model._runtime)

    def test_a_cut_after_a_tool_handoff_keeps_the_warm_continuation(self):
        context = InteractionContext((Instructions(''), Message('user', 'stream-cut-after-tools')))
        sample = self.model.sample(context, tools=TOOLS)
        pid = self.fixture_state(self.model._runtime)['pid']
        context.extend(sample.context_items())
        context.extend([ToolResult(sample.tool_calls[0].call_id, 'one'), ToolResult(sample.tool_calls[1].call_id, 'two')])
        self.assertEqual(self.model.sample(context, tools=TOOLS).last_assistant_text, 'one|two')
        self.assertEqual(self.fixture_state()['pid'], pid)  # the same native process completed it

    def test_a_cut_the_cli_does_not_replace_fails_clearly(self):
        cases = {'stream-cut-error': 'Native run failed after 1 interrupted native message',
                 'stream-cut-ended': 'Native run ended without a complete message after 1 interrupted native message',
                 'stream-cut-tools': 'Native message with tool calls ended without its final delta',
                 'stream-cut-repeated': 'Native stream ended 4 messages in a row without a final delta'}
        for prompt, expected in cases.items():
            with self.subTest(prompt=prompt):
                with self.assertRaises(ModelError) as caught:
                    self.model.sample(InteractionContext((Message('user', prompt),)),
                                      tools=TOOLS if prompt == 'stream-cut-tools' else ())
                failure = caught.exception.failure
                self.assertEqual((failure.category, failure.error_code),
                                 ('NativeStreamInterrupted', 'native_stream_interrupted'))
                self.assertTrue(failure.message.startswith(expected), failure.message)
                self.assertIsNone(self.model._runtime)

    def test_pi_summary_survives_a_cut_native_message(self):
        # The reported failure: a Pi summary request whose native stream was cut.
        context = InteractionContext((Message('user', 'stream-cut-summary ' * 50), Message('assistant', 'old answer'),
                                      ModelSampleBoundary(), Message('user', 'recent request')))
        compacted = PiCompactor(self.model, keep_recent_tokens=0).compact(context)
        prefix = compacted.items[0]
        self.assertIsInstance(prefix, ContextPrefix)
        self.assertTrue(any('fixture summary' in item.content_text
                            for item in prefix.prefix_items if isinstance(item, Message)))
        self.assertTrue(self.model._runtime.idle)  # kept, as after any answer; run_compaction retires it

    def test_two_long_waits_in_one_batch_are_answered_before_the_native_deadline(self):
        # Scaled down: the native client gives up 3 s after sending a call, so
        # results are due 2 s after the first was sent. Each call asks to wait
        # 2.5 s on a command that runs on, 5 s in all.
        class Host(TurnHost):
            def append(self, context, items):
                context.extend(items)

            def show(self, items):
                pass
        self.model.close()
        self.model = ClaudeRelayModel(replace(self.endpoint, native_tool_timeout_seconds=3))
        self.addCleanup(self.model.close)
        context = InteractionContext((Instructions(''), Message('user', 'host-command-deadline')))
        with mock.patch.object(relay_model, 'RESULTS_MARGIN_SECONDS', 1.0), \
                DefaultEnvironment(cwd=self.root) as environment:
            result = run_turn(context, self.model, environment,
                              InteractionConfigSnapshot(enable_auto_compaction=False), Host())
        self.assertEqual(result.kind, 'ended', result)
        waited = float(re.search(r'first-call-seconds=([0-9.]+)', result.final_text)[1])
        self.assertLess(waited, 3.0)
        outputs = [item.output for item in context if isinstance(item, ToolResult)]
        self.assertEqual(len(outputs), 2)
        self.assertTrue(all('Process running with session ID' in output for output in outputs), outputs)
        walls = [float(re.search(r'Wall time: ([0-9.]+) seconds', output)[1]) for output in outputs]
        self.assertLess(walls[0], 2.4)  # ended when the results were due, before its 2.5 s
        self.assertLess(walls[1], 1.0)  # no time left: started its process, returned at once

    def test_missing_result_is_an_error_and_context_rewrite_retires(self):
        context = InteractionContext((Message('user', 'two'),))
        sample = self.model.sample(context, tools=TOOLS)
        context.extend(sample.context_items())
        with self.assertRaisesRegex(ModelError, 'complete outstanding'):
            self.model.sample(context, tools=TOOLS)
        self.assertIsNone(self.model._runtime)
        self.model.sample(InteractionContext((Message('user', 'two'),)), tools=TOOLS)
        result = self.model.sample(InteractionContext((Message('user', 'summary'),)), tools=())
        self.assertEqual(result.last_assistant_text, 'cold:summary')

    def test_late_failure_inventory_and_no_automatic_native_background_results(self):
        for text, tools in (('late-error', ()), ('inventory-bad', ()), ('autonomous', TOOLS), ('missing-meta', TOOLS)):
            with self.subTest(text=text):
                context = InteractionContext((Message('user', text),))
                try:
                    sample = self.model.sample(context, tools=tools)
                    context.extend(sample.context_items())
                    if sample.tool_calls:
                        time.sleep(.1)
                        context.extend([ToolResult(c.call_id, 'real result') for c in sample.tool_calls])
                        with self.assertRaises(ModelError):
                            self.model.sample(context, tools=tools)
                    else:
                        self.fail('invalid run returned success')
                except ModelError:
                    pass

    def test_retire_wakes_parked_sample_without_waiting_for_sample_lock(self):
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(self.model.sample, InteractionContext((Message('user', 'park'),)))
            deadline = time.monotonic() + 5
            while self.model._runtime is None and time.monotonic() < deadline:
                time.sleep(.01)
            time.sleep(.15)
            self.model.retire()
            with self.assertRaises(ModelError):
                future.result(4)

    def test_native_compaction_and_hook_records_still_retire_the_run(self):
        for text in ('system-compacting', 'system-compact-boundary', 'system-hook'):
            with self.subTest(text=text), self.assertRaisesRegex(ModelError, 'Unexpected system event'):
                self.model.sample(InteractionContext((Message('user', text),)))
            self.assertIsNone(self.model._runtime)

    def test_retire_during_validation_prevents_a_later_launch(self):
        entered, release = threading.Event(), threading.Event()
        original = Snapshot.build
        def blocked(*args, **kwargs):
            entered.set()
            release.wait(3)
            return original(*args, **kwargs)
        with mock.patch.object(Snapshot, 'build', side_effect=blocked), \
                mock.patch('pythia.interaction.claude_relay._model.Runtime') as runtime, \
                concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(self.model.sample, InteractionContext((Message('user', 'text-only'),)))
            self.assertTrue(entered.wait(2))
            self.model.retire()
            release.set()
            with self.assertRaises(ModelError):
                future.result(3)
            runtime.assert_not_called()

    def test_nondefault_sampling_rejected_before_launch(self):
        with self.assertRaises(ModelConfigurationError):
            self.model.sample(InteractionContext(), sample_params=SampleParams(temperature=.5))
        self.assertIsNone(self.model._runtime)

    def bind_effort(self, effort):
        binding = self.endpoint.binding.with_extra_sample_params({'output_config': {'effort': effort}})
        self.model.close()
        self.model = ClaudeRelayModel(replace(self.endpoint, binding=binding))
        self.addCleanup(self.model.close)

    def fixture_state(self, runtime=None):
        data = self.model.stderr_tail if runtime is None else bytes(runtime.stderr_tail)
        return [json.loads(line.removeprefix('fixture-state:'))
                for line in data.decode().splitlines() if line.startswith('fixture-state:')][-1]

    def test_effort_precedence_and_no_implicit_flag(self):
        self.bind_effort('max')
        for extra, expected in ((None, 'max'), ({'output_config': {'effort': 'high'}}, 'high'),
                                ({}, None), ({'output_config': {}}, None)):
            with self.subTest(extra=extra):
                sample = self.model.sample(InteractionContext((Message('user', 'text-only'),)),
                                           sample_params=SampleParams(extra=extra))
                self.assertEqual(sample.stop_reason, 'end_turn')
                self.assertEqual(self.fixture_state()['effort'], expected)

    def test_equivalent_effort_reuses_live_handoff(self):
        self.bind_effort('max')
        context = InteractionContext((Message('user', 'two'),))
        sample = self.model.sample(context, tools=TOOLS)
        old = self.model._runtime
        context.extend(sample.context_items())
        context.extend([ToolResult(call.call_id, f'result-{i}') for i, call in enumerate(sample.tool_calls)])
        final = self.model.sample(context, tools=TOOLS,
                                  sample_params=SampleParams(extra={'output_config': {'effort': 'max'}}))
        self.assertEqual(final.last_assistant_text, 'result-0|result-1')
        self.assertTrue(old.mailbox.all_returned())
        self.assertEqual(self.fixture_state()['pid'], self.fixture_state(old)['pid'])

    def test_effort_change_retires_before_releasing_results_then_cold_imports(self):
        self.bind_effort('max')
        context = InteractionContext((Message('user', 'two'),))
        sample = self.model.sample(context, tools=TOOLS)
        old = self.model._runtime
        context.extend(sample.context_items())
        context.extend([ToolResult(call.call_id, 'already executed') for call in sample.tool_calls])
        final = self.model.sample(context, tools=TOOLS,
                                  sample_params=SampleParams(extra={'output_config': {'effort': 'low'}}))
        self.assertTrue(old.closed.is_set())
        self.assertTrue(all(slot['result'] is None for slot in old.mailbox.slots.values()))
        self.assertFalse(final.tool_calls)
        state = self.fixture_state()
        self.assertNotEqual(state['pid'], self.fixture_state(old)['pid'])
        self.assertEqual(state['effort'], 'low')
        self.assertEqual(state['history_result_ids'], [call.call_id for call in sample.tool_calls])

    def test_native_incomplete_text_is_not_reported_as_end_turn(self):
        for reason in ('max_tokens', 'length', 'refusal', 'pause_turn', 'model_context_window_exceeded'):
            with self.subTest(reason=reason):
                sample = self.model.sample(InteractionContext((Message('user', 'limited:' + reason),)))
                self.assertEqual(sample.stop_reason, 'max_tokens' if reason == 'length' else reason)
                self.assertIsNone(self.model._runtime)
        with self.assertRaises(ModelError):
            self.model.sample(InteractionContext((Message('user', 'limited-tools'),)), tools=TOOLS)
        with self.assertRaises(ModelError):
            self.model.sample(InteractionContext((Message('user', 'conflicting-final-stop'),)))

    def test_pi_summary_retires_parked_cli_and_next_sample_uses_compacted_context(self):
        self.bind_effort('max')
        context = InteractionContext((Instructions('Be brief.'), Message('user', 'older context ' * 100),
                                      Message('assistant', 'old answer'), ModelSampleBoundary(), Message('user', 'two')))
        sample = self.model.sample(context, tools=TOOLS)
        old = self.model._runtime
        context.extend(sample.context_items())
        context.extend([ToolResult(call.call_id, 'already executed') for call in sample.tool_calls])
        self.assertTrue(auto_compaction_due(self.model, context, InteractionConfigSnapshot(auto_compaction_context_tokens=1)))
        before = context.items
        summaries = []
        def construct(*args, **kwargs):
            value = Runtime(*args, **kwargs)
            summaries.append(value)
            return value
        with mock.patch('pythia.interaction.claude_relay._model.Runtime', side_effect=construct):
            # As the turn loop and /compact do: the sequence retires the model when it ends.
            compacted = run_compaction(context, self.model, CompactionSettings(mode='pi', keep_recent_tokens=1),
                                       tools=TOOLS)
        self.assertEqual(context.items, before)  # caller, not adapter, installs the checkpoint
        self.assertTrue(old.closed.is_set())
        self.assertTrue(all(slot['result'] is None for slot in old.mailbox.slots.values()))
        self.assertTrue(summaries)
        for runtime in summaries:
            state = self.fixture_state(runtime)
            self.assertTrue(state['summary'])
            self.assertEqual(state['effort'], 'max')
            self.assertEqual(state['tool_server_count'], 0)
            self.assertEqual(state['disable_auto_compact'], '1')
            self.assertTrue(runtime.closed.is_set())
        context.extend(compacted.context_items())
        self.assertTrue(any(isinstance(item, ContextPrefix) for item in context.items))
        self.assertEqual([item.call_id for item in context.model_items() if isinstance(item, ToolResult)],
                         [call.call_id for call in sample.tool_calls])
        final = self.model.sample(context, tools=TOOLS)
        self.assertFalse(final.tool_calls)
        self.assertFalse(self.fixture_state()['summary'])
        self.assertEqual(self.fixture_state()['effort'], 'max')
        self.assertNotIn(self.fixture_state()['pid'], [self.fixture_state(value)['pid'] for value in summaries])

    def test_pi_never_installs_a_limited_native_summary(self):
        context = InteractionContext((Message('user', 'limit-summary ' * 100), Message('assistant', 'old answer'),
                                      ModelSampleBoundary(), Message('user', 'recent request')))
        before = context.items
        with self.assertRaisesRegex(CompactionError, 'stop_reason max_tokens'):
            PiCompactor(self.model, keep_recent_tokens=0).compact(context)
        self.assertEqual(context.items, before)
        self.assertIsNone(self.model._runtime)

    def test_a_user_message_after_results_goes_to_the_same_process(self):
        # It goes with the results (doc/claude-relay-warm-delivery-plan.md, Part 2).
        context = InteractionContext((Message('user', 'two'),))
        sample = self.model.sample(context, tools=TOOLS)
        runtime = self.model._runtime
        context.extend(sample.context_items())
        context.extend([*(ToolResult(call.call_id, 'done') for call in sample.tool_calls), Message('user', 'new context')])
        result = self.model.sample(context, tools=TOOLS)
        self.assertEqual(result.last_assistant_text, 'done|done +new context')
        self.assertIs(self.model._runtime, runtime)

    def launch_options(self):
        return ['--endpoint-api', 'claude-relay', '--model', 'fixture-model',
                '--claude-relay-launcher', str(RELAY), '--claude-relay-socket', str(self.socket),
                '--claude-relay-server-uid', str(os.getuid()), '--claude-relay-cli-version', '2.1.0-fixture',
                '--no-user-model-catalog', '--claude-relay-generation-timeout', '5']

    def test_factory_and_catalog_configuration(self):
        args = build_parser('test').parse_args(self.launch_options())
        model = build_model(args)
        self.addCleanup(model.close)
        self.assertIsInstance(model, ClaudeRelayModel)
        self.assertIsNone(prepare_namespace(args).model_binding.endpoint.url)
        for flag, value in (('--endpoint-url', 'http://localhost:9999'), ('--endpoint-api-key', 'not-secret'),
                            ('--compaction-mode', 'provider'), ('--max-output-tokens', '10')):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                build_model(build_parser('test').parse_args(self.launch_options() + [flag, value]))

    def test_headless_cli_and_auto_through_real_relay_with_synthetic_native(self):
        path = self.root / 'conversation.jsonl'
        env = {**os.environ, 'HOME': str(self.root)}
        result = subprocess.run(['/usr/bin/python3', '-m', 'pythia.interaction.cli', *self.launch_options(),
                                 '--headless', '--prompt', 'text-only', '--toolset', 'none',
                                 '--save', str(path), '--resume', 'False', '--cwd', str(self.root)],
                                cwd=ROOT, env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        context = load_interaction_save(path)
        self.assertIn('cold:text-only', [item.content for item in context.items if isinstance(item, Message)])
        self.assertFalse(any(item.specs for item in context if isinstance(item, Tools)))
        self.assertNotIn('exec_command runs without a sandbox', result.stderr)
        path = self.root / 'auto'
        result = subprocess.run(['/usr/bin/python3', '-m', 'pythia.interaction.auto', *self.launch_options(),
                                 '--headless', '--prompt', 'text-only', '--watcher-observe-only',
                                 '--save', str(path), '--cwd', str(self.root)],
                                cwd=ROOT, env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('claude_relay_launcher', (path / 'config.json').read_text())
        context = load_interaction_save(path / 'contexts/1.jsonl')
        self.assertIn('cold:text-only', [item.content for item in context.items if isinstance(item, Message)])
        catalog = next(item for item in context.items if isinstance(item, Tools))
        self.assertEqual({tool.name for tool in catalog.specs}, DEFAULT_TOOLS)
        # Auto's opt-out, as the CLI's: main keeps only its bound tools (none
        # with an observe-only watcher), and headless stderr says so.
        path = self.root / 'auto-no-tools'
        result = subprocess.run(['/usr/bin/python3', '-m', 'pythia.interaction.auto', *self.launch_options(),
                                 '--headless', '--prompt', 'text-only', '--watcher-observe-only',
                                 '--enable-default-tools', 'False',
                                 '--save', str(path), '--cwd', str(self.root)],
                                cwd=ROOT, env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        context = load_interaction_save(path / 'contexts/1.jsonl')
        self.assertFalse(any(item.specs for item in context if isinstance(item, Tools)))
        self.assertIn('Note: default model tools are disabled.', result.stderr)
        self.assertNotIn('unsandboxed', result.stderr)

    def test_cli_and_auto_execute_host_command_sessions_through_mcp(self):
        for frontend in ('cli', 'auto'):
            path = self.root / ('commands.jsonl' if frontend == 'cli' else 'auto-commands')
            options = ['--resume', 'False'] if frontend == 'cli' else ['--watcher-observe-only']
            result = subprocess.run([
                '/usr/bin/python3', '-I', '-S', '-c',
                'import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); '
                'runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)',
                str(ROOT), f'pythia.interaction.{frontend}', *self.launch_options(),
                '--headless', '--prompt', 'host-command-tools', '--cwd', str(self.root), '--save', str(path), *options,
            ], cwd=ROOT, env={**os.environ, 'HOME': str(self.root)}, capture_output=True, text=True, timeout=20)
            with self.subTest(frontend=frontend):
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                context = load_interaction_save(path if frontend == 'cli' else path / 'contexts/1.jsonl')
                tools = next(item for item in context if isinstance(item, Tools))
                # The CLI adds icron's tool, on by default.
                self.assertEqual({tool.name for tool in tools.specs},
                                 DEFAULT_TOOLS | ({'icron'} if frontend == 'cli' else set()))
                self.assertEqual([item.name for item in context if isinstance(item, ToolCall)], ['exec_command', 'write_stdin'])
                results = [item for item in context if isinstance(item, ToolResult)]
                self.assertEqual(len(results), 2)
                self.assertTrue(all(item.success for item in results))
                output = '\n'.join(item.output for item in results)
                self.assertIn(json.dumps({'host_uid': os.getuid(), 'host_cwd': str(self.root)}), output)
                self.assertIn('relay-host-session-ok', output)
                if frontend == 'cli':
                    self.assertIn('exec_command runs without a sandbox', result.stderr)
                    self.assertIn('[cli] Warning: Claude Relay host tools run as the Pythia user, '
                                  'outside the Claude sandbox.', result.stderr)
                else:  # headless auto prints its notices on stderr too
                    self.assertIn('Warning: local tools are unsandboxed', result.stderr)
                    self.assertIn('Warning: #1 (main) runs Claude Relay host tools as the Pythia '
                                  'user, outside the Claude sandbox.', result.stderr)

    def test_headless_second_interrupt_retires_a_live_model_before_generation_deadline(self):
        # The first SIGINT stops without cancelling the sample in flight; the
        # second cancels it, retiring the live model.
        save = self.root / 'interrupted.jsonl'
        with subprocess.Popen(['/usr/bin/python3', '-m', 'pythia.interaction.cli', *self.launch_options(),
                               '--claude-relay-generation-timeout', '60', '--headless', '--prompt', 'park',
                               '--toolset', 'none', '--save', str(save), '--resume', 'False'],
                              cwd=ROOT, env={**os.environ, 'HOME': str(self.root)},
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                deadline = time.monotonic() + 5
                while not save.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(save.exists())
                time.sleep(.4)
                process.send_signal(signal.SIGINT)
                time.sleep(.5)
                self.assertIsNone(process.poll())
                process.send_signal(signal.SIGINT)
                _, errors = process.communicate(timeout=7)
                self.assertEqual(process.returncode, 130, errors)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)


if __name__ == '__main__':
    unittest.main()
