"""Endpoint authority and catalog/CLI request semantics (offline)."""

from pythia_test.interaction_helpers import chat_endpoint
from pythia_test.interaction_helpers import codex_model

from dataclasses import replace
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from pythia.interaction import (
    BUILTIN_MODEL_CATALOG, ConfigError, EndpointSpec, InteractionConfig, InteractionContext,
    Message, ModelConfigurationError, ModelSpec, ModelLimits, ResponsesModel, parse_model_catalog,
)
from pythia.interaction import cli, demo, responses
from pythia.interaction._auto_config import resolve_config, namespace
from pythia.interaction.chat_completions import ChatCompletionsEndpoint, ChatCompletionsModel
from pythia.interaction.messages import MessagesEndpoint, MessagesModel
from pythia.interaction.codex_auth import CodexAuth
from pythia.interaction.model_config import (
    build_model, prepare_namespace, supports_account_services, supports_login,
)


V2 = '''[catalog]
version = 4
[model.local-max]
endpoint.api = chat-completions
endpoint.url = http://127.0.0.1:8000/custom/invoke/
endpoint.model = wire-model
endpoint.auth = none
aliases = ["local"]
limits.auto_compaction_context_tokens = 100000
limits.max_context_tokens = 150000
extra_sample_params.thinking = {"type": "enabled"}
extra_sample_params.reasoning_effort = "max"
'''


def prepared(*flags, catalog=None):
    return prepare_namespace(cli._build_parser().parse_args(flags), catalog)


def ctx():
    return InteractionContext((Message("user", "hello"),))


class EndpointSpecTests(unittest.TestCase):
    def test_exact_urls_auth_and_connection_identity(self):
        endpoint = EndpointSpec("chat-completions", "https://host.test/prefix/invoke/", "wire", "env:KEY")
        self.assertEqual(endpoint.url, "https://host.test/prefix/invoke/")
        self.assertEqual(endpoint.environment_variable, "KEY")
        self.assertEqual(endpoint.connection_identity, replace(endpoint, model="other").connection_identity)
        for changes in ({"url": "https://user:password@host.test"}, {"auth": "env:BAD-NAME"},
                        {"auth": "environment"}, {"auth": "codex-login"}, {"auth_file": "unused"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(endpoint, **changes)

    def test_model_definition_has_one_endpoint(self):
        original = BUILTIN_MODEL_CATALOG.get_model_spec("codex", "codex-gpt-6-astra")
        changed = replace(
            original,
            endpoint=replace(original.endpoint, model="renamed"),
        )
        self.assertEqual(changed.endpoint.model, "renamed")
        self.assertEqual(original.endpoint.model, "gpt-6-astra")

    def test_old_route_catalog_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_model_catalog('''[catalog]
version = 1
[model.example]
api = chat-completions
api_model = wire
route.provider = label
route.api_url = http://host.test
route.auth_source = explicit
''')

    def test_v2_needs_no_provider_and_granular_patches_preserve_endpoint(self):
        registry = parse_model_catalog(V2)
        spec = registry.get_model_spec("chat-completions", "local")
        self.assertEqual(spec.endpoint.auth, "none")
        changed = parse_model_catalog('''[catalog]
version = 4
[model.local-max]
override = true
limits.max_context_tokens = 200000
extra_sample_params.thinking = {"type": "disabled"}
''', base=registry).get_model_spec("chat-completions", "local")
        self.assertEqual(changed.endpoint, spec.endpoint)
        self.assertEqual(changed.limits.max_context_tokens, 200000)
        self.assertEqual(dict(changed.extra_sample_params["thinking"]), {"type": "disabled"})

    def test_mixed_and_incomplete_schemas_rejected(self):
        for text in (V2.replace("version = 4", "version = 1"), V2 + "route.api = chat-completions\n",
                     V2 + "api_model = other\n", V2.replace("endpoint.auth = none\n", ""),
                     V2.replace("endpoint.model = wire-model", "endpoint.model = null")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_model_catalog(text)
        with self.assertRaises((ValueError, TypeError)):
            replace(
                BUILTIN_MODEL_CATALOG.specs[0],
                endpoint=replace(BUILTIN_MODEL_CATALOG.specs[0].endpoint, model=None),
            )
        with self.assertRaises(ValueError):
            parse_model_catalog(V2.replace('extra_sample_params.thinking = {"type": "enabled"}\n', '')
                                .replace('extra_sample_params.reasoning_effort = "max"', 'extra_sample_params = null'))

    def test_credentialed_url_change_requires_explicit_auth_rebinding(self):
        registry = parse_model_catalog(V2.replace('endpoint.auth = none', 'endpoint.auth = env:KEY'))
        with self.assertRaisesRegex(ValueError, "endpoint-auth"):
            registry.bind(name="local", endpoint_url="https://other.test/infer")
        with self.assertRaises(ValueError):
            parse_model_catalog('''[catalog]
version=4
[model.local-max]
override=true
endpoint.url=https://other.test/infer
''', base=registry)
        binding = registry.bind(name="local", endpoint_url="https://other.test/infer", endpoint_auth="env:KEY")
        self.assertEqual(binding.endpoint.url, "https://other.test/infer")


class EndpointRuntimeTests(unittest.TestCase):
    def test_selector_is_distinct_from_endpoint_model_and_url(self):
        registry = parse_model_catalog(V2)
        args = prepared("--model", "local", "--endpoint-model", "wire-override", catalog=registry)
        model = build_model(args)
        config = InteractionConfig.from_namespace(args)
        self.assertEqual(args.model_binding.selector, "local")
        self.assertEqual(model.endpoint.url, "http://127.0.0.1:8000/custom/invoke/")
        payload = model._build_request_payload(ctx(), (), config.snapshot().sample_params())
        self.assertEqual(payload["model"], "wire-override")
        self.assertEqual(payload["reasoning_effort"], "max")

    def test_endpoint_only_cli_does_not_resolve_wire_id_as_catalog_selector(self):
        args = prepared("--endpoint-api", "chat-completions", "--endpoint-model", "gpt-6-astra",
                        "--endpoint-url", "http://localhost:8000/infer", "--endpoint-auth", "none")
        self.assertIsNone(args.model_binding.spec)
        self.assertIsNone(args.model_binding.selector)
        self.assertEqual(build_model(args).endpoint.url, "http://localhost:8000/infer")
        self.assertIsNone(InteractionConfig.from_namespace(args).get("auto_compaction_context_tokens"))
        self.assertEqual(
            cli._build_parser().parse_args([
                "--endpoint-api", "messages",
            ]).model_api,
            "messages",
        )

    def test_old_endpoint_flags_are_rejected(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr", io.StringIO()):
            cli._build_parser().parse_args(["--api-url", "http://host"])
        with self.assertRaises(SystemExit), mock.patch("sys.stderr", io.StringIO()):
            cli._build_parser().parse_args(["--model-api", "messages"])

    def test_prepared_raw_mutations_cannot_override_actual_url_model_or_login_file(self):
        with tempfile.TemporaryDirectory() as directory:
            args = prepared("--model", "codex-gpt-6-astra", "--endpoint-auth-home", directory)
            endpoint = args.model_binding.endpoint
            args.endpoint_url = "https://another.example.test/infer"
            args.endpoint_model = "other-wire"
            args.model = "other-selector"
            args.codex_auth_file = "/must-not-read"
            with mock.patch.object(responses, "load_codex_auth", return_value=CodexAuth("FAKE")) as load:
                model = build_model(args)
            self.assertEqual(model.endpoint.url, endpoint.url)
            self.assertEqual(model.binding.endpoint.model, endpoint.model)
            self.assertEqual(supports_account_services(args), model.binding.supports_account_services)
            load.assert_called_once_with(auth_file=endpoint.auth_file)

    def test_bound_transport_constructors_reject_late_url_changes(self):
        binding = parse_model_catalog(V2).bind(name="local")
        with self.assertRaises(TypeError):
            ChatCompletionsEndpoint(
                binding=binding,
                api_url="http://different.example.test",
            )
        binding = BUILTIN_MODEL_CATALOG.bind("codex", "codex-gpt-6-astra")
        with self.assertRaises(TypeError):
            responses.CodexResponsesModel(
                binding=binding,
                api_url="https://other.example.test",
            )

    def test_environment_requirement_does_not_depend_on_catalog_origin(self):
        changed = parse_model_catalog('''[catalog]
version = 4
[model.claude-fable-5.1]
override = true
source = metadata only
''')
        for registry in (BUILTIN_MODEL_CATALOG, changed):
            with self.subTest(registry=registry), mock.patch.dict("os.environ", {}, clear=True):
                args = prepared("--model", "claude-fable-5.1", catalog=registry)
                with self.assertRaisesRegex(ValueError, "credential"):
                    build_model(args)
                anonymous = prepared("--model", "claude-fable-5.1", "--endpoint-auth", "none", catalog=registry)
                self.assertIsNone(build_model(anonymous).endpoint.api_key)

    def test_explicit_env_and_supplied_credentials(self):
        with mock.patch.dict("os.environ", {"ENDPOINT_KEY": "fake-env"}):
            args = prepared("--endpoint-model", "wire", "--endpoint-auth", "env:ENDPOINT_KEY")
            self.assertEqual(build_model(args).endpoint.api_key, "fake-env")
            args.api_key = "stale-raw"
            self.assertEqual(build_model(args).endpoint.api_key, "fake-env")
        args = prepared("--endpoint-model", "wire", "--endpoint-auth", "supplied")
        with self.assertRaisesRegex(ValueError, "credential"):
            build_model(args)
        args = prepared("--endpoint-model", "wire", "--endpoint-auth", "supplied", "--endpoint-api-key", "fake")
        self.assertEqual(build_model(args).endpoint.api_key, "fake")
        with self.assertRaises(ValueError):
            prepared("--endpoint-auth", "none", "--endpoint-api-key", "fake")

    def test_messages_uses_exact_endpoint_model_and_anonymous_headers(self):
        args = prepared("--endpoint-api", "messages", "--endpoint-url", "http://host.test/custom/messages",
                        "--endpoint-model", "wire", "--endpoint-auth", "none", "--max-output-tokens", "77")
        model = build_model(args)
        self.assertEqual(model.endpoint.url, "http://host.test/custom/messages")
        self.assertEqual(model._build_request_payload(ctx(), (), None)["model"], "wire")
        self.assertIsNone(model.endpoint.api_key)

    def test_anonymous_generic_responses_requires_no_dummy_bearer(self):
        spec = EndpointSpec("responses", "http://host.test/custom/respond", "wire", "none")
        registry = type(BUILTIN_MODEL_CATALOG)((ModelSpec(name="test", endpoint=spec),))
        model = codex_model(binding=registry.bind(name="test"))
        self.assertIsNone(model.endpoint.bearer_token)
        self.assertNotIn("Authorization", model._build_headers(responses._ProviderState()))
        snapshot = model._checked_credential()
        self.assertIsNone(snapshot.auth)
        self.assertEqual(model.endpoint.url, spec.url)
        from pythia_test.test_responses import _FakeSSEResponse, _message_event, _completed_event
        requests = []
        def opener(request, **kwargs):
            requests.append(request)
            return _FakeSSEResponse(_message_event(0, "done"), _completed_event())
        model._opener = opener
        self.assertEqual(model.sample(ctx()).last_assistant_text, "done")
        self.assertEqual(requests[0].full_url, spec.url)
        self.assertIsNone(requests[0].get_header("Authorization"))

    def test_real_request_builders_send_exact_urls_and_no_anonymous_auth(self):
        class Response:
            status = 200
            headers = {}
            def __init__(self, payload):
                self.payload = payload
            def read(self):
                return json.dumps(self.payload).encode()
            def close(self):
                pass
        for api in ("chat-completions", "messages"):
            with self.subTest(api=api):
                args = prepared("--endpoint-api", api, "--endpoint-url", "http://host.test/exact/",
                                "--endpoint-model", "wire", "--endpoint-auth", "none", "--max-output-tokens", "77")
                model = build_model(args)
                requests = []
                payload = ({"choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]}
                           if api == "chat-completions" else
                           {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"})
                def opener(request, **kwargs):
                    requests.append(request)
                    return Response(payload)
                model._opener = opener
                self.assertEqual(model.sample(ctx()).last_assistant_text, "done")
                self.assertEqual(requests[0].full_url, "http://host.test/exact/")
                self.assertIsNone(requests[0].get_header("Authorization"))
                self.assertIsNone(requests[0].get_header("X-api-key"))

    def test_auto_endpoint_fields_override_catalog_values(self):
        registry = parse_model_catalog(V2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.json"
            path.write_text(json.dumps({"version": 3, "worker": {
                "endpoint_url": "http://host.test/exact", "endpoint_model": "worker-wire",
                "endpoint_auth": "none",
            }}))
            # Main's model with its own endpoint; the worker's file route wins for it.
            settings = resolve_config(
                path, {"endpoint_url": "http://launch.test/exact"},
                role_models={1: "local"}, catalog=registry,
            )
            endpoint = namespace(settings[2], registry).model_binding.endpoint
            self.assertEqual(endpoint.url, "http://host.test/exact")
            self.assertEqual(endpoint.model, "worker-wire")


class StandaloneResponsesFrontendTests(unittest.TestCase):
    LOCAL = "http://127.0.0.1:9/v1/responses"

    def test_cli_and_demo_build_the_standalone_route_with_pi(self):
        with mock.patch.dict("os.environ", {"OPENAI_API_KEY": "env-key"}):
            for frontend in (cli, demo):
                with self.subTest(frontend=frontend.__name__):
                    args = prepare_namespace(frontend._build_parser().parse_args(
                        ["--endpoint-api", "responses", "--model", "gpt-test"]
                    ))
                    model = build_model(args)
                    self.assertIsInstance(model, ResponsesModel)
                    self.assertEqual(
                        (model.endpoint.url, model.endpoint.model, model.binding.endpoint.auth),
                        ("https://api.openai.com/v1/responses", "gpt-test", "env:OPENAI_API_KEY"),
                    )
                    self.assertEqual(InteractionConfig.from_namespace(args).get("compaction_mode"),
                                     "coldstart,warmpi:2")
                    self.assertFalse(supports_account_services(args))

    def test_credentials_urls_and_required_options(self):
        flags = ("--endpoint-api", "responses", "--model", "gpt-test")
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                build_model(prepared(*flags))
            supplied = build_model(prepared(*flags, "--endpoint-api-key", "literal"))
            self.assertEqual(supplied.binding.endpoint.auth, "supplied")
            self.assertEqual(supplied.endpoint.bearer_token, "literal")
            # The default OpenAI key never follows a changed URL implicitly.
            with self.assertRaisesRegex(ValueError, "requires explicit --endpoint-auth"):
                prepared(*flags, "--endpoint-url", self.LOCAL)
            local = build_model(prepared(*flags, "--endpoint-url", self.LOCAL, "--endpoint-auth", "none"))
            self.assertEqual((local.endpoint.url, local.endpoint.bearer_token), (self.LOCAL, None))
            with self.assertRaisesRegex(ConfigError, "no provider compaction"):
                build_model(prepared(*flags, "--endpoint-url", self.LOCAL, "--endpoint-auth", "none",
                                     "--compaction-mode", "provider"))
        with self.assertRaisesRegex(ValueError, "--model is required with --endpoint-api responses"):
            build_model(prepared("--endpoint-api", "responses"))
        with self.assertRaisesRegex(
            ValueError,
            "Endpoint auth paths require endpoint-auth codex-oauth-login or gemini-oauth-login",
        ):
            prepared(*flags, "--endpoint-auth-home", "/nonexistent")

    def test_user_catalog_responses_model_is_selected_by_name(self):
        registry = parse_model_catalog('''[catalog]
version = 4
[model.public-test]
endpoint.api = responses
endpoint.url = https://api.example.test/v1/responses
endpoint.model = public-wire
endpoint.auth = env:PUBLIC_TEST_KEY
''')
        with mock.patch.dict("os.environ", {"PUBLIC_TEST_KEY": "public-key"}):
            model = build_model(prepared("--model", "public-test", catalog=registry))
        self.assertIsInstance(model, ResponsesModel)
        self.assertEqual(
            (model.endpoint.url, model.endpoint.model, model.endpoint.bearer_token),
            ("https://api.example.test/v1/responses", "public-wire", "public-key"),
        )

    def test_auto_accepts_the_responses_api(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.json"
            path.write_text(json.dumps({"version": 3, "worker": {
                "endpoint_url": self.LOCAL, "endpoint_auth": "none",
            }}))
            # The worker's route names no model: main's model and API, elsewhere.
            settings = resolve_config(
                path, {"model_api": "responses"}, role_models={1: "gpt-test"},
                catalog=BUILTIN_MODEL_CATALOG,
            )
            binding = namespace(settings[2], BUILTIN_MODEL_CATALOG).model_binding
        self.assertEqual((binding.api, binding.endpoint.url, binding.endpoint.auth),
                         ("responses", self.LOCAL, "none"))

    def test_codex_login_is_an_alias_for_codex_oauth_login(self):
        official = "https://chatgpt.com/backend-api/codex/responses"
        old_spec = EndpointSpec("codex", official, "gpt-6-astra", "codex-login")
        new_spec = EndpointSpec("codex", official, "gpt-6-astra", "codex-oauth-login")
        self.assertEqual(old_spec.auth, "codex-oauth-login")
        self.assertEqual(old_spec.connection_identity, new_spec.connection_identity)

        catalog = parse_model_catalog(f"""
[catalog]
version = 4
[model.custom-codex]
endpoint.api = codex
endpoint.url = {official}
endpoint.model = gpt-6-astra
endpoint.auth = codex-login
""")
        self.assertEqual(catalog.get_model_spec("codex", "custom-codex").endpoint.auth, "codex-oauth-login")

        with tempfile.TemporaryDirectory() as directory:
            auth_file = str(Path(directory) / "auth.json")
            via_old = prepared(
                "--endpoint-api", "codex", "--model", "codex-gpt-6-astra",
                "--endpoint-auth", "codex-login", "--endpoint-auth-file", auth_file,
            )
            via_new = prepared(
                "--endpoint-api", "codex", "--model", "codex-gpt-6-astra",
                "--endpoint-auth", "codex-oauth-login", "--endpoint-auth-file", auth_file,
            )
            self.assertEqual(via_old.model_binding.endpoint.auth, "codex-oauth-login")
            self.assertEqual(
                via_old.model_binding.endpoint.connection_identity,
                via_new.model_binding.endpoint.connection_identity,
            )

            # Saved auto role with legacy endpoint_auth keeps codex_auth_file.
            path = Path(directory) / "contexts.json"
            path.write_text(json.dumps({
                "version": 3,
                "main": {
                    "model_api": "codex",
                    "model": "codex-gpt-6-astra",
                    "endpoint_auth": "codex-login",
                    "codex_auth_file": auth_file,
                },
            }))
            settings = resolve_config(path, {}, catalog=BUILTIN_MODEL_CATALOG)
            binding = namespace(settings[1], BUILTIN_MODEL_CATALOG).model_binding
            self.assertEqual(binding.endpoint.auth, "codex-oauth-login")
            self.assertEqual(binding.endpoint.auth_file, str(Path(auth_file).resolve()))

    def test_bind_endpoint_auth_file_and_chat_completions_env_and_key_file(self):
        codex_binding = BUILTIN_MODEL_CATALOG.bind(
            "codex", "codex-gpt-6-luna", endpoint_auth_file="/tmp/custom-codex-auth.json",
        )
        self.assertEqual(codex_binding.endpoint.auth, "codex-oauth-login")
        self.assertEqual(codex_binding.endpoint.auth_file, "/tmp/custom-codex-auth.json")

        with self.assertRaisesRegex(ValueError, "codex-oauth-login or gemini-oauth-login"):
            BUILTIN_MODEL_CATALOG.bind(
                "responses", "gpt-4o-2024-11-20", endpoint_auth_file="/tmp/auth.json",
            )

        # ChatCompletionsEndpoint automatically resolves env:NAME when api_key is omitted.
        env_binding = BUILTIN_MODEL_CATALOG.bind(
            "chat-completions",
            "gpt-4o-2024-11-20",
            endpoint_url="https://api.example.test/v1/chat/completions",
            endpoint_auth="env:CHAT_TEST_KEY",
        )
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ModelConfigurationError, "CHAT_TEST_KEY"):
                ChatCompletionsEndpoint(binding=env_binding)

        class _FakeHTTPResponse:
            status = 200
            headers = {}
            def read(self, _n=-1):
                return json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }).encode("utf-8")
            def close(self):
                pass

        seen_auth = []
        def opener(request, timeout=None):
            seen_auth.append(request.get_header("Authorization"))
            return _FakeHTTPResponse()

        from pythia.interaction import InteractionContext, Message
        ctx = InteractionContext((Message("user", "hi"),))
        with mock.patch.dict("os.environ", {"CHAT_TEST_KEY": "env-key-1"}):
            model = ChatCompletionsModel(ChatCompletionsEndpoint(binding=env_binding), opener=opener)
            model.sample(ctx)
            os.environ["CHAT_TEST_KEY"] = "env-key-2"
            model.sample(ctx)
        self.assertEqual(seen_auth, ["Bearer env-key-1", "Bearer env-key-2"])

        # ChatCompletionsEndpoint also supports api_key_file with per-sample rereads.
        seen_auth.clear()
        supplied_binding = BUILTIN_MODEL_CATALOG.bind(
            "chat-completions",
            "gpt-4o-2024-11-20",
            endpoint_url="https://api.example.test/v1/chat/completions",
            endpoint_auth="supplied",
        )
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "chat.key"
            key_file.write_text("file-chat-1\n", encoding="utf-8")
            model = ChatCompletionsModel(
                ChatCompletionsEndpoint(binding=supplied_binding, api_key_file=key_file),
                opener=opener,
            )
            model.sample(ctx)
            key_file.write_text("file-chat-2\n", encoding="utf-8")
            model.sample(ctx)
            self.assertEqual(seen_auth, ["Bearer file-chat-1", "Bearer file-chat-2"])
            with self.assertRaisesRegex(ModelConfigurationError, "at most one of api_key"):
                ChatCompletionsEndpoint(binding=supplied_binding, api_key="k", api_key_file=key_file)
            with self.assertRaisesRegex(ModelConfigurationError, "endpoint auth 'supplied'"):
                ChatCompletionsEndpoint(binding=env_binding, api_key_file=key_file)

    def test_chat_completions_binding_constructor_and_model_from_binding(self):
        from pythia.interaction import (
            CodexResponsesModel,
            GeminiInteractionsModel,
            GeminiLegacyModel,
            MessagesPrefixCaching,
            model_from_binding,
        )
        supplied_cc = BUILTIN_MODEL_CATALOG.bind(
            "chat-completions",
            "gpt-4o-2024-11-20",
            endpoint_url="https://api.example.test/v1/chat/completions",
            endpoint_auth="supplied",
        )
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "key.txt"
            key_file.write_text("file-token\n", encoding="utf-8")

            cc_direct = ChatCompletionsModel(
                binding=supplied_cc, api_key_file=key_file, request_timeout_seconds=42.0,
            )
            self.assertEqual(cc_direct.endpoint.request_timeout_seconds, 42.0)
            self.assertEqual(cc_direct.endpoint.api_key, "file-token")

            with self.assertRaisesRegex(ModelConfigurationError, "options: binding"):
                ChatCompletionsModel(cc_direct.endpoint, binding=supplied_cc)
            with self.assertRaisesRegex(TypeError, "binding must be ModelBinding"):
                ChatCompletionsModel()

            # model_from_binding dispatches across all HTTP APIs uniformly.
            m_cc = model_from_binding(supplied_cc, api_key_file=key_file, request_timeout_seconds=33.0)
            self.assertIsInstance(m_cc, ChatCompletionsModel)
            self.assertEqual(m_cc.endpoint.request_timeout_seconds, 33.0)

            m_resp = model_from_binding(
                BUILTIN_MODEL_CATALOG.bind("responses", "gpt-4o-2024-11-20", endpoint_auth="supplied"),
                api_key_file=key_file,
            )
            self.assertIsInstance(m_resp, ResponsesModel)
            self.assertFalse(m_resp._stream)

            m_resp_stream = model_from_binding(
                BUILTIN_MODEL_CATALOG.bind("responses", "gpt-4o-2024-11-20", endpoint_auth="supplied"),
                api_key_file=key_file,
                stream=True,
            )
            self.assertIsInstance(m_resp_stream, ResponsesModel)
            self.assertTrue(m_resp_stream._stream)

            m_codex = model_from_binding(
                BUILTIN_MODEL_CATALOG.bind("codex", "codex-gpt-6-luna", endpoint_auth="supplied"),
                api_key_file=key_file,
            )
            self.assertIsInstance(m_codex, CodexResponsesModel)
            self.assertTrue(m_codex._stream)

            m_msg = model_from_binding(
                BUILTIN_MODEL_CATALOG.bind(
                    "messages", "claude-sonnet-5.5", endpoint_auth="supplied",
                    endpoint_prefix_caching="1h",
                ),
                api_key_file=key_file,
            )
            self.assertIsInstance(m_msg, MessagesModel)
            self.assertEqual(m_msg.endpoint.prefix_caching, MessagesPrefixCaching(ttl="1h"))

            m_gi = model_from_binding(
                BUILTIN_MODEL_CATALOG.bind(
                    "gemini-interactions", "gemini-4.0-carbon", endpoint_auth="supplied",
                ),
                api_key_file=key_file,
            )
            self.assertIsInstance(m_gi, GeminiInteractionsModel)

            m_gl = model_from_binding(
                BUILTIN_MODEL_CATALOG.bind(
                    "gemini-legacy", "gemini-test", endpoint_auth="supplied",
                ),
                api_key_file=key_file,
            )
            self.assertIsInstance(m_gl, GeminiLegacyModel)

            with self.assertRaisesRegex(ModelConfigurationError, "does not support API 'claude-relay'"):
                model_from_binding(BUILTIN_MODEL_CATALOG.bind("claude-relay", "claude-code-opus-5.5"))


class DefaultModelPreparationTests(unittest.TestCase):
    def test_prepare_namespace_opt_in_precedence_and_overlays(self):
        cat = parse_model_catalog(
            "[catalog]\nversion = 4\n"
            "[defaults]\nmodel = gemini-4-helium-xhigh\n"
        )
        raw = cli._build_parser().parse_args([])
        # Default use_default_model=False keeps pass-through behavior.
        unchanged = prepare_namespace(raw, cat)
        self.assertIsNone(unchanged.model_binding.selector)
        self.assertEqual(unchanged.model_api, "chat-completions")
        # Opt-in resolves default without mutating raw args.
        resolved = prepare_namespace(raw, cat, use_default_model=True)
        self.assertIsNone(raw.model)
        self.assertEqual(resolved.model, "gemini-4-helium-xhigh")
        self.assertEqual(resolved.model_api, "gemini-interactions")
        self.assertEqual(resolved.model_binding.endpoint.model, "gemini-helium")
        self.assertFalse(supports_login(resolved))
        self.assertFalse(supports_account_services(resolved))
        # Login-based default populates supports_login / supports_account_services.
        codex_cat = parse_model_catalog(
            "[catalog]\nversion = 4\n[defaults]\nmodel = codex-gpt-6-astra\n"
        )
        codex_resolved = prepare_namespace(raw, codex_cat, use_default_model=True)
        self.assertTrue(supports_login(codex_resolved))
        self.assertTrue(supports_account_services(codex_resolved))
        # Non-route overlays still layer onto default_model.
        overlay_args = cli._build_parser().parse_args([
            "--endpoint-user-agent", "custom-ua",
            "--endpoint-error-retries", "3",
            "--extra-sample-params", '{"generation_config": {"thinking_level": "low"}}',
        ])
        overlaid = prepare_namespace(overlay_args, cat, use_default_model=True)
        self.assertEqual(overlaid.model, "gemini-4-helium-xhigh")
        self.assertEqual(overlaid.model_binding.endpoint.user_agent, "custom-ua")
        self.assertEqual(overlaid.model_binding.endpoint.error_retries, 3)
        self.assertEqual(overlaid.model_binding.extra_sample_params["generation_config"]["thinking_level"], "low")
        # Explicit model/endpoint/auth/api_key flags suppress default_model.
        for argv in (
            ["--model", ""],
            ["--endpoint-api", "chat-completions"],
            ["--endpoint-url", "http://127.0.0.1:8000/v1/chat/completions"],
            ["--endpoint-model", "custom-wire"],
            ["--endpoint-auth", "none"],
            ["--endpoint-api-key", "sk-test"],
        ):
            with self.subTest(argv=argv):
                args = cli._build_parser().parse_args(argv)
                res = prepare_namespace(args, cat, use_default_model=True)
                self.assertNotEqual(res.model_binding.selector, "gemini-4-helium-xhigh")

        # --no-user-model-catalog ignores user default.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "catalog.ini"
            cfg.write_text("[catalog]\nversion = 4\n[defaults]\nmodel = gemini-4-helium-xhigh\n", encoding="utf-8")
            no_cat_args = cli._build_parser().parse_args(["--no-user-model-catalog"])
            with mock.patch("pythia.interaction.model_catalog_config.default_model_catalog_path", return_value=cfg):
                res = prepare_namespace(no_cat_args, cli.frontend_catalog(no_cat_args), use_default_model=True)
            self.assertIsNone(res.model_binding.selector)


if __name__ == "__main__":
    unittest.main()
