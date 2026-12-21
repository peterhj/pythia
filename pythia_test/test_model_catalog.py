from __future__ import annotations

from pythia_test.interaction_helpers import chat_endpoint
from pythia_test.interaction_helpers import messages_endpoint
from pythia_test.interaction_helpers import responses_endpoint
from pythia_test.interaction_helpers import codex_model

from contextlib import ExitStack
from dataclasses import FrozenInstanceError
from dataclasses import replace
import importlib.util
import json
import sys
import unittest
from unittest import mock

import pythia.interaction as interaction
from pythia.interaction import ChatCompletionsEndpoint
from pythia.interaction import ChatCompletionsModel
from pythia.interaction import CodexAuth
from pythia.interaction import CodexResponsesModel
from pythia.interaction import EndpointSpec
from pythia.interaction import Init
from pythia.interaction import MAX_TIMEOUT_SECONDS
from pythia.interaction import Message
from pythia.interaction import MessagesEndpoint
from pythia.interaction import MessagesModel
from pythia.interaction import ModelCatalog
from pythia.interaction import ModelConfigurationError
from pythia.interaction import InteractionContext
from pythia.interaction import ModelLimits
from pythia.interaction import ModelSpec
from pythia.interaction import ModelTimeouts
from pythia.interaction import ResponsesDefaults
from pythia.interaction import ResponsesModel
from pythia.interaction import SampleParamDefaults
from pythia.interaction import SampleParams
from pythia.interaction import StreamingResponsesEndpoint
from pythia.interaction import TINKER_CHAT_COMPLETIONS_API_URL
from pythia.interaction import USER_AGENT
from pythia.interaction import cli
from pythia.interaction import demo
from pythia.interaction import get_model_spec
from pythia.interaction import list_model_specs
from pythia.interaction import messages
from pythia.interaction import model_catalog
from pythia.interaction import model_config
from pythia.interaction import responses
from pythia.interaction.model_config import build_model
from pythia.interaction.model_config import prepare_namespace
from pythia.interaction.model_config import supports_account_services


_CODEX_PRESETS = (
    ("codex-gpt-5.6-sol", "gpt-5.6-sol", {}, None, "chatgpt"),
    ("codex-gpt-5.6-sol-medium", "gpt-5.6-sol", {"effort": "medium"}, None, "chatgpt"),
    ("codex-gpt-5.6-sol-max", "gpt-5.6-sol", {"effort": "max"}, None, "chatgpt"),
    ("codex-gpt-6-astra", "gpt-6-astra", {"summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6-astra-medium", "gpt-6-astra", {"effort": "medium", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6-astra-max", "gpt-6-astra", {"effort": "max", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6-sol", "gpt-6-sol", {"summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6-sol-medium", "gpt-6-sol", {"effort": "medium", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6-sol-max", "gpt-6-sol", {"effort": "max", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6-luna", "gpt-6-luna", {"summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6-luna-medium", "gpt-6-luna", {"effort": "medium", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6-luna-max", "gpt-6-luna", {"effort": "max", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.1-sol", "gpt-6.1-sol", {"summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.1-sol-medium", "gpt-6.1-sol", {"effort": "medium", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.1-sol-max", "gpt-6.1-sol", {"effort": "max", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.1-terra", "gpt-6.1-terra", {"summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.1-terra-medium", "gpt-6.1-terra", {"effort": "medium", "summary": "auto"}, "low",
     "chatgpt"),
    ("codex-gpt-6.1-terra-max", "gpt-6.1-terra", {"effort": "max", "summary": "auto"}, "low",
     "chatgpt"),
    ("codex-gpt-6.2-astra", "gpt-6.2-astra", {"summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-astra-low", "gpt-6.2-astra", {"effort": "low", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-astra-medium", "gpt-6.2-astra", {"effort": "medium", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-astra-high", "gpt-6.2-astra", {"effort": "high", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-astra-xhigh", "gpt-6.2-astra", {"effort": "xhigh", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-astra-max", "gpt-6.2-astra", {"effort": "max", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-sol", "gpt-6.2-sol", {"summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-sol-low", "gpt-6.2-sol", {"effort": "low", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-sol-medium", "gpt-6.2-sol", {"effort": "medium", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-sol-high", "gpt-6.2-sol", {"effort": "high", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-sol-xhigh", "gpt-6.2-sol", {"effort": "xhigh", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.2-sol-max", "gpt-6.2-sol", {"effort": "max", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.3-astra", "gpt-6.3-astra", {"summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.3-astra-low", "gpt-6.3-astra", {"effort": "low", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.3-astra-medium", "gpt-6.3-astra", {"effort": "medium", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.3-astra-high", "gpt-6.3-astra", {"effort": "high", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.3-astra-xhigh", "gpt-6.3-astra", {"effort": "xhigh", "summary": "auto"}, "low", "chatgpt"),
    ("codex-gpt-6.3-astra-max", "gpt-6.3-astra", {"effort": "max", "summary": "auto"}, "low", "chatgpt"),
    ("muse-spark-1.3", "muse-spark-1.3-contributor", {}, None, "meta"),
    ("muse-spark-1.3-xhigh", "muse-spark-1.3-contributor", {"effort": "xhigh"}, None, "meta"),
)


class ModelCatalogTests(unittest.TestCase):
    def test_presets_preserve_routes_defaults_limits_and_request_payloads(self):
        self.assertEqual(tuple(spec.name for spec in list_model_specs("codex")),
                         tuple(row[0] for row in _CODEX_PRESETS))
        for name, wire_model, reasoning, verbosity, provider in _CODEX_PRESETS:
            with self.subTest(name=name):
                spec = get_model_spec("codex", name)
                self.assertIsInstance(spec, ModelSpec)
                self.assertEqual(spec.endpoint.model, wire_model)
                self.assertEqual(spec.responses, ResponsesDefaults(
                    reasoning_effort=reasoning.get("effort"),
                    reasoning_summary=reasoning.get("summary"), text_verbosity=verbosity,
                ))
                expected_url = (model_catalog.META_RESPONSES_API_URL if provider == "meta"
                                else model_catalog.CODEX_RESPONSES_API_URL)
                self.assertEqual(spec.endpoint.url, expected_url + "/responses")
                self.assertEqual(
                    spec.endpoint.auth,
                    "env:META_API_KEY" if provider == "meta" else "codex-oauth-login",
                )
                limits = (
                    ModelLimits()
                    if provider == "meta"
                    else ModelLimits(872_000, 1_000_000, 128_000)
                )
                self.assertEqual(spec.limits, limits)
                self.assertTrue(spec.source)

                model = codex_model(model=name, auth=CodexAuth("FAKE"),
                                            identifier_factory=lambda: "fixed-turn")
                context = InteractionContext((Init("session"), Message("user", "Hello.")))
                payload, _ = model._build_request_payload(context, (), None)
                self.assertEqual(model.endpoint.url, expected_url + "/responses")
                self.assertEqual(model.endpoint.model, wire_model)
                self.assertEqual(payload["model"], wire_model)
                self.assertEqual(payload.get("reasoning", {}), reasoning)
                self.assertEqual(payload.get("text"), None if verbosity is None else {"verbosity": verbosity})
                self.assertEqual(
                    model.auto_compaction_context_tokens,
                    limits.auto_compaction_context_tokens,
                )
                self.assertEqual(model.max_context_tokens, limits.max_context_tokens)
                self.assertEqual(model.max_output_tokens, limits.max_output_tokens)
                for field in (
                    "auto_compaction_context_tokens",
                    "max_context_tokens",
                    "max_output_tokens",
                ):
                    self.assertNotIn(field, payload)

    def test_aliases_are_identical_but_effort_presets_are_distinct(self):
        fable = get_model_spec("messages", "claude-fable-5.1")
        self.assertIs(get_model_spec("messages", " claude-fable-5.1 "), fable)
        self.assertEqual(fable.aliases, ())
        self.assertIsNone(get_model_spec("messages", "claude-fable-5-1"))  # Wire ID, not a selector.
        # Fable has no built-in aliases; check alias identity on an aliased copy.
        aliased = model_catalog.ModelCatalog((replace(fable, aliases=("fable",)),))
        self.assertIs(aliased.get_model_spec("messages", " fable "),
                      aliased.get_model_spec("messages", "claude-fable-5.1"))
        self.assertEqual(
            fable.limits,
            ModelLimits(
                auto_compaction_context_tokens=872_000,
                max_context_tokens=1_000_000,
                max_output_tokens=128_000,
            ),
        )
        self.assertEqual(fable.endpoint.auth, "env:ANTHROPIC_API_KEY")
        self.assertIsNone(fable.responses)
        self.assertEqual(model_catalog.thaw_json(fable.extra_sample_params), {"thinking": {"type": "adaptive"}})

        fable_max = get_model_spec("messages", "claude-fable-5.1-max")
        self.assertIs(
            get_model_spec("messages", " claude-fable-5.1-max "),
            fable_max,
        )
        self.assertEqual(fable_max.aliases, ())
        self.assertEqual(fable_max.endpoint.model, "claude-fable-5-1")
        self.assertIs(fable_max.limits, fable.limits)
        self.assertIs(fable_max.endpoint, fable.endpoint)
        self.assertEqual(model_catalog.thaw_json(fable_max.extra_sample_params), {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "max"},
        })

        self.assertEqual(len(list_model_specs()), 97)
        for base_name, preset_name in (("codex-gpt-5.6-sol", "codex-gpt-5.6-sol-medium"),
                                       ("codex-gpt-6-astra", "codex-gpt-6-astra-max"),
                                       ("codex-gpt-6.1-sol", "codex-gpt-6.1-sol-max"),
                                       ("codex-gpt-6.1-terra", "codex-gpt-6.1-terra-medium"),
                                       ("codex-gpt-6.2-astra", "codex-gpt-6.2-astra-max"),
                                       ("codex-gpt-6.2-sol", "codex-gpt-6.2-sol-high"),
                                       ("codex-gpt-6.3-astra", "codex-gpt-6.3-astra-max"),
                                       ("muse-spark-1.3", "muse-spark-1.3-xhigh")):
            base = get_model_spec("codex", base_name)
            preset = get_model_spec("codex", preset_name)
            self.assertIsNot(base, preset)
            self.assertIs(base.limits, preset.limits)
            self.assertIs(base.endpoint, preset.endpoint)
            self.assertNotEqual(base.responses, preset.responses)
        with self.assertRaises(ValueError):
            get_model_spec("codex-responses", "codex-gpt-6-astra")

    def test_gpt_prefix_selects_the_route_and_suffix_sets_only_the_effort(self):
        parser = cli._build_parser()
        context = InteractionContext((Init("session"), Message("user", "Hello.")))
        gpt = [row for row in _CODEX_PRESETS if row[-1] == "chatgpt"]
        self.assertEqual([s.name for s in list_model_specs("responses")],
                         [name.removeprefix("codex-") for name, *_ in gpt])
        routes = (
            ("codex-", "codex", CodexResponsesModel, model_catalog.CODEX_RESPONSES_API_URL,
             "codex-oauth-login", "login-token"),
            ("", "responses", ResponsesModel, model_catalog.OPENAI_RESPONSES_API_URL,
             "env:OPENAI_API_KEY", "api-key"),
        )
        with mock.patch.dict("os.environ", {"OPENAI_API_KEY": "api-key"}, clear=True), mock.patch.object(
            responses, "load_codex_auth", return_value=CodexAuth("login-token", "test-account"),
        ):
            for prefix, api, adapter, url, auth, token in routes:
                for codex_name, wire, reasoning, verbosity, _ in gpt:
                    selector = prefix + codex_name.removeprefix("codex-")
                    with self.subTest(selector=selector):
                        model = build_model(parser.parse_args(["--model", selector]))
                        self.assertIsInstance(model, adapter)
                        self.assertIs(model.binding.spec, get_model_spec(api, selector))
                        self.assertIs(model.binding.spec.endpoint, get_model_spec(api, prefix + wire).endpoint)
                        self.assertEqual(model.binding.limits, get_model_spec("codex", codex_name).limits)
                        self.assertEqual(model.endpoint.url, url + "/responses")
                        self.assertEqual(model.binding.endpoint.auth, auth)
                        self.assertEqual(model.binding.supports_account_services, api == "codex")
                        payload, state = model._build_request_payload(context, (), None)
                        headers = model._build_headers(state)
                        self.assertEqual(headers["Authorization"], f"Bearer {token}")
                        self.assertEqual(headers["Accept"], "text/event-stream" if api == "codex" else "application/json")
                        self.assertEqual(headers.get("ChatGPT-Account-ID"),
                                         "test-account" if api == "codex" else None)
                        self.assertEqual("session_id" in headers, api == "codex")
                        self.assertEqual(payload["model"], wire)
                        self.assertIs(payload["stream"], api == "codex")
                        self.assertEqual(payload.get("reasoning", {}), reasoning)
                        self.assertEqual(payload.get("text"), {"verbosity": verbosity} if verbosity else None)

    def test_gpt_6_2_without_prefix_requires_api_key_not_codex_login(self):
        for selector in ("gpt-6.2-sol-low", "gpt-6.3-astra-low"):
            with self.subTest(selector=selector):
                args = cli._build_parser().parse_args(["--model", selector])
                with mock.patch.dict("os.environ", {}, clear=True), mock.patch.object(
                    responses, "load_codex_auth", side_effect=AssertionError("unexpected Codex login"),
                ), self.assertRaisesRegex(ModelConfigurationError, "OPENAI_API_KEY"):
                    build_model(args)

    def test_gpt_6_2_does_not_advertise_unsupported_efforts_or_change_other_apis(self):
        for wire in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"):
            for prefix, owner in (("", "responses"), ("codex-", "codex")):
                for effort in ("none", "minimal", "ultra", "persistent", "MAX"):
                    selector = f"{prefix}{wire}-{effort}"
                    with self.subTest(selector=selector):
                        self.assertEqual(model_catalog.BUILTIN_MODEL_CATALOG.matches(selector), ())
                selector = f"{prefix}{wire}"
                for api in ("codex", "responses", "chat-completions", "messages", "claude-relay"):
                    if api == owner:
                        continue
                    with self.subTest(selector=selector, api=api):
                        binding = model_catalog.BUILTIN_MODEL_CATALOG.bind(api, selector)
                        self.assertIsNone(binding.spec)
                        self.assertEqual(binding.endpoint.model, selector)

    def test_fable_max_uses_output_effort(self):
        context = InteractionContext((Message("user", "Hello."),))
        cases = (
            ("claude-fable-5.1", None),
            ("claude-fable-5.1-max", "max"),
        )
        for name, effort in cases:
            with self.subTest(name=name):
                model = MessagesModel(messages_endpoint(
                    api_url="https://api.anthropic.com",
                    model=name,
                    max_output_tokens=100,
                    api_key="FAKE",
                ))

                payload = model._build_request_payload(context, (), None)

                self.assertEqual(payload["model"], "claude-fable-5-1")
                self.assertNotIn("reasoning", payload)
                self.assertEqual(payload["thinking"], {"type": "adaptive"})
                if effort is None:
                    self.assertNotIn("output_config", payload)
                else:
                    self.assertEqual(
                        payload["output_config"],
                        {"effort": effort},
                    )

    def test_claude_presets_request_adaptive_thinking_and_max_presets_max_effort(self):
        context = InteractionContext((Message("user", "Hello."),))
        specs = list_model_specs("messages")
        self.assertTrue(specs)
        # Fable 5.2, Opus, Sonnet and Haiku (base and -max presets) also request summarized
        # thinking.
        summarized = {"claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5",
                      "claude-haiku-5-5"}
        haiku = [spec.name for spec in specs if spec.endpoint.model == "claude-haiku-5-5"]
        self.assertEqual(haiku, ["claude-haiku-5.5", "claude-haiku-5.5-max"])
        for spec in specs:
            with self.subTest(name=spec.name):
                payload = MessagesModel(messages_endpoint(
                    api_url="https://api.anthropic.com", model=spec.name, api_key="FAKE",
                ))._build_request_payload(context, (), None)
                self.assertEqual(payload["model"], spec.endpoint.model)
                thinking = {"type": "adaptive"}
                if spec.endpoint.model in summarized:
                    thinking["display"] = "summarized"
                self.assertEqual(payload["thinking"], thinking)
                if spec.name.endswith("-max"):
                    self.assertEqual(payload["output_config"], {"effort": "max"})
                else:
                    self.assertNotIn("output_config", payload)

    def test_fable_5_2_is_anthropic_s_messages_preset_with_summarized_thinking(self):
        spec = get_model_spec("messages", "claude-fable-5.2")
        self.assertEqual(spec.endpoint, EndpointSpec(
            "messages", model_catalog.ANTHROPIC_MESSAGES_API_URL + "/v1/messages",
            model="claude-fable-5-2", auth="env:ANTHROPIC_API_KEY",
        ))
        self.assertEqual(spec.limits, ModelLimits(
            auto_compaction_context_tokens=872_000, max_context_tokens=1_000_000,
            max_output_tokens=128_000,
        ))
        self.assertIsNone(spec.responses)
        self.assertIn("/models/fable-5-2/overview", spec.source)
        thinking = {"thinking": {"type": "adaptive", "display": "summarized"}}
        self.assertEqual(model_catalog.thaw_json(spec.extra_sample_params), thinking)
        maximum = get_model_spec("messages", "claude-fable-5.2-max")
        self.assertEqual((maximum.endpoint, maximum.limits), (spec.endpoint, spec.limits))
        self.assertEqual(model_catalog.thaw_json(maximum.extra_sample_params),
                         {**thinking, "output_config": {"effort": "max"}})

    def test_inkling_2_small_is_tinker_s_chat_completions_preset(self):
        spec = get_model_spec("chat-completions", "inkling-2-small")
        self.assertEqual(spec.endpoint, EndpointSpec(
            "chat-completions", TINKER_CHAT_COMPLETIONS_API_URL + "/chat/completions",
            model="thinkingmachines/Inkling-2-Small", auth="env:TINKER_API_KEY",
        ))
        self.assertEqual(spec.endpoint.environment_variable, "TINKER_API_KEY")
        self.assertEqual(spec.limits, ModelLimits(
            auto_compaction_context_tokens=872_000, max_context_tokens=1_000_000,
        ))
        self.assertIsNone(spec.responses)
        self.assertEqual(spec.aliases, ())
        self.assertEqual(model_catalog.thaw_json(spec.extra_sample_params), {})
        self.assertTrue(spec.source)
        binding = interaction.BUILTIN_MODEL_CATALOG.bind(None, " inkling-2-small ")
        self.assertIs(binding.spec, spec)
        self.assertEqual(binding.endpoint, spec.endpoint)
        self.assertEqual(binding.origin, "builtin")
        payload = ChatCompletionsModel(ChatCompletionsEndpoint(
            binding=binding, api_key="FAKE",
        ))._build_request_payload(InteractionContext((Message("user", "Hello."),)), (), None)
        self.assertEqual(payload["model"], "thinkingmachines/Inkling-2-Small")
        for field in ("max_tokens", "max_completion_tokens", "reasoning_effort", "temperature", "top_p"):
            self.assertNotIn(field, payload)

    def test_gemini_4_presets_are_interactions_presets_with_summaries_and_their_highest_level(self):
        limits = ModelLimits(
            auto_compaction_context_tokens=983_040, max_context_tokens=1_048_576,
            max_output_tokens=65_536,
        )
        # Hydrogen and Neon go up to xhigh; Carbon, up to high. None takes max.
        for name, highest in (("gemini-4-hydrogen", "xhigh"), ("gemini-4-neon", "xhigh"),
                              ("gemini-4-carbon", "high")):
            base = get_model_spec("gemini-interactions", name)
            top = get_model_spec("gemini-interactions", f"{name}-{highest}")
            self.assertEqual(base.endpoint, EndpointSpec(
                "gemini-interactions", model_catalog.GEMINI_INTERACTIONS_API_URL,
                model=name, auth="env:GEMINI_API_KEY",
            ))
            self.assertIs(top.endpoint, base.endpoint)
            self.assertEqual(base.limits, limits)
            self.assertIs(top.limits, base.limits)
            self.assertEqual(top.aliases, ())
            self.assertTrue(base.source)
            # The model's default level, and its highest.
            self.assertEqual(model_catalog.thaw_json(base.extra_sample_params),
                             {"generation_config": {"thinking_summaries": "auto"}})
            self.assertEqual(model_catalog.thaw_json(top.extra_sample_params), {
                "generation_config": {"thinking_summaries": "auto", "thinking_level": highest},
            })
            # "gemini" names the same profile, and the name alone selects it.
            self.assertIs(get_model_spec("gemini", name), base)
            self.assertIs(interaction.BUILTIN_MODEL_CATALOG.bind(None, f" {name}-{highest} ").spec, top)
        # No preset is a generateContent one: a name selects one API.
        self.assertEqual(list_model_specs("gemini-legacy"), ())

    def test_gemini_4_helium_presets_cover_all_five_levels_and_gemini_helium_aliases(self):
        limits = ModelLimits(
            auto_compaction_context_tokens=983_040, max_context_tokens=1_048_576,
            max_output_tokens=65_536,
        )
        levels = ("minimal", "low", "medium", "high", "xhigh")
        self.assertEqual(
            tuple(spec.name for spec in list_model_specs("gemini-interactions")),
            (
                "gemini-4-hydrogen", "gemini-4-hydrogen-xhigh",
                "gemini-4-neon", "gemini-4-neon-xhigh",
                "gemini-4-carbon", "gemini-4-carbon-high",
                "gemini-4-helium", *(f"gemini-4-helium-{level}" for level in levels),
            ),
        )
        base = get_model_spec("gemini-interactions", "gemini-4-helium")
        self.assertEqual(base.endpoint, EndpointSpec(
            "gemini-interactions", model_catalog.GEMINI_INTERACTIONS_API_URL,
            model="gemini-helium", auth="env:GEMINI_API_KEY",
        ))
        self.assertEqual(base.limits, limits)
        self.assertEqual(base.aliases, ("gemini-helium",))
        self.assertTrue(base.source)
        for suffix, level in (("", None), *((f"-{lvl}", lvl) for lvl in levels)):
            canonical = f"gemini-4-helium{suffix}"
            alias = f"gemini-helium{suffix}"
            with self.subTest(canonical=canonical):
                spec = get_model_spec("gemini-interactions", canonical)
                self.assertIs(spec.endpoint, base.endpoint)
                self.assertIs(spec.limits, base.limits)
                self.assertEqual(spec.aliases, (alias,))
                expected_config = {"thinking_summaries": "auto"}
                if level is not None:
                    expected_config["thinking_level"] = level
                self.assertEqual(
                    model_catalog.thaw_json(spec.extra_sample_params),
                    {"generation_config": expected_config},
                )
                for selector in (canonical, alias):
                    self.assertIs(get_model_spec("gemini-interactions", selector), spec)
                    self.assertIs(get_model_spec("gemini", selector), spec)
                    self.assertIs(interaction.BUILTIN_MODEL_CATALOG.bind(None, f" {selector} ").spec, spec)
        for prefix in ("gemini-4-helium", "gemini-helium"):
            for unsupported in ("max", "none", "ultra", "XHIGH"):
                selector = f"{prefix}-{unsupported}"
                with self.subTest(selector=selector):
                    self.assertEqual(model_catalog.BUILTIN_MODEL_CATALOG.matches(selector), ())
            for api in ("gemini-legacy", "codex", "responses", "messages", "chat-completions", "claude-relay"):
                self.assertIsNone(get_model_spec(api, prefix))

    def test_unknown_models_and_other_profiles_do_not_inherit_presets(self):
        self.assertEqual(tuple(spec.name for spec in list_model_specs("chat-completions")),
                         ("inkling-2-small",))
        for profile in ("codex", "responses", "chat-completions"):
            for spec in list_model_specs():
                if spec.endpoint.api == profile:
                    continue
                for name in (spec.name, *spec.aliases):
                    self.assertIsNone(get_model_spec(profile, name))
        # The older bare wire model IDs still aren't Codex presets.
        for name in (None, "", "unknown", "CODEX-GPT-6-ASTRA", "codex-gpt-6-astra-low",
                     "codex-gpt-5.6-sol-high", "muse-spark-1.3-max",
                     "gpt-5.6-sol", "gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol",
                     "gpt-6.1-terra"):
            with self.subTest(name=name):
                self.assertIsNone(get_model_spec("codex", name))
        for name in ("claude-fable-5.3", "claude-fable-5-1-20260901", "claude-fable-5-1-high",
                     "codex-gpt-6-astra", "claude-haiku-5-5", "claude-fable-5-2"):
            self.assertIsNone(get_model_spec("messages", name))
        self.assertIsNone(get_model_spec("codex", "claude-fable-5.1"))
        for profile in ("codex", "messages"):
            self.assertIsNone(get_model_spec(profile, "inkling-2-small"))
        for name in ("thinkingmachines/Inkling-2-Small", "Inkling-2-Small", "inkling-2-small-max"):
            self.assertIsNone(get_model_spec("chat-completions", name))

    def test_generic_responses_and_chat_completions_remain_pass_through(self):
        for spec in list_model_specs():
            for name in (spec.name, *spec.aliases):
                with self.subTest(name=name):
                    context = InteractionContext((Message("user", "Hello."),))
                    if spec.endpoint.api != "responses":
                        model = ResponsesModel(responses_endpoint(
                            api_url="https://proxy.example.test/v1", model=name, bearer_token="FAKE",
                        ))
                        payload, state = model._build_request_payload(context, (), None)
                        self.assertEqual(payload["model"], name)
                        self.assertNotIn("reasoning", payload)
                        self.assertNotIn("text", payload)
                        self.assertIsNone(model.auto_compaction_context_tokens)
                        self.assertIsNone(model.max_context_tokens)
                        self.assertIsNone(model.max_output_tokens)
                        self.assertNotIn("session_id", model._build_headers(state))
                    if spec.endpoint.api != "chat-completions":
                        chat = ChatCompletionsModel(chat_endpoint("http://localhost", model=name))
                        self.assertEqual(chat._build_request_payload(context, (), None)["model"], name)

    def test_catalog_is_immutable_and_rejects_colliding_selectors(self):
        spec = get_model_spec("messages", "claude-fable-5.1")
        for obj, field, value in ((spec, "name", "other"), (spec.limits, "max_context_tokens", 1),
                                  (spec.endpoint, "url", "https://other.test")):
            with self.assertRaises(FrozenInstanceError):
                setattr(obj, field, value)
        with self.assertRaises(TypeError):
            model_catalog._MODEL_INDEX[("messages", "other")] = spec
        aliased = replace(spec, aliases=("fable",))
        for specs in (
            (spec, spec),
            (aliased, replace(aliased, name="other")),  # Colliding alias.
            (aliased, replace(aliased, name="fable", aliases=())),
            (replace(spec, aliases=(spec.name,)),),
        ):
            with self.assertRaisesRegex(ValueError, "duplicate model selector"):
                model_catalog._build_index(specs)
        other_profile = replace(
            aliased,
            endpoint=replace(aliased.endpoint, api="responses"),
        )
        self.assertEqual(len(model_catalog._build_index((aliased, other_profile))), 4)

    def test_catalog_validation(self):
        for field in (
            "auto_compaction_context_tokens",
            "max_context_tokens",
            "max_output_tokens",
        ):
            for value in (True, 0, -1, 1.5, "100"):
                with self.assertRaises(ValueError):
                    ModelLimits(**{field: value})
        with self.assertRaises(ValueError):
            ModelLimits(auto_compaction_context_tokens=200, max_context_tokens=100)
        spec = get_model_spec("messages", "claude-fable-5.1")
        for fields in ({"name": ""}, {"endpoint": "bad"},
                       {"aliases": "alias"}, {"aliases": [" "]},
                       {"responses": ResponsesDefaults(reasoning_effort="max")}):
            with self.assertRaises((TypeError, ValueError)):
                replace(spec, **fields)
        with self.assertRaises(ValueError):
            get_model_spec("unknown-profile", "model")

    def test_import_and_lookup_do_not_access_credentials_or_network(self):
        module_name = "_isolated_interaction_model_catalog"
        module_spec = importlib.util.spec_from_file_location(module_name, model_catalog.__file__)
        module = importlib.util.module_from_spec(module_spec)
        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, {module_name: module}))
            for target in ("os.environ.get", "builtins.open", "pathlib.Path.read_text",
                           "urllib.request.urlopen"):
                stack.enter_context(mock.patch(target, side_effect=AssertionError("unexpected effect")))
            module_spec.loader.exec_module(module)
            self.assertEqual(len(module.list_model_specs()), 97)
            self.assertEqual(
                module.get_model_spec("codex", "muse-spark-1.3").endpoint.auth,
                "env:META_API_KEY",
            )
            self.assertIsNone(module.get_model_spec("responses", "codex-gpt-6-astra"))

    def test_model_timeouts_validate_and_apply_only_to_their_api(self):
        self.assertEqual(ModelTimeouts(), ModelTimeouts(*(None,) * 5))
        self.assertIsInstance(ModelTimeouts(request_seconds=600).request_seconds, float)
        self.assertEqual(ModelTimeouts(stop_seconds=MAX_TIMEOUT_SECONDS).stop_seconds, MAX_TIMEOUT_SECONDS)
        for value in (0, -1, True, float("inf"), float("nan"), "600", MAX_TIMEOUT_SECONDS + 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ModelTimeouts(request_seconds=value)
        with self.assertRaises(FrozenInstanceError):
            ModelTimeouts().request_seconds = 1
        fable = get_model_spec("messages", "claude-fable-5.1")
        self.assertTrue(all(spec.timeouts == ModelTimeouts() for spec in list_model_specs()))
        with self.assertRaises(TypeError):
            replace(fable, timeouts={"request_seconds": 600})
        with self.assertRaisesRegex(ValueError, "require Claude Relay"):
            replace(fable, timeouts=ModelTimeouts(generation_seconds=600))
        relay = ModelSpec(
            name="relay", endpoint=EndpointSpec("claude-relay", None, "claude-opus-5-5", "runtime"),
            timeouts=ModelTimeouts(generation_seconds=2400),
        )
        with self.assertRaisesRegex(ValueError, "no HTTP model requests"):
            replace(relay, timeouts=ModelTimeouts(request_seconds=600))
        registry = ModelCatalog((replace(fable, timeouts=ModelTimeouts(request_seconds=1800)), relay))
        self.assertEqual(registry.bind("messages", "claude-fable-5.1").timeouts.request_seconds, 1800.0)
        self.assertEqual(registry.bind("claude-relay", "relay").timeouts.generation_seconds, 2400.0)
        # Pass-through models use the built-in defaults.
        self.assertEqual(registry.bind("messages", "unlisted").timeouts, ModelTimeouts())

    def test_sample_param_defaults_validate_and_apply_only_to_apis_that_send_them(self):
        self.assertEqual(SampleParamDefaults(), SampleParamDefaults(None, None))
        defaults = SampleParamDefaults(temperature=1, top_p=0)
        self.assertEqual((defaults.temperature, defaults.top_p), (1.0, 0.0))
        self.assertIsInstance(defaults.temperature, float)
        for name, value in (("temperature", -0.1), ("temperature", True), ("temperature", "0.5"),
                            ("temperature", float("inf")), ("temperature", float("nan")),
                            ("temperature", 10 ** 400), ("top_p", 1.5), ("top_p", -0.1),
                            ("top_p", False)):
            with self.subTest(name=name, value=value):
                # SampleParams' rules, exception types, and messages.
                with self.assertRaises((TypeError, ValueError)) as expected:
                    SampleParams(**{name: value})
                with self.assertRaises(type(expected.exception)) as raised:
                    SampleParamDefaults(**{name: value})
                self.assertEqual(str(raised.exception), str(expected.exception))
        with self.assertRaises(FrozenInstanceError):
            SampleParamDefaults().temperature = 1.0
        self.assertTrue(all(spec.sample_params == SampleParamDefaults() for spec in list_model_specs()))
        fable = get_model_spec("messages", "claude-fable-5.1")
        with self.assertRaises(TypeError):
            replace(fable, sample_params={"temperature": 1.0})
        relay = ModelSpec(
            name="relay", endpoint=EndpointSpec("claude-relay", None, "claude-opus-5-5", "runtime"),
        )
        for spec in (get_model_spec("codex", "codex-gpt-6-astra"), relay):
            with self.subTest(api=spec.endpoint.api), self.assertRaisesRegex(
                ValueError, "^Codex and Claude Relay requests carry no temperature or top_p",
            ):
                replace(spec, sample_params=SampleParamDefaults(top_p=0.9))
        generic = ModelSpec(
            name="generic",
            endpoint=EndpointSpec("responses", "https://api.example.test/v1/responses", "served", "none"),
            sample_params=SampleParamDefaults(temperature=0.2),
        )
        registry = ModelCatalog((replace(fable, sample_params=SampleParamDefaults(temperature=1.0)), generic))
        self.assertEqual(registry.bind("messages", "claude-fable-5.1").sample_params.temperature, 1.0)
        self.assertEqual(registry.bind("responses", "generic").sample_params, SampleParamDefaults(temperature=0.2))
        # Pass-through models send none.
        self.assertEqual(registry.bind("messages", "unlisted").sample_params, SampleParamDefaults())

    def test_cli_and_demo_help_list_catalog_presets_and_aliases(self):
        for frontend in (cli, demo):
            parser = frontend._build_parser()
            model_help = next(action.help for action in parser._actions if action.dest == "model")
            for spec in list_model_specs():
                for name in (spec.name, *spec.aliases):
                    self.assertIn(name, model_help)
            self.assertIn("META_API_KEY", model_help)
            # Request settings: typed Responses defaults, then extra sample params as sent.
            self.assertIn("codex-gpt-6-astra-max (codex, effort=max, summary=auto, verbosity=low)", model_help)
            self.assertIn('claude-opus-5.5-max (messages, '
                          'thinking={"type":"adaptive","display":"summarized"}, '
                          'output_config={"effort":"max"}, ANTHROPIC_API_KEY)', model_help)
            self.assertNotIn("codex-gpt-6-astra-low", model_help)
            self.assertNotIn("muse-spark-1.3-max", model_help)
            self.assertEqual(parser.parse_args(["--model", "future-model"]).model, "future-model")

    def test_help_escapes_percent_in_extra_sample_params(self):
        # argparse %-formats help strings; an unescaped "%" would crash --help.
        # A hyphen-free name: argparse may wrap lines at hyphens.
        spec = replace(get_model_spec("messages", "claude-fable-5.1"), name="pct",
                       extra_sample_params={"metadata": {"note": "100% literal"}})
        with mock.patch.object(model_config, "list_model_specs", return_value=(spec,)):
            text = cli._build_parser().format_help()
        self.assertIn('pct (messages, metadata={"note":"100% literal"}, ANTHROPIC_API_KEY)',
                      " ".join(text.split()))


class CatalogAuthParityTests(unittest.TestCase):
    def test_meta_environment_defaults_and_explicit_auth_url_and_file_precedence(self):
        with mock.patch.dict("os.environ", {"META_API_KEY": " env-token "}, clear=True):
            model = codex_model(model="muse-spark-1.3")
            self.assertEqual(model.endpoint.bearer_token, "env-token")
            with mock.patch.object(responses, "_load_default_model_auth",
                                   side_effect=AssertionError("must use explicit auth")):
                model = codex_model(
                    model="muse-spark-1.3", auth=CodexAuth("explicit-token"),
                    api_url="https://proxy.example.test", request_timeout_seconds=7,
                )
            self.assertEqual(model.endpoint.bearer_token, "explicit-token")
            self.assertEqual(
                model.endpoint.url,
                "https://proxy.example.test/responses",
            )
            self.assertEqual(model.endpoint.request_timeout_seconds, 7)
            for options in ({"codex_home": "/fake-home"}, {"auth_file": "/fake-auth.json"}):
                with self.subTest(options=options):
                    with mock.patch.object(responses, "load_codex_auth", return_value=CodexAuth("file-token")) as load:
                        model = codex_model(model="muse-spark-1.3", **options)
                    load.assert_called_once_with(
                        auth_file=model.binding.endpoint.auth_file,
                    )
                    self.assertEqual(model.endpoint.bearer_token, "file-token")
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ModelConfigurationError, "META_API_KEY"):
                codex_model(model="muse-spark-1.3-xhigh")

    def test_frontend_messages_auth_and_chat_defaults_do_not_cross_profiles(self):
        with mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "anthropic-token",
                                            "META_API_KEY": "meta-token"}, clear=True):
            for flags, expected in (([], "anthropic-token"), ([
                "--endpoint-auth", "supplied",
                "--endpoint-api-key", "explicit",
            ], "explicit")):
                args = demo._build_parser().parse_args([
                    "--endpoint-api", "messages", "--model", "claude-fable-5.1",
                    "--max-output-tokens", "100", *flags,
                ])
                self.assertEqual(build_model(args).endpoint.api_key, expected)
            args = demo._build_parser().parse_args([
                "--endpoint-api", "chat-completions",
                "--model", "muse-spark-1.3",
            ])
            model = build_model(args)
            self.assertEqual(
                model.endpoint.url,
                "http://127.0.0.1:8000/v1/chat/completions",
            )
            self.assertIsNone(model.endpoint.api_key)
            self.assertNotIn("anthropic-token", repr(list_model_specs()))
            self.assertNotIn("meta-token", repr(list_model_specs()))

    def test_inkling_2_small_reads_tinker_key_and_sends_tinker_route(self):
        class Stop(Exception):
            """Raised by the opener once it has seen a request."""

        seen = []

        def opener(request, **_kwargs):
            seen.append(request)
            raise Stop()

        with mock.patch.dict("os.environ", {"TINKER_API_KEY": "tinker-token"}, clear=True):
            args = prepare_namespace(cli._build_parser().parse_args(["--model", "inkling-2-small"]))
            self.assertEqual(args.model_api, "chat-completions")
            model = build_model(args, opener=opener)
            with self.assertRaises(Stop):
                model.sample(InteractionContext((Init("session-1"), Message("user", "Hello."))))
            self.assertNotIn("tinker-token", repr(list_model_specs()))
        [request] = seen
        self.assertEqual(request.full_url, TINKER_CHAT_COMPLETIONS_API_URL + "/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer tinker-token")
        self.assertEqual(request.get_header("User-agent"), USER_AGENT)
        body = json.loads(request.data)
        self.assertEqual(body["model"], "thinkingmachines/Inkling-2-Small")
        self.assertNotIn("max_tokens", body)
        with mock.patch.dict("os.environ", {}, clear=True):
            args = prepare_namespace(cli._build_parser().parse_args(["--model", "inkling-2-small"]))
            with self.assertRaisesRegex(ValueError, "credential is unavailable"):
                build_model(args)

    def test_account_services_require_actual_trusted_route_not_just_model_identity(self):
        parser = cli._build_parser()
        official = parser.parse_args([
            "--endpoint-api", "codex", "--model", "codex-gpt-6-astra",
        ])
        self.assertTrue(supports_account_services(official))

        custom = parser.parse_args([
            "--endpoint-api", "codex", "--model", "codex-gpt-6-astra",
            "--endpoint-url", "https://proxy.example.test/responses",
            "--endpoint-auth", "none",
        ])
        self.assertFalse(supports_account_services(custom))

        wrong_auth = parser.parse_args([
            "--endpoint-api", "codex", "--model", "codex-gpt-6-astra",
            "--endpoint-auth", "env:OTHER_TOKEN",
        ])
        self.assertFalse(supports_account_services(wrong_auth))

        messages_args = parser.parse_args([
            "--endpoint-api", "messages", "--model", "codex-gpt-6-astra",
        ])
        self.assertFalse(supports_account_services(messages_args))


if __name__ == "__main__":
    unittest.main()
