"""Golden tests for ACI versioning, tool order, and dynamic service invariance."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pythia.interaction import cli
from pythia.interaction.aci import ACI_VERSION, tools_digest
from pythia.interaction.context import InteractionContext
from pythia.interaction.default_environment import DefaultEnvironment
from pythia.interaction.environment import Environment, Tool, ToolOutcome, ToolSpec
from pythia.interaction.items import Init, Tools
from pythia.interaction.loop.icron import Icron
from pythia.interaction.save import SaveError, interaction_item_from_dict, interaction_item_to_dict
from pythia.interaction.services import (
    SERVICES_NAME,
    SERVICES_SENTENCE,
    Service,
    Services,
    build_motd,
)
from pythia_test.interaction_helpers import seed_cli_save
from pythia_test.test_interaction_cli import _Model, _Terminal


_EXPECTED_ACI_V1_ORDER = ("icron", "exec_command", "write_stdin", "update_plan", "apply_patch")
_EXPECTED_ACI_V1_DIGEST = "02181d99bc5f33044edce67849645300196708eba17cd47448390d0f9519bec7"


class ACITests(unittest.TestCase):
    def test_default_icron_tool_order_and_golden_digest(self):
        icron = Icron()
        services = Services()
        icron.provide(SERVICES_NAME, services, sentence=SERVICES_SENTENCE, reference=services.help)
        with DefaultEnvironment(leading_tools=(icron.tool(),)) as env:
            specs = env.tool_specs
            self.assertEqual(ACI_VERSION, 1)
            self.assertEqual(tuple(spec.name for spec in specs), _EXPECTED_ACI_V1_ORDER)
            self.assertEqual(
                tools_digest(specs),
                _EXPECTED_ACI_V1_DIGEST,
                "Default ACI v1 tool surface changed; bump ACI_VERSION, update doc/aci.md, "
                "and update _EXPECTED_ACI_V1_DIGEST.",
            )

    def test_dynamic_services_and_motd_do_not_change_tools_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            motd_file = Path(tmp) / "MOTD.md"
            motd_file.write_text("Initial note.\n", encoding="utf-8")
            icron = Icron()
            services = Services()
            icron.provide(SERVICES_NAME, services, sentence=SERVICES_SENTENCE,
                          reference=services.help)
            icron.provide_help("motd", lambda: build_motd(
                services=services, identity={"name": "alice"}, motd_file=motd_file,
            ))
            with DefaultEnvironment(leading_tools=(icron.tool(),)) as env:
                before = tools_digest(env.tool_specs)
                services.register(Service(name="demo", value=object(), summary="Demo service"))
                motd_file.write_text("Updated operator note.\n", encoding="utf-8")
                self.assertIn("Updated operator note.", icron.help("motd"))
                self.assertIn("demo", icron.help("services"))
                self.assertEqual(tools_digest(env.tool_specs), before)
                services.unregister("demo")
                self.assertEqual(tools_digest(env.tool_specs), before)

    def test_tools_aci_version_round_trip_and_legacy_omission(self):
        legacy = Tools()
        encoded_legacy = interaction_item_to_dict(legacy)
        self.assertNotIn("aci_version", encoded_legacy)
        self.assertIsNone(interaction_item_from_dict(encoded_legacy).aci_version)
        versioned = Tools(aci_version=ACI_VERSION)
        encoded = interaction_item_to_dict(versioned)
        self.assertEqual(encoded["aci_version"], ACI_VERSION)
        self.assertEqual(interaction_item_from_dict(encoded), versioned)
        with self.assertRaises(ValueError):
            Tools(aci_version=-1)
        with self.assertRaises(ValueError):
            Tools(aci_version=True)  # type: ignore[arg-type]
        with self.assertRaises(SaveError):
            interaction_item_from_dict({"type": "tools", "specs": [], "aci_version": "1"})


class ACIResumeNoticeTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_from_legacy_and_same_specs_newer_aci_emits_notice(self):
        spec = ToolSpec("probe", "Probe", {})
        env = Environment((Tool(spec, lambda args, timeout_seconds=None: ToolOutcome("ok")),))
        with tempfile.TemporaryDirectory() as tmp:
            save = Path(tmp) / "session.jsonl"
            seed_cli_save(save, InteractionContext((Init("saved"), Tools(env.tool_specs))))
            terminal = _Terminal(lambda t, e, s: t.key("c-d") if s == "idle" else None)
            model = _Model(save)
            args = cli._build_parser().parse_args(["--resume"])
            with mock.patch.dict("os.environ", {"PYTHIA_REGISTRY": "none"}):
                result = await cli._run(model, env, terminal, args, save)
            self.assertEqual(result, 0)
            texts = [item.text for item in terminal.items]
            self.assertIn("[cli] Note: resumed save predates ACI versioning (now v1).", texts)
            # Specs matched, so [tools] shows once from replay and is not re-displayed on append.
            self.assertEqual(texts.count("[tools] probe"), 1, texts)


if __name__ == "__main__":
    unittest.main()
