"""Tests for CLI --toolset selection and deprecated tool-enable flags."""

from __future__ import annotations

from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

from pythia.interaction import Environment
from pythia.interaction import Message
from pythia.interaction import ModelSample
from pythia.interaction import cli
from pythia.interaction import demo
from pythia.interaction.toolsets import TOOLSETS
from pythia.interaction.toolsets import TOOLSET_ALIASES
from pythia.interaction.toolsets import TOOLSET_CODEX_CLASSIC
from pythia.interaction.toolsets import TOOLSET_DEFAULT
from pythia.interaction.toolsets import TOOLSET_ICRON
from pythia.interaction.toolsets import TOOLSET_NAMES
from pythia.interaction.toolsets import TOOLSET_NONE
from pythia.interaction.toolsets import parse_toolset
from pythia.interaction.toolsets import resolve_toolset
from pythia.interaction.ui_tool import UiPlugin


_CODEX_TOOLS = ["exec_command", "write_stdin", "update_plan", "apply_patch"]
_DEFAULT_TOOLS = ["icron", *_CODEX_TOOLS]


class ToolsetSpecTests(unittest.TestCase):
    def test_parse_toolset_canonicalizes_aliases_and_rejects_unknown_names(self):
        self.assertEqual(parse_toolset("default"), TOOLSET_DEFAULT)
        self.assertEqual(parse_toolset("codex-classic"), TOOLSET_CODEX_CLASSIC)
        self.assertEqual(parse_toolset("codex"), TOOLSET_CODEX_CLASSIC)
        self.assertEqual(parse_toolset("icron"), TOOLSET_ICRON)
        self.assertEqual(parse_toolset("none"), TOOLSET_NONE)
        self.assertEqual(TOOLSET_ALIASES, {"codex": "codex-classic"})
        self.assertEqual(
            TOOLSET_NAMES,
            ("default", "codex-classic", "codex", "icron", "none"),
        )
        for bad in ("", "CODEX", "Default", "ICRON", "classic", "all", 123):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_toolset(bad)

    def test_resolve_toolset_handles_explicit_and_legacy_namespaces(self):
        self.assertEqual(resolve_toolset(SimpleNamespace()), TOOLSETS["default"])
        self.assertEqual(
            resolve_toolset(SimpleNamespace(toolset=None, enable_default_tools=None)),
            TOOLSETS["default"],
        )
        self.assertEqual(
            resolve_toolset(SimpleNamespace(toolset="codex", enable_default_tools=None)),
            TOOLSETS["codex-classic"],
        )
        self.assertEqual(
            resolve_toolset(SimpleNamespace(toolset="codex-classic", enable_default_tools=True)),
            TOOLSETS["codex-classic"],
        )
        self.assertEqual(
            resolve_toolset(SimpleNamespace(toolset="icron", enable_default_tools=False)),
            TOOLSETS["icron"],
        )
        self.assertEqual(
            resolve_toolset(SimpleNamespace(toolset="none", enable_default_tools=None)),
            TOOLSETS["none"],
        )
        self.assertEqual(
            resolve_toolset(SimpleNamespace(enable_default_tools=False)),
            TOOLSETS["none"],
        )
        self.assertEqual(
            resolve_toolset(SimpleNamespace(enable_default_tools=True)),
            TOOLSETS["default"],
        )


class ToolsetParserTests(unittest.TestCase):
    def test_toolset_parses_all_values_without_warnings_and_normalizes_alias(self):
        parser = cli._build_parser()
        cases = (
            ([], None, "default"),
            (["--toolset", "default"], "default", "default"),
            (["--toolset=codex-classic"], "codex-classic", "codex-classic"),
            (["--toolset", "codex"], "codex-classic", "codex-classic"),
            (["--toolset", "icron"], "icron", "icron"),
            (["--toolset=none"], "none", "none"),
        )
        for argv, parsed_value, resolved_name in cases:
            with self.subTest(argv=argv), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                args = parser.parse_args(argv)
            self.assertEqual(args.toolset, parsed_value)
            self.assertIsNone(args.enable_default_tools)
            self.assertEqual(resolve_toolset(args).name, resolved_name)
            self.assertEqual(caught, [])

    def test_toolset_rejects_unknown_values_and_is_cli_only(self):
        parser = cli._build_parser()
        for bad in ("", "CODEX", "ICRON", "false"):
            with self.subTest(bad=bad), mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    parser.parse_args(["--toolset", bad])
                self.assertEqual(raised.exception.code, 2)
        demo_parser = demo._build_parser()
        self.assertFalse(hasattr(demo_parser.parse_args([]), "toolset"))
        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                demo_parser.parse_args(["--toolset", "none"])
        self.assertEqual(raised.exception.code, 2)

    def test_toolset_and_enable_default_tools_are_mutually_exclusive(self):
        parser = cli._build_parser()
        for argv in (
            ["--toolset", "codex", "--enable-default-tools", "False"],
            ["--toolset", "icron", "--enable-default-tools", "False"],
            ["--toolset", "default", "--enable-default-tools"],
            ["--enable-default-tools=False", "--toolset", "none"],
            ["--enable-default-tools", "--toolset", "codex-classic"],
        ):
            with self.subTest(argv=argv), \
                    warnings.catch_warnings(record=True), \
                    redirect_stderr(io.StringIO()) as err:
                warnings.simplefilter("always")
                with self.assertRaises(SystemExit) as raised:
                    parser.parse_args(argv)
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("not allowed with argument", err.getvalue())

    def test_deprecated_flags_warn_only_when_explicitly_set(self):
        parser = cli._build_parser()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            parser.parse_args([])
            parser.parse_args(["--toolset", "codex"])
            parser.parse_args(["--toolset", "icron"])
            parser.parse_args(["--toolset", "none"])
        self.assertEqual(caught, [])

        for argv, option_name in (
            (["--enable-default-tools"], "--enable-default-tools"),
            (["--enable-default-tools=False"], "--enable-default-tools"),
            (["--enable-icron"], "--enable-icron"),
            (["--enable-icron=False"], "--enable-icron"),
            (["--enable-experimental-icron"], "--enable-experimental-icron"),
            (["--enable-experimental-icron=False"], "--enable-experimental-icron"),
        ):
            with self.subTest(argv=argv), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                parser.parse_args(argv)
            future = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
            self.assertEqual(len(future), 1)
            self.assertIn(f"{option_name} is deprecated", future[0])
            self.assertIn("--toolset", future[0])


class ToolsetLaunchTests(unittest.TestCase):
    def _launch_headless(self, directory: Path, *options: str):
        seen = {}

        async def headless(model, environment, args, **kwargs):
            seen["env_type"] = type(environment)
            seen["tools"] = [spec.name for spec in environment.tool_specs]
            seen["icron"] = kwargs["icron"]
            seen["media"] = kwargs["media"]
            seen["ui"] = kwargs["ui"]
            seen["args"] = args
            return 0

        err = io.StringIO()
        with mock.patch.object(cli, "build_model", return_value=object()), \
                mock.patch.object(cli, "_run_headless", headless), \
                warnings.catch_warnings(record=True) as caught, \
                redirect_stderr(err):
            warnings.simplefilter("always")
            code = cli.main([
                "--headless", "--prompt", "hello",
                "--cwd", str(directory),
                "--save", str(directory / "session.jsonl"),
                *options,
            ])
        future = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
        return code, seen, future, err.getvalue()

    def test_toolsets_expose_exact_expected_tools_and_icron_state(self):
        cases = (
            ((), _DEFAULT_TOOLS, True, "default", []),
            (("--toolset", "default"), _DEFAULT_TOOLS, True, "default", []),
            (("--toolset", "codex-classic"), _CODEX_TOOLS, False, "codex-classic", []),
            (("--toolset", "codex"), _CODEX_TOOLS, False, "codex-classic", []),
            (("--toolset", "icron"), ["icron"], True, "icron", []),
            (("--toolset", "none"), [], False, "none", []),
            (("--enable-default-tools",), _DEFAULT_TOOLS, True, "default",
             ["--enable-default-tools is deprecated"]),
            (("--enable-default-tools=False",), [], False, "none",
             ["--enable-default-tools is deprecated"]),
            (("--toolset", "codex", "--enable-icron", "True"), _DEFAULT_TOOLS, True,
             "codex-classic", ["--enable-icron is deprecated"]),
            (("--toolset", "default", "--enable-icron", "False"), _CODEX_TOOLS, False,
             "default", ["--enable-icron is deprecated"]),
            (("--toolset", "icron", "--enable-icron", "False"), [], False,
             "icron", ["--enable-icron is deprecated"]),
            (("--toolset", "none", "--enable-icron", "True"), ["icron"], True,
             "none", ["--enable-icron is deprecated"]),
        )
        for options, expected_tools, expect_icron, canonical, expected_warnings in cases:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                code, seen, future, err = self._launch_headless(Path(tmp), *options)
                self.assertEqual(code, 0, err)
                self.assertEqual(seen["tools"], expected_tools)
                self.assertEqual(seen["icron"] is not None, expect_icron)
                self.assertEqual(seen["args"].toolset, canonical)
                if canonical in ("icron", "none"):
                    self.assertIs(seen["env_type"], Environment)
                self.assertEqual(len(future), len(expected_warnings))
                for snippet, actual in zip(expected_warnings, future):
                    self.assertIn(snippet, actual)

    def test_experimental_tool_args_never_silently_enable_icron(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # --enable-experimental-media with codex adds media without icron.
            code, seen, future, err = self._launch_headless(
                root, "--toolset", "codex", "--endpoint-api", "responses",
                "--enable-experimental-media",
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(seen["tools"], [*_CODEX_TOOLS, "media"])
            self.assertIsNone(seen["icron"])
            self.assertIsNotNone(seen["media"])
            self.assertEqual(future, [])

            # --enable-experimental-media with none adds neither media nor icron.
            code, seen, future, err = self._launch_headless(
                root, "--toolset", "none", "--endpoint-api", "responses",
                "--enable-experimental-media",
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(seen["tools"], [])
            self.assertIsNone(seen["icron"])
            self.assertIsNone(seen["media"])
            self.assertEqual(future, [])

            # --enable-experimental-media with icron does not add media tool (no local tools).
            code, seen, future, err = self._launch_headless(
                root, "--toolset", "icron", "--endpoint-api", "responses",
                "--enable-experimental-media",
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(seen["tools"], ["icron"])
            self.assertIsNotNone(seen["icron"])
            self.assertIsNone(seen["media"])
            self.assertEqual(future, [])

            # --enable-experimental-ui-plugin with codex adds ui without icron.
            fake_plugin = UiPlugin(plugin=mock.Mock(), info={"ok": True, "ops": ["screenshot"]},
                                   methods=("screenshot",))
            with mock.patch.object(cli, "load_ui_plugin", return_value=fake_plugin) as load_ui:
                code, seen, future, err = self._launch_headless(
                    root, "--toolset", "codex", "--endpoint-api", "responses",
                    "--enable-experimental-ui-plugin",
                )
            self.assertEqual(code, 0, err)
            load_ui.assert_called_once_with(api="responses", default_tools=True)
            self.assertEqual(seen["tools"], [*_CODEX_TOOLS, "ui"])
            self.assertIsNone(seen["icron"])
            self.assertIsNotNone(seen["ui"])
            self.assertEqual(future, [])

            # --enable-experimental-ui-plugin with none or icron fails cleanly without starting icron.
            for toolset in ("none", "icron"):
                with self.subTest(ui_toolset=toolset), mock.patch.object(cli, "Icron") as icron_cls:
                    code, _seen, future, err = self._launch_headless(
                        root, "--toolset", toolset, "--endpoint-api", "responses",
                        "--enable-experimental-ui-plugin",
                    )
                self.assertEqual(code, 1)
                self.assertIn("needs local tools", err)
                icron_cls.assert_not_called()
                self.assertEqual(future, [])

            # --enable-experimental-hydrogen-google-search with codex or none fails cleanly
            # instead of silently enabling icron.
            for toolset in ("codex", "codex-classic", "none"):
                with self.subTest(toolset=toolset), \
                        mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k-test"}), \
                        mock.patch.object(cli, "Icron") as icron_cls:
                    code, _seen, future, err = self._launch_headless(
                        root, "--toolset", toolset,
                        "--enable-experimental-hydrogen-google-search",
                    )
                self.assertEqual(code, 1)
                self.assertIn("requires icron", err)
                icron_cls.assert_not_called()
                self.assertEqual(future, [])

            # --enable-experimental-hydrogen-google-search with icron succeeds and binds helper.
            with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k-test"}):
                code, seen, future, err = self._launch_headless(
                    root, "--toolset", "icron",
                    "--enable-experimental-hydrogen-google-search",
                )
            self.assertEqual(code, 0, err)
            self.assertEqual(seen["tools"], ["icron"])
            self.assertIsNotNone(seen["icron"])
            self.assertIsNotNone(seen["icron"].provided("services").get("hydrogen_google_search"))
            self.assertEqual(future, [])

            # --wiki with codex does not silently enable icron or construct Wiki.
            with mock.patch.object(cli, "Wiki") as wiki_cls:
                code, seen, future, err = self._launch_headless(
                    root, "--toolset", "codex", "--wiki", str(root / "wiki"),
                )
            self.assertEqual(code, 0, err)
            self.assertEqual(seen["tools"], _CODEX_TOOLS)
            self.assertIsNone(seen["icron"])
            wiki_cls.assert_not_called()
            self.assertEqual(future, [])

    def test_codex_icron_and_none_end_to_end_headless_tools_and_notices(self):
        class _RecordingModel:
            def __init__(self):
                self.tool_names = []

            def sample(self, context, *, tools=(), sample_params=None):
                del context, sample_params
                self.tool_names.append([spec.name for spec in tools])
                return ModelSample(items=(Message("assistant", "done"),))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # codex: 4 tools, unsandboxed warning, no icron notice, coldstart available.
            codex_model = _RecordingModel()
            codex_err = io.StringIO()
            codex_out = io.StringIO()
            with mock.patch.object(cli, "build_model", return_value=codex_model), \
                    mock.patch("sys.stdout", codex_out), \
                    redirect_stderr(codex_err), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                code = cli.main([
                    "--headless", "--prompt", "say done",
                    "--cwd", str(root),
                    "--save", str(root / "codex.jsonl"),
                    "--toolset", "codex",
                    "--compaction-mode", "coldstart,pi",
                ])
            self.assertEqual(code, 0, codex_err.getvalue())
            self.assertEqual(codex_model.tool_names, [_CODEX_TOOLS])
            self.assertIn("exec_command runs without a sandbox", codex_err.getvalue())
            self.assertNotIn("icron: main can schedule", codex_err.getvalue())
            self.assertNotIn("default model tools are disabled", codex_err.getvalue())
            self.assertNotIn("compacts with", codex_err.getvalue())
            self.assertEqual([w for w in caught if issubclass(w.category, FutureWarning)], [])

            # icron: only icron tool, icron notice, no exec_command warning, coldstart available.
            icron_model = _RecordingModel()
            icron_err = io.StringIO()
            icron_out = io.StringIO()
            with mock.patch.object(cli, "build_model", return_value=icron_model), \
                    mock.patch("sys.stdout", icron_out), \
                    redirect_stderr(icron_err), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                code = cli.main([
                    "--headless", "--prompt", "say done",
                    "--cwd", str(root),
                    "--save", str(root / "icron.jsonl"),
                    "--toolset", "icron",
                    "--compaction-mode", "coldstart,pi",
                ])
            self.assertEqual(code, 0, icron_err.getvalue())
            self.assertEqual(icron_model.tool_names, [["icron"]])
            self.assertIn("icron: main can schedule", icron_err.getvalue())
            self.assertNotIn("compacts with", icron_err.getvalue())
            self.assertNotIn("exec_command runs without a sandbox", icron_err.getvalue())
            self.assertEqual([w for w in caught if issubclass(w.category, FutureWarning)], [])

            # none: 0 tools, disabled-tools notice, coldstart dropped, no icron/sandbox warning.
            none_model = _RecordingModel()
            none_err = io.StringIO()
            none_out = io.StringIO()
            with mock.patch.object(cli, "build_model", return_value=none_model), \
                    mock.patch("sys.stdout", none_out), \
                    redirect_stderr(none_err), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                code = cli.main([
                    "--headless", "--prompt", "say done",
                    "--cwd", str(root),
                    "--save", str(root / "none.jsonl"),
                    "--toolset", "none",
                    "--compaction-mode", "coldstart,pi",
                ])
            self.assertEqual(code, 0, none_err.getvalue())
            self.assertEqual(none_model.tool_names, [[]])
            self.assertIn("Note: default model tools are disabled.", none_err.getvalue())
            self.assertIn("compacts with pi", none_err.getvalue())
            self.assertNotIn("exec_command runs without a sandbox", none_err.getvalue())
            self.assertNotIn("icron: main can schedule", none_err.getvalue())
            self.assertEqual([w for w in caught if issubclass(w.category, FutureWarning)], [])


if __name__ == "__main__":
    unittest.main()
