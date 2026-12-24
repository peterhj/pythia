"""Tests for GNU screen detach/attach helpers and --detach / --attach / --seed CLI flags."""

from __future__ import annotations

import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from pythia.interaction import cli
from pythia.interaction._cli_save import private_dir as cli_save_private_dir
from pythia.interaction._save_lock import holder as lock_holder
from pythia.interaction._save_lock import take as take_save_lock
from pythia.interaction._screen import (
    AUTO_SEED_PROMPT,
    DETACH_ERROR_ENV,
    MAX_SCREEN_NAME_LEN,
    SCREEN_PREFIX,
    ScreenError,
    ScreenSession,
    attach_screen,
    find_screen,
    list_screens,
    parse_screen_ls,
    parser_value_options,
    screen_name_for,
    start_detached,
    strip_detach_flags,
)
from pythia.interaction.aci import ACI_VERSION
from pythia.interaction.context import InteractionContext
from pythia.interaction.items import (
    Message,
    ModelFailure,
    ModelSampleBoundary,
    Tools,
    UserInteractionBoundary,
)
from pythia.interaction.save import load_interaction_save
from pythia_test.interaction_helpers import full_log, seed_cli_save
from pythia_test.test_interaction_cli import _Model, _answer


class ScreenHelpersTests(unittest.TestCase):
    def test_screen_name_for_default_custom_sanitize_and_cap(self):
        name = screen_name_for(Path("/home/u/.pythia/interaction/new-dev-6"), session="new-dev-6", default_registry=True)
        self.assertEqual(name, "interaction-new-dev-6")
        self.assertTrue(name.startswith(SCREEN_PREFIX))
        self.assertFalse(name.startswith("pythia-"))
        # Same basename in different directories must not collide.
        a = screen_name_for(Path("/tmp/a/.interaction/dev"))
        b = screen_name_for(Path("/tmp/b/.interaction/dev"))
        self.assertNotEqual(a, b)
        self.assertTrue(a.startswith("interaction-dev-"))
        self.assertTrue(b.startswith("interaction-dev-"))
        # Dots/spaces sanitized and long names capped cleanly with hash suffix.
        sanitized = screen_name_for(Path("/tmp/x/foo.bar"), session="foo.bar", default_registry=True)
        self.assertEqual(sanitized, "interaction-foo_bar")
        long_name = "x" * 90
        capped = screen_name_for(Path(f"/home/u/.pythia/interaction/{long_name}"), session=long_name, default_registry=True)
        self.assertLessEqual(len(capped), MAX_SCREEN_NAME_LEN)
        self.assertTrue(capped.startswith(SCREEN_PREFIX))

    def test_parse_screen_ls_and_find_screen(self):
        raw = (
            "There are screens on:\r\n"
            "\t2243288.pythia-new-dev-5\t(12/23/2026 05:33:07 PM)\t(Detached)\r\n"
            "\t2199681.interaction-alpha\t(12/21/2026 04:00:18 PM)\t(Attached)\r\n"
            "\t999.dup\t(12/21/2026 04:00:18 PM)\t(Detached)\r\n"
            "\t1000.dup\t(12/21/2026 04:00:18 PM)\t(Detached)\r\n"
            "4 Sockets in /run/screen/S-u.\r\n"
        )
        sessions = parse_screen_ls(raw)
        self.assertEqual(len(sessions), 4)
        self.assertEqual(sessions[0], ScreenSession("2243288.pythia-new-dev-5", 2243288, "pythia-new-dev-5", "Detached"))
        self.assertEqual(sessions[1].state, "Attached")
        self.assertEqual(find_screen("interaction-alpha", sessions), sessions[1])
        self.assertEqual(find_screen("999.dup", sessions), sessions[2])
        self.assertIsNone(find_screen("missing", sessions))
        with self.assertRaisesRegex(ScreenError, "multiple screen sessions"):
            find_screen("dup", sessions)
        self.assertEqual(parse_screen_ls("No Sockets found in /run/screen/S-u.\n"), ())

    def test_strip_detach_flags_preserves_option_values(self):
        opts = parser_value_options(cli._build_parser())
        argv = ["python3", "-P", "-m", "pythia.interaction.cli", "-d", "-S", "foo", "--detach", "--detach=True", "--prompt", "-d", "--seed", "--", "-d"]
        self.assertEqual(
            strip_detach_flags(argv, value_options=opts),
            ["python3", "-P", "-m", "pythia.interaction.cli", "-S", "foo", "--prompt", "-d", "--seed", "--", "-d"],
        )

    def test_start_detached_no_double_dash_and_checks_stability(self):
        live = (ScreenSession("1234.interaction-foo", 1234, "interaction-foo", "Detached"),)
        with mock.patch("pythia.interaction._screen.subprocess.run") as run, \
             mock.patch("pythia.interaction._screen.list_screens", side_effect=[live, live]):
            run.return_value = subprocess.CompletedProcess([], 0, "", "")
            started = start_detached("interaction-foo", ["python3", "-m", "pythia.interaction.cli", "-S", "foo"], stability=0.01)
        self.assertEqual(started.sty, "1234.interaction-foo")
        cmd = run.call_args.args[0]
        self.assertEqual(cmd, ["screen", "-dmS", "interaction-foo", "python3", "-m", "pythia.interaction.cli", "-S", "foo"])
        self.assertNotIn("--", cmd)
        # Disappearing immediately raises ScreenError.
        with mock.patch("pythia.interaction._screen.subprocess.run") as run, \
             mock.patch("pythia.interaction._screen.list_screens", side_effect=[live, ()]):
            run.return_value = subprocess.CompletedProcess([], 0, "", "")
            with self.assertRaisesRegex(ScreenError, "exited immediately"):
                start_detached("interaction-foo", ["python3"], stability=0.01)
        # ready_check failing with vanished socket surfaces child startup error text.
        def fake_spawn(cmd, *, cwd=None, env=None, capture_output=True, text=True, check=False):
            self.assertIn(DETACH_ERROR_ENV, env)
            Path(env[DETACH_ERROR_ENV]).write_text("interaction CLI failed: boom\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with mock.patch("pythia.interaction._screen.subprocess.run", side_effect=fake_spawn), \
             mock.patch("pythia.interaction._screen.list_screens", side_effect=[live, ()]):
            with self.assertRaisesRegex(ScreenError, "exited during startup: interaction CLI failed: boom"):
                start_detached("interaction-foo", ["python3"], ready_check=lambda _s: False, poll_interval=0.01)
        # ready_check succeeding while socket stays alive returns session.
        with mock.patch("pythia.interaction._screen.subprocess.run") as run, \
             mock.patch("pythia.interaction._screen.list_screens", side_effect=[live, live]):
            run.return_value = subprocess.CompletedProcess([], 0, "", "")
            started = start_detached("interaction-foo", ["python3"], ready_check=lambda s: s.sty == "1234.interaction-foo", poll_interval=0.01)
        self.assertEqual(started.sty, "1234.interaction-foo")

    def test_attach_screen_checks_tty_sty_and_execs_d_r(self):
        with mock.patch.object(os, "execvp") as execvp, \
             mock.patch("sys.stdin.isatty", return_value=True), \
             mock.patch("sys.stdout.isatty", return_value=True), \
             mock.patch.dict(os.environ, {"STY": "99.other"}, clear=False):
            attach_screen("123.interaction-foo")
        execvp.assert_called_once_with("screen", ["screen", "-d", "-r", "123.interaction-foo"])
        with mock.patch("sys.stdin.isatty", return_value=True), \
             mock.patch("sys.stdout.isatty", return_value=True), \
             mock.patch.dict(os.environ, {"STY": "123.interaction-foo"}, clear=False):
            with self.assertRaisesRegex(ScreenError, "already inside"):
                attach_screen("123.interaction-foo")
        with mock.patch("sys.stdin.isatty", return_value=False):
            with self.assertRaisesRegex(ScreenError, "terminal"):
                attach_screen("123.interaction-foo")

    def test_save_lock_records_screen_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            priv = Path(tmp)
            lock, owner = take_save_lock(priv)
            self.assertIsNotNone(lock)
            self.assertIsNone(owner)
            try:
                lock.note(screen="2243288.pythia-new-dev-5")
                self.assertEqual(lock_holder(priv)["screen"], "2243288.pythia-new-dev-5")
            finally:
                lock.close()


class CliDetachAttachSeedTests(unittest.TestCase):
    def _run_main(self, argv):
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_mutual_exclusions_and_seed_validation(self):
        cases = [
            (["--detach", "--attach"], "cannot be combined"),
            (["--detach", "--headless"], "cannot be combined"),
            (["--detach", "--list-roots"], "cannot be combined"),
            (["--detach", "--list-models"], "cannot be combined"),
            (["--attach", "--seed"], "cannot be combined"),
            (["--seed", "--prompt", "hi"], "cannot be combined with --prompt"),
            (["--seed=auto", "--toolset", "codex-classic"], "requires icron"),
        ]
        for argv, needle in cases:
            with self.subTest(argv=argv):
                rc, _out, err = self._run_main(argv)
                self.assertEqual(rc, 1)
                self.assertIn(needle, err)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as raised:
                cli.main(["--detach", "--prompt-file", "-"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("does not read stdin", err.getvalue())

    def test_seed_parsing_and_auto_prompt_text(self):
        parser = cli._build_parser()
        self.assertEqual(parser.parse_args([]).seed, "none")
        self.assertEqual(parser.parse_args(["--seed"]).seed, "auto")
        self.assertEqual(parser.parse_args(["--seed=auto"]).seed, "auto")
        self.assertEqual(parser.parse_args(["--seed=none"]).seed, "none")
        self.assertIn("help('motd')", AUTO_SEED_PROMPT)
        self.assertIn("help('services.mail')", AUTO_SEED_PROMPT)
        self.assertIn("services.mail.unread()", AUTO_SEED_PROMPT)
        self.assertIn("every=120", AUTO_SEED_PROMPT)
        self.assertIn("main.resume()", AUTO_SEED_PROMPT)

    def test_detach_validates_lock_collision_and_spawns_without_tty(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "reg"
            reg.mkdir()
            cmd = ["python3", "-P", "-m", "pythia.interaction.cli", "--registry", str(reg), "-S", "alpha", "-d", "--seed"]
            with mock.patch("pythia.interaction.cli.default_registry_path", return_value=reg), \
                 mock.patch("pythia.interaction.cli.shutil.which", return_value="/usr/bin/screen"), \
                 mock.patch("pythia.interaction.cli.list_screens", return_value=()), \
                 mock.patch("pythia.interaction.cli._command_line", return_value=cmd), \
                 mock.patch("sys.argv", ["cli.py", "--registry", str(reg), "-S", "alpha", "-d", "--seed"]), \
                 mock.patch("pythia.interaction.cli._build_model", return_value=None) as build_probe, \
                 mock.patch("pythia.interaction.cli.start_detached", return_value=ScreenSession("777.interaction-alpha", 777, "interaction-alpha", "Detached")) as started, \
                 mock.patch("sys.stdin.isatty", return_value=False), \
                 mock.patch("sys.stdout.isatty", return_value=False):
                rc, out, err = self._run_main(None)
            self.assertEqual(rc, 0, err)
            self.assertIn("Started detached session 777.interaction-alpha", out)
            self.assertIn("ipythia -S alpha --attach", out)
            self.assertIn("screen -RR interaction-alpha", out)
            build_probe.assert_called_once()
            started.assert_called_once()
            self.assertEqual(started.call_args.args[0], "interaction-alpha")
            self.assertEqual(
                started.call_args.args[1],
                ["python3", "-P", "-m", "pythia.interaction.cli", "--registry", str(reg), "-S", "alpha", "--seed"],
            )
            self.assertIsNotNone(started.call_args.kwargs.get("ready_check"))
            # Missing endpoint credential fails synchronously before spawning screen.
            with mock.patch("pythia.interaction.cli.default_registry_path", return_value=reg), \
                 mock.patch("pythia.interaction.cli.shutil.which", return_value="/usr/bin/screen"), \
                 mock.patch("pythia.interaction.cli.list_screens", return_value=()), \
                 mock.patch("pythia.interaction.cli._command_line", return_value=cmd), \
                 mock.patch("sys.argv", ["cli.py", "--registry", str(reg), "-S", "alpha", "-d", "--seed"]), \
                 mock.patch("pythia.interaction.cli._build_model", side_effect=ValueError("Required endpoint credential is unavailable.")), \
                 mock.patch("pythia.interaction.cli.start_detached") as not_started:
                rc, _out, err = self._run_main(None)
            self.assertEqual(rc, 1)
            self.assertIn("Required endpoint credential is unavailable.", err)
            not_started.assert_not_called()
            # Non-default --registry is preserved in the printed Attach hint.
            other_reg = Path(tmp) / "other"
            with mock.patch("pythia.interaction.cli.default_registry_path", return_value=other_reg), \
                 mock.patch("pythia.interaction.cli.shutil.which", return_value="/usr/bin/screen"), \
                 mock.patch("pythia.interaction.cli.list_screens", return_value=()), \
                 mock.patch("pythia.interaction.cli._command_line", return_value=cmd), \
                 mock.patch("sys.argv", ["cli.py", "--registry", str(reg), "-S", "alpha", "-d", "--seed"]), \
                 mock.patch("pythia.interaction.cli._build_model", return_value=None), \
                 mock.patch("pythia.interaction.cli.start_detached", return_value=ScreenSession("778.interaction-alpha-123456", 778, "interaction-alpha-123456", "Detached")):
                rc, out, err = self._run_main(None)
            self.assertEqual(rc, 0, err)
            self.assertIn(f"ipythia --registry {reg} -S alpha --attach", out)
            # Refuses existing screen socket.
            existing = (ScreenSession("777.interaction-alpha", 777, "interaction-alpha", "Detached"),)
            with mock.patch("pythia.interaction.cli.default_registry_path", return_value=reg), \
                 mock.patch("pythia.interaction.cli.shutil.which", return_value="/usr/bin/screen"), \
                 mock.patch("pythia.interaction.cli.list_screens", return_value=existing), \
                 mock.patch("pythia.interaction.cli._command_line", return_value=cmd), \
                 mock.patch("sys.argv", ["cli.py", "--registry", str(reg), "-S", "alpha", "-d"]):
                rc, _out, err = self._run_main(None)
            self.assertEqual(rc, 1)
            self.assertIn("already exists", err)
            # Refuses locked save and hints SaveLock's screen socket.
            priv = cli_save_private_dir(reg / "alpha")
            priv.mkdir(parents=True)
            lock, _ = take_save_lock(priv)
            self.assertIsNotNone(lock)
            try:
                lock.note(screen="888.pythia-manual")
                with mock.patch("pythia.interaction.cli.default_registry_path", return_value=reg), \
                     mock.patch("pythia.interaction.cli.shutil.which", return_value="/usr/bin/screen"), \
                     mock.patch("pythia.interaction.cli.list_screens", return_value=()), \
                     mock.patch("pythia.interaction.cli._command_line", return_value=cmd), \
                     mock.patch("sys.argv", ["cli.py", "--registry", str(reg), "-S", "alpha", "-d"]):
                    rc, _out, err = self._run_main(None)
                self.assertEqual(rc, 1)
                self.assertIn("screen -d -r 888.pythia-manual", err)
            finally:
                lock.close()

    def test_attach_prefers_lock_screen_falls_back_to_expected_and_lists_on_bare(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "reg"
            reg.mkdir()
            priv = cli_save_private_dir(reg / "alpha")
            priv.mkdir(parents=True)
            lock, _ = take_save_lock(priv)
            self.assertIsNotNone(lock)
            manual = ScreenSession("888.pythia-manual", 888, "pythia-manual", "Detached")
            auto = ScreenSession("999.interaction-alpha", 999, "interaction-alpha", "Detached")
            try:
                lock.note(screen="888.pythia-manual")
                with mock.patch("pythia.interaction.cli.default_registry_path", return_value=reg), \
                     mock.patch("pythia.interaction.cli.shutil.which", return_value="/usr/bin/screen"), \
                     mock.patch("pythia.interaction.cli.list_screens", return_value=(manual, auto)), \
                     mock.patch("pythia.interaction.cli.attach_screen") as attach:
                    rc, _out, err = self._run_main(["--registry", str(reg), "-S", "alpha", "--attach"])
                self.assertEqual(rc, 0, err)
                attach.assert_called_once_with("888.pythia-manual")
            finally:
                lock.close()
            # Without lock, falls back to expected interaction-alpha.
            with mock.patch("pythia.interaction.cli.default_registry_path", return_value=reg), \
                 mock.patch("pythia.interaction.cli.shutil.which", return_value="/usr/bin/screen"), \
                 mock.patch("pythia.interaction.cli.list_screens", return_value=(manual, auto)), \
                 mock.patch("pythia.interaction.cli.attach_screen") as attach:
                rc, _out, err = self._run_main(["--registry", str(reg), "-S", "alpha", "--attach"])
            self.assertEqual(rc, 0, err)
            attach.assert_called_once_with("999.interaction-alpha")
            # Bare --attach lists active interaction-* sessions.
            with mock.patch("pythia.interaction.cli.list_screens", return_value=(manual, auto)):
                rc, _out, err = self._run_main(["--attach"])
            self.assertEqual(rc, 1)
            self.assertIn("999.interaction-alpha", err)
            self.assertNotIn("888.pythia-manual", err)

    def test_rebooted_clears_seed_and_detach_flags(self):
        with mock.patch("pythia.interaction.cli.check_cli_save"):
            rc, _out, err = self._run_main(["--rebooted=check", "--seed=auto", "--headless", "--save", "/tmp/unused-reboot-seed"])
        self.assertEqual(rc, 0, err)

    def test_main_pops_detach_error_env_and_records_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            err_file = Path(tmp) / "detach.err"
            err_file.write_text("", encoding="utf-8")
            with mock.patch.dict(os.environ, {DETACH_ERROR_ENV: str(err_file)}, clear=False):
                rc, _out, err = self._run_main(["--detach", "--attach"])
                self.assertNotIn(DETACH_ERROR_ENV, os.environ)
            self.assertEqual(rc, 1)
            self.assertIn("cannot be combined", err)
            self.assertIn("cannot be combined", err_file.read_text(encoding="utf-8"))

    def test_unanswered_seed_is_retried_without_duplicating_user_item(self):
        base = [
            Tools(aci_version=ACI_VERSION),
            Message("user", AUTO_SEED_PROMPT),
            UserInteractionBoundary(),
            ModelFailure("request_transport", "failed", provider="chat-completions"),
            ModelSampleBoundary(),
        ]
        self.assertTrue(cli._has_unanswered_seed(base, AUTO_SEED_PROMPT))
        self.assertFalse(cli._has_unanswered_seed([*base, Message("assistant", "Oriented.")], AUTO_SEED_PROMPT))
        self.assertFalse(cli._has_unanswered_seed([*base, Message("user", "Other")], AUTO_SEED_PROMPT))
        with tempfile.TemporaryDirectory() as tmp:
            save_prefix = Path(tmp) / "dev-5"
            seed_cli_save(save_prefix, InteractionContext(tuple(base)))
            model = _Model(save_prefix, _answer("Oriented and ready."))
            with mock.patch("pythia.interaction.cli._build_model", return_value=model):
                rc, _out, err = self._run_main([
                    "--headless",
                    "--save", str(save_prefix),
                    "--registry", "none",
                    "--mail", "none",
                    "--wiki", "none",
                    "--seed=auto",
                ])
            self.assertEqual(rc, 0, err)
            saved = load_interaction_save(full_log(save_prefix))
            user_msgs = [
                item for item in saved.items
                if isinstance(item, Message) and item.role == "user"
            ]
            assistant_msgs = [
                item for item in saved.items
                if isinstance(item, Message) and item.role == "assistant"
            ]
            self.assertEqual(len(user_msgs), 1)
            self.assertEqual(user_msgs[0].content, AUTO_SEED_PROMPT)
            self.assertEqual(len(assistant_msgs), 1)

    def test_detach_and_list_models_use_catalog_defaults_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = Path(tmp) / "catalog.ini"
            cat.write_text(
                "[catalog]\nversion = 4\n[defaults]\nmodel = gemini-4-helium-xhigh\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GEMINI_API_KEY", None)
                rc, out, err = self._run_main(["--model-catalog", str(cat), "--list-models"])
                self.assertEqual(rc, 0, err)
                self.assertIn("[defaults] model = gemini-4-helium-xhigh", out)
                with mock.patch("pythia.interaction.cli.shutil.which", return_value="/usr/bin/screen"), \
                     mock.patch("pythia.interaction.cli.list_screens", return_value=()), \
                     mock.patch("pythia.interaction.cli._command_line", return_value=["python3", "-m", "pythia.interaction.cli", "--registry", str(tmp), "--model-catalog", str(cat), "-S", "alpha", "-d"]), \
                     mock.patch("sys.argv", ["cli.py", "--registry", str(tmp), "--model-catalog", str(cat), "-S", "alpha", "-d"]), \
                     mock.patch("pythia.interaction.cli.start_detached") as not_started:
                    rc, _out, err = self._run_main(None)
                self.assertEqual(rc, 1)
                self.assertIn("Required endpoint credential is unavailable.", err)
                not_started.assert_not_called()


if __name__ == "__main__":
    unittest.main()
