"""A CLI save's lifetime lock (_save_lock): held while a CLI runs, and tested by its readers."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from pythia.interaction import Environment, cli
from pythia.interaction import _save_lock
from pythia.interaction._save_lock import LOCK_NAME, adopt, describe, holder, last, take
from pythia.interaction.node.contexts import Roots
from pythia.interaction.node.server import App
from pythia_test.test_interaction_cli import _Model, _Terminal, _answer

_ROOT = Path(__file__).resolve().parents[1]
# Takes the lock of the save whose private directory is argv[1], says whether it could,
# and holds it until its input ends.
_HOLDER = ("import sys\n"
           "from pythia.interaction._save_lock import take\n"
           "lock, owner = take(sys.argv[1])\n"
           "print('taken' if lock else 'in use', flush=True)\n"
           "sys.stdin.read()\n")


class SaveLockTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.private = Path(temporary.name) / "s._private"
        os.mkdir(self.private, 0o700)

    def take(self):
        lock, owner = take(self.private)
        self.assertIsNone(owner)
        self.addCleanup(lock.close)
        return lock

    def test_a_cli_holds_it_and_its_readers_see_who(self):
        self.assertIsNone(holder(self.private))  # no lock file yet
        lock = self.take()
        owner = holder(self.private)
        self.assertEqual((owner["program"], owner["pid"]), ("pythia", os.getpid()))
        self.assertLess(abs(owner["since"] - time.time()), 60)
        self.assertEqual(os.stat(self.private / LOCK_NAME).st_mode & 0o777, 0o600)
        self.assertEqual(take(self.private), (None, owner))  # a second CLI finds it in use
        lock.close()
        self.assertIsNone(holder(self.private))  # the file stays, free
        self.assertTrue((self.private / LOCK_NAME).is_file())
        self.take()

    def test_its_holder_says_what_it_is_doing_in_place(self):
        lock = self.take()
        since = holder(self.private)["since"]
        lock.note(phase="tool: exec_command", retrying=False, cwd="/work/repo", afk=0)
        owner = holder(self.private)
        self.assertEqual((owner["phase"], owner["retrying"], owner["pid"], owner["since"]),
                         ("tool: exec_command", False, os.getpid(), since))
        self.assertEqual((owner["cwd"], owner["afk"]), ("/work/repo", 0))
        self.assertEqual(os.stat(self.private / LOCK_NAME).st_size, 512)  # padded, in place
        # A restarted CLI goes on with the line as it was.
        inherited = os.dup(lock.fileno())
        lock.close()
        adopted = adopt(inherited, self.private)
        self.addCleanup(adopted.close)
        adopted.note(phase="idle", afk=since)
        owner = holder(self.private)
        self.assertEqual((owner["phase"], owner["retrying"], owner["since"]), ("idle", False, since))
        self.assertEqual((owner["cwd"], owner["afk"]), ("/work/repo", since))
        adopted.close()
        adopted.note(phase="sampling")  # once it's let go, nothing
        self.assertIsNone(holder(self.private))
        # The line stays, which says what the last holder said, such as where it worked.
        self.assertEqual({name: last(self.private)[name] for name in ("phase", "cwd", "afk")},
                         {"phase": "idle", "cwd": "/work/repo", "afk": since})

    def test_a_note_that_makes_no_sense_isn_t_said(self):
        self.assertIsNone(last(self.private))  # no lock file yet
        lock = self.take()
        lock.note(cwd="/" + "x" * 256, afk=-1, phase=7)
        written = json.loads((self.private / LOCK_NAME).read_bytes())
        self.assertEqual(set(written), {"program", "pid", "node", "boot", "since"})
        lock.note(cwd="/" + "x" * 255, afk=0)
        owner = holder(self.private)
        self.assertEqual((owner["cwd"], owner["afk"]), ("/" + "x" * 255, 0))

    def test_another_process_holds_it_until_it_ends(self):
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])}
        with subprocess.Popen([sys.executable, "-c", _HOLDER, str(self.private)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              env=environment) as child:
            try:
                self.assertEqual(child.stdout.readline(), "taken\n")
                self.assertEqual(holder(self.private)["pid"], child.pid)
                lock, owner = take(self.private)
                self.assertEqual((lock, owner["pid"]), (None, child.pid))
            finally:
                child.kill()  # the kernel lets the lock go with the process
        self.assertIsNone(holder(self.private))

    def test_a_line_that_makes_no_sense_names_no_one(self):
        lock = self.take()
        wrong = b'{"pid": "12", "since": true, "node": "n", "boot": 1}'
        for line, owner in ((wrong, {"node": "n"}), (b'{"pid": 12, "since": -1}', {"pid": 12}),
                            (b'{"phase": 1, "retrying": "yes"}', {}),
                            (b'{"phase": "idle", "retrying": true}', {"phase": "idle",
                                                                      "retrying": True}),
                            (b"[12]", {}), (b"not json", {}), (b"", {})):
            with self.subTest(line=line):
                os.ftruncate(lock.fileno(), 0)
                os.pwrite(lock.fileno(), line, 0)
                self.assertEqual(holder(self.private), owner)
        self.assertEqual(describe({}), "PID unknown")
        self.assertEqual(describe({"pid": 7, "node": "n", "since": 0}),
                         "PID 7 on n" + time.strftime(", since %Y-%m-%d %H:%M", time.localtime(0)))

    def test_a_restarted_cli_adopts_the_lock_it_inherited(self):
        lock = self.take()
        inherited = os.dup(lock.fileno())  # as exec keeps it: the same open file description
        os.set_inheritable(inherited, True)
        lock.close()
        self.assertIsNotNone(holder(self.private))  # the copy holds it
        adopted = adopt(inherited, self.private)
        self.addCleanup(adopted.close)
        self.assertEqual(adopted.fileno(), inherited)
        self.assertFalse(os.get_inheritable(inherited))
        self.assertEqual(holder(self.private)["pid"], os.getpid())
        # Anything else adopts nothing, and is closed: another file, which it could lock,
        # a directory, or the lock file through another description, which the lock keeps
        # out.
        for other in (os.open(self.private / "other", os.O_RDWR | os.O_CREAT, 0o600),
                      os.open(self.private, os.O_RDONLY),
                      os.open(self.private / LOCK_NAME, os.O_RDWR)):
            self.assertIsNone(adopt(other, self.private))
            with self.assertRaises(OSError):
                os.fstat(other)
        self.assertIsNone(adopt(2, self.private))
        os.fstat(2)  # standard error stays open
        self.assertEqual(holder(self.private)["pid"], os.getpid())

    def test_flock_where_the_system_has_no_open_file_description_locks(self):
        with mock.patch.object(_save_lock, "_OFD", False), \
                mock.patch.object(_save_lock, "_TRIES", 100):
            lock = self.take()
            self.assertEqual(holder(self.private)["pid"], os.getpid())
            self.assertIsNone(take(self.private)[0])
            lock.close()
            self.assertIsNone(holder(self.private))
            # A reader's test, a shared lock for a moment, only delays a CLI that starts then.
            reader = os.open(self.private / LOCK_NAME, os.O_RDONLY)
            fcntl.flock(reader, fcntl.LOCK_SH)
            threading.Timer(0.05, os.close, (reader,)).start()
            self.take()
            self.assertEqual(holder(self.private)["pid"], os.getpid())


class InteractiveCliTests(unittest.IsolatedAsyncioTestCase):
    async def test_an_interactive_cli_says_in_its_lock_what_it_is_doing(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "s.jsonl"
        private = Path(temporary.name) / "s._private"
        os.mkdir(private, 0o700)
        lock, _ = take(private)
        self.addCleanup(lock.close)
        seen = []

        def answer(context):  # the note comes through the event loop, a moment later
            deadline = time.monotonic() + 10
            while holder(private).get("phase") != "sampling" and time.monotonic() < deadline:
                time.sleep(0.01)
            seen.append((holder(private).get("phase"), holder(private).get("retrying")))
            return _answer()

        terminal = _Terminal(lambda t, e, s: t.key("c-d") if s == "idle" else None)
        args = cli._build_parser().parse_args(
            ["--resume=False", "--prompt", "hello", "--toolset=none"])
        await asyncio.wait_for(cli._run(_Model(path, answer), Environment(), terminal, args,
                                        path, lock=lock), timeout=10)
        self.assertEqual(seen, [("sampling", False)])
        self.assertEqual(holder(private)["pid"], os.getpid())  # the caller lets it go


class RestartModelTests(unittest.TestCase):
    def test_a_new_launch_publishes_its_selector_without_changing_the_init(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, registry = Path(tmp) / "s.jsonl", Path(tmp) / "registry"
            app = App(Roots(registry), "test-token", wiki=None)

            def body(route):
                response = app.respond("GET", "/test-token/" + route, ["127.0.0.1"])
                self.assertEqual(response.status, 200)
                return response.body

            def indexed():
                return [f["model"] for _, rel, f in json.loads(body("lem/facts/")) if rel == "Context"]

            for name in ("gpt-6.2-sol-low", "gpt-6.2-sol-high"):
                seen = []

                def answer(context):  # before the new model has produced any output
                    seen.extend(indexed())
                    return _answer()

                args = ["--headless", "--no-user-model-catalog", "--toolset=none",
                        "--registry", str(registry), "--save", str(path), "--model", name,
                        "--prompt", "hello"]
                with mock.patch.object(cli, "_build_model", return_value=_Model(path, answer)), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(cli.main(args), 0, err.getvalue())
                self.assertEqual(seen, [name])
                self.assertEqual(indexed(), [name])  # last holder, after exit
                self.assertIn(f"<td>{name}</td>", body("legacy/"))
                self.assertIn(f"<dt>model</dt><dd>{name}</dd>", body("legacy/c/1"))
            private = Path(tmp) / "s._private"
            with (private / "context.jsonl").open() as log:
                self.assertEqual(json.loads(log.readline())["model"], "gpt-6.2-sol-low")
            for line in ('{"phase":"idle"}', '{"model":123}', 'not json'):
                (private / LOCK_NAME).write_text(line)
                self.assertEqual(indexed(), ["gpt-6.2-sol-low"])  # old or unreadable metadata
            (private / LOCK_NAME).write_text('{"model":""}')  # explicitly using the server default
            self.assertEqual(indexed(), [""])


if __name__ == "__main__":
    unittest.main()
