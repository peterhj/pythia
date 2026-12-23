"""Tests for services, help('motd'), mail convention, and ~/.pythia/interaction migration."""

from __future__ import annotations

import ast
import json
import os
import stat
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from pythia.interaction import migrate_home
from pythia.interaction._save_lock import take as take_save_lock
from pythia.interaction.loop.icron import Icron
from pythia.interaction.mail import (
    MailError,
    MailService,
    _read_header_block,
    default_mail_path,
    mail_help,
)
from pythia.interaction.registry import (
    RegistryError,
    default_registry_path,
    validate_session_name,
)
from pythia.interaction.services import (
    MAX_MOTD_BYTES,
    SERVICES_NAME,
    SERVICES_SENTENCE,
    Service,
    ServiceContext,
    Services,
    build_motd,
    motd_path,
)
from pythia.interaction.wiki import default_wiki_path


class ServicesTests(unittest.TestCase):
    def test_register_lookup_dotted_help_object_help_and_lifecycle(self):
        events = []

        class Demo:
            def ping(self):
                return "pong"

        demo = Demo()
        icron = Icron()
        services = Services()
        icron.provide(SERVICES_NAME, services, sentence=SERVICES_SENTENCE,
                      reference=services.help)
        # Building tool() before registering still allows later registration.
        before_desc = icron.tool().spec.description
        services.register(Service(
            name="demo",
            value=demo,
            summary="Demo service",
            reference=lambda: "demo: ping() -> 'pong'",
            attach=lambda ctx: events.append(("attach", ctx.private_dir)),
            bind_identity=lambda ident: events.append(("ident", ident.get("name"))),
            startup_notices=lambda *, local_tools: (f"demo ready ({local_tools})",),
            close=lambda: "demo trailing warning",
        ))
        self.assertEqual(icron.tool().spec.description, before_desc)
        self.assertIs(services.demo, demo)
        self.assertIs(services["demo"], demo)
        self.assertIn("demo", services)
        self.assertEqual(icron.help("services.demo"), "demo: ping() -> 'pong'")
        self.assertEqual(icron.help("services.demo.ping()"), "demo: ping() -> 'pong'")
        icron.provide_help("motd", lambda: "MOTD OK")
        self.assertEqual(icron.help("motd"), "MOTD OK")
        icron.start(lambda: None)
        res = icron.tool().handler({"code": "help(services.demo)\nhelp(services.demo.ping)\nhelp('motd')"})
        self.assertEqual(res.output.count("demo: ping() -> 'pong'"), 2)
        self.assertIn("MOTD OK", res.output)
        icron.close()
        services.attach(ServiceContext(private_dir=Path("/tmp/p")))
        services.bind_identity({"name": "alice", "number": 3, "key": "context_abcd"})
        self.assertEqual(events, [("attach", Path("/tmp/p")), ("ident", "alice")])
        self.assertEqual(services.startup_notices(local_tools=True), ("demo ready (True)",))
        self.assertEqual(services.close(), ("demo trailing warning",))

    def test_build_motd_includes_identity_resources_and_capped_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            motd = Path(tmp) / "MOTD.md"
            motd.write_text("x" * (MAX_MOTD_BYTES + 200), encoding="utf-8")
            services = Services()
            services.register(Service(name="mail", value=object(), summary="mail svc",
                                      motd_line=lambda: "mail: ~/.pythia/interaction/mail/ (0 unread)"))
            text = build_motd(
                services=services,
                identity={"name": "alice", "number": 14, "key": "context_abcd"},
                registry_dir=Path(tmp) / "reg",
                motd_file=motd,
            )
            self.assertIn("Session: alice (root #14, context_abcd)", text)
            self.assertIn("roots:", text)
            self.assertIn("mail: ~/.pythia/interaction/mail/ (0 unread)", text)
            self.assertIn("truncated at", text)
            self.assertIsNone(motd_path("none"))


class MailTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mail_dir = self.root / "mail"
        self.priv_dir = self.root / "sess._private"
        self.bob = MailService(self.mail_dir, me="bob")
        self.bob.attach(ServiceContext(private_dir=self.priv_dir))
        self.alice = MailService(self.mail_dir, me="alice")

    def test_send_topic_legacy_broadcast_and_seen_state(self):
        h1 = self.alice.send("bob", "Check K48", "Body line.\n", topic="K48 sizing")
        self.assertRegex(h1.filename, r"^[0-9]{8}T[0-9]{6}Z-alice-to-bob-k48-sizing-[0-9a-f]{4}\.md$")
        self.assertEqual(h1.topic, "k48-sizing")
        h2 = self.alice.send("all", "Hold", "Wait.\n")
        h3 = self.alice.send("dev-2", "Hyphenated", "Hi dev-2.\n")
        h4 = self.alice.send("dev-2", "Hyphenated w topic", "Hi again.\n", topic="gpu-lock")
        # Legacy mail.sh filename without topic or 4hex.
        legacy_name = "20261201T000000Z-charlie-to-bob.md"
        (self.mail_dir / legacy_name).write_text(
            "From: charlie\nTo: bob\nDate: 2026-12-01T00:00:00Z\nSubject: Legacy\n\nOld body.\n",
            encoding="utf-8",
        )
        # Ignored non-message files.
        (self.mail_dir / "README.md").write_text("# Mail\n", encoding="utf-8")
        (self.mail_dir / ".hidden.md").write_text("From: a\nTo: bob\nDate: d\nSubject: s\n\nx", encoding="utf-8")
        (self.mail_dir / "20261201T000001Z-a-to-bob-abcd.md.part").write_text("partial", encoding="utf-8")
        self.assertEqual(len(self.bob.list(to="bob")), 3)  # legacy + h1 + broadcast h2
        # unread() does not mutate seen state.
        unread_before = self.bob.unread()
        self.assertEqual({h.filename for h in unread_before}, {legacy_name, h1.filename, h2.filename})
        self.assertEqual(len(self.bob.unread()), 3)
        # Sender does not see own broadcast.
        self.assertFalse(any(h.filename == h2.filename for h in self.alice.unread()))
        # Hyphenated recipient parses cleanly with and without topic.
        dev2 = MailService(self.mail_dir, me="dev-2")
        dev2_msgs = {h.filename: h for h in dev2.list(to="dev-2")}
        self.assertEqual(dev2_msgs[h3.filename].recipient, "dev-2")
        self.assertIsNone(dev2_msgs[h3.filename].topic)
        self.assertEqual(dev2_msgs[h4.filename].topic, "gpu-lock")
        # read() and mark_read().
        msg = self.bob.read(h1)
        self.assertEqual(msg.body, "Body line.\n")
        self.assertEqual(self.bob.mark_read(h1), 1)
        self.assertEqual(self.bob.mark_read(h1), 0)
        self.assertEqual(len(self.bob.unread()), 2)
        self.assertEqual(self.bob.mark_read("all"), 2)
        self.assertEqual(self.bob.unread(), ())
        self.assertTrue((self.priv_dir / "mail.json").is_file())
        # Traversal rejected.
        with self.assertRaises(MailError):
            self.bob.read("../secret.md")
        # Help text documents convention and polling snippet.
        self.assertIn("services.mail.unread()", mail_help(self.bob))

    def test_send_collision_retries_and_never_overwrites(self):
        a = self.alice.send("bob", "One", "1\n")
        b = self.alice.send("bob", "Two", "2\n")
        self.assertEqual(stat.S_IMODE(os.stat(self.mail_dir).st_mode), 0o700)
        self.assertNotEqual(a.filename, b.filename)
        self.assertEqual(self.bob.read(a).body, "1\n")
        self.assertEqual(self.bob.read(b).body, "2\n")

    def test_positional_args_and_help_polling_snippet(self):
        base = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
        with mock.patch("pythia.interaction.mail.datetime") as dt:
            dt.now.side_effect = [base + timedelta(seconds=i) for i in range(3)]
            h1 = self.alice.send("bob", "One", "1\n")
            h2 = self.alice.send("bob", "Two", "2\n")
            h3 = self.alice.send("bob", "Three", "3\n")
        self.assertEqual([h.filename for h in self.bob.unread("bob")], [h1.filename, h2.filename, h3.filename])
        self.assertEqual([h.filename for h in self.bob.list("bob", 2)], [h2.filename, h3.filename])
        with self.assertRaises(MailError):
            self.bob.list(10)  # type: ignore[arg-type]
        help_text = mail_help(self.bob)
        self.assertIn("every >= 30 s", help_text)
        poll_line = next(line.strip() for line in help_text.splitlines() if line.strip().startswith('{"call":'))
        payload = json.loads(poll_line)
        self.assertEqual(payload["call"], "schedule(every=120)")
        compile(payload["code"], "<mail-poll>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        self.assertIn("_mail_notified", payload["code"])
        self.assertIn("map(str, new)", payload["code"])

    def test_prefilter_skips_irrelevant_headers_without_false_negatives(self):
        # Messages bob should never need to open when caught up, plus older bob mail.
        base = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
        with mock.patch("pythia.interaction.mail.datetime") as dt:
            dt.now.side_effect = [base + timedelta(seconds=i) for i in range(7)]
            b1 = self.alice.send("bob", "First", "1\n")
            self.alice.send("carol", "Not bob", "c\n")
            bob2 = self.alice.send("bob-2", "Prefix collision", "b2\n")
            all_caps = self.alice.send("all-caps", "All prefix collision", "ac\n")
            bcast = self.bob.send("all", "Own broadcast", "from bob\n")
            b2 = self.alice.send("bob", "Second", "2\n")
            b3 = self.alice.send("bob", "Third", "3\n")
        # Legacy recipient ending in -<4hex>.
        legacy_hex = "20261201T000000Z-alice-to-dev-abcd.md"
        (self.mail_dir / legacy_hex).write_text(
            "From: alice\nTo: dev-abcd\nDate: 2026-12-01T00:00:00Z\nSubject: Hex\n\nBody.\n",
            encoding="utf-8",
        )
        dev_hex = MailService(self.mail_dir, me="dev-abcd")
        self.assertEqual([h.filename for h in dev_hex.unread()], [legacy_hex, bcast.filename])
        # Prefix collisions excluded accurately by To: header.
        all_only = MailService(self.mail_dir, me="all")
        self.assertEqual([h.subject for h in all_only.list("all")], ["Own broadcast"])
        # list("bob", 2) only opens newest 2 matching files (plus optional prefix collision if newer).
        opened = []
        orig = _read_header_block

        def spy(path: Path):
            opened.append(path.name)
            return orig(path)

        with mock.patch("pythia.interaction.mail._read_header_block", side_effect=spy):
            recent = self.bob.list("bob", 2)
        self.assertEqual([h.filename for h in recent], [b2.filename, b3.filename])
        self.assertEqual(len(opened), 2)
        self.assertNotIn(b1.filename, opened)
        # After marking read, unread() skips seen, other recipients, and own broadcast;
        # only prefix-ambiguous filenames (bob-2, all-caps) still require header checks.
        self.bob.mark_read("all")
        opened.clear()
        with mock.patch("pythia.interaction.mail._read_header_block", side_effect=spy):
            self.assertEqual(self.bob.unread(), ())
        self.assertEqual(set(opened), {bob2.filename, all_caps.filename})
        # Hyphenated recipient with topic still matches cleanly.
        h_topic = self.alice.send("dev-2", "Topic", "t\n", topic="gpu-lock")
        dev2 = MailService(self.mail_dir, me="dev-2")
        self.assertEqual({h.filename for h in dev2.unread()}, {bcast.filename, h_topic.filename})


class MigrationAndFallbackTests(unittest.TestCase):
    def test_reserved_session_names(self):
        for name in ("mail", "wiki", "motd", "MAIL", "Wiki.jsonl"):
            with self.subTest(name=name):
                with self.assertRaises(RegistryError):
                    validate_session_name(name)

    def test_migrate_home_dry_run_apply_idempotent_and_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            pythia_dir = fake_home / ".pythia"
            root = pythia_dir / "root"
            wiki = pythia_dir / "wiki"
            mail = pythia_dir / "mail"
            root.mkdir(parents=True, mode=0o700)
            os.chmod(root, 0o700)
            wiki.mkdir(parents=True, mode=0o700)
            mail.mkdir(parents=True)
            (root / "fin-0.jsonl").write_text("{}\n", encoding="utf-8")
            (root / "fin-0._private").mkdir()
            key_link = root / "context_0123456789abcdef0123456789abcdef.jsonl"
            os.symlink(str(root / "fin-0.jsonl"), key_link)
            (wiki / "Index.md").write_text("# Index\n", encoding="utf-8")
            (mail / "README.md").write_text("# Mail\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"HOME": str(fake_home)}):
                self.assertEqual(default_registry_path(), root)
                self.assertEqual(default_wiki_path(), wiki)
                self.assertEqual(default_mail_path(), mail)

            dry = migrate_home.plan_migration(pythia_dir)
            self.assertEqual(len(dry.moves), 3)
            self.assertEqual(len(dry.rewrites), 1)
            self.assertFalse((pythia_dir / "interaction").exists())

            applied = migrate_home.apply_migration(pythia_dir)
            self.assertTrue(applied.has_changes)
            interaction = pythia_dir / "interaction"
            self.assertEqual(stat.S_IMODE(os.stat(interaction).st_mode), 0o700)
            self.assertEqual(os.readlink(root), "interaction")
            self.assertEqual(os.readlink(wiki), "interaction/wiki")
            self.assertEqual(os.readlink(mail), "interaction/mail")
            new_link = interaction / key_link.name
            self.assertEqual(os.readlink(new_link), str(interaction / "fin-0.jsonl"))
            self.assertTrue((interaction / "wiki" / "Index.md").is_file())
            self.assertTrue((interaction / "mail" / "README.md").is_file())

            with mock.patch.dict(os.environ, {"HOME": str(fake_home)}):
                self.assertEqual(default_registry_path(), interaction)
                self.assertEqual(default_wiki_path(), interaction / "wiki")
                self.assertEqual(default_mail_path(), interaction / "mail")

            # Idempotent second run.
            again = migrate_home.apply_migration(pythia_dir)
            self.assertFalse(again.has_changes)

    def test_migrate_home_refuses_active_lock_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            pythia_dir = Path(tmp) / ".pythia"
            priv = pythia_dir / "root" / "fin-0._private"
            priv.mkdir(parents=True)
            lock, _ = take_save_lock(priv)
            try:
                with self.assertRaisesRegex(RuntimeError, "active session locks"):
                    migrate_home.apply_migration(pythia_dir)
            finally:
                if lock is not None:
                    lock.close()

    def test_maybe_migrate_modes_are_idempotent_and_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            pythia_dir = Path(tmp) / ".pythia"
            priv = pythia_dir / "root" / "fin-0._private"
            priv.mkdir(parents=True)
            (pythia_dir / "root" / "fin-0.jsonl").write_text("{}\n", encoding="utf-8")
            (pythia_dir / "mail").mkdir()
            # off: does nothing.
            self.assertIsNone(migrate_home.maybe_migrate("off", pythia_dir))
            self.assertFalse((pythia_dir / "interaction").exists())
            lock, _ = take_save_lock(priv)
            try:
                # auto with held lock: defers cleanly and leaves legacy paths intact.
                notice = migrate_home.maybe_migrate("auto", pythia_dir)
                self.assertIn("migration pending", notice or "")
                self.assertFalse((pythia_dir / "interaction").exists())
            finally:
                if lock is not None:
                    lock.close()
            # auto once locks are gone: migrates and becomes a no-op thereafter.
            done = migrate_home.maybe_migrate("auto", pythia_dir)
            self.assertIn("migration complete", done or "")
            self.assertTrue((pythia_dir / "interaction" / "mail").is_dir())
            self.assertEqual(os.readlink(pythia_dir / "root"), "interaction")
            self.assertIsNone(migrate_home.maybe_migrate("auto", pythia_dir))

        with tempfile.TemporaryDirectory() as tmp:
            pythia_dir = Path(tmp) / ".pythia"
            priv = pythia_dir / "root" / "fin-0._private"
            priv.mkdir(parents=True)
            lock, _ = take_save_lock(priv)
            try:
                done = migrate_home.maybe_migrate("force", pythia_dir)
                self.assertIn("migration complete", done or "")
            finally:
                if lock is not None:
                    lock.close()

        with tempfile.TemporaryDirectory() as tmp:
            pythia_dir = Path(tmp) / ".pythia"
            (pythia_dir / "root").mkdir(parents=True)
            (pythia_dir / "interaction").mkdir(parents=True)
            (pythia_dir / "interaction" / "keep.txt").write_text("x", encoding="utf-8")
            skipped = migrate_home.maybe_migrate("auto", pythia_dir)
            self.assertIn("skipped due to conflicts", skipped or "")


if __name__ == "__main__":
    unittest.main()
