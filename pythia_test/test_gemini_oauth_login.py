from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import email.utils
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import queue
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from pythia.interaction import _oauth_login
from pythia.interaction import gemini_oauth_login
from pythia.interaction import Init
from pythia.interaction import InteractionContext
from pythia.interaction import Message
from pythia.interaction import ModelAuthenticationError
from pythia.interaction import ModelConfigurationError
from pythia.interaction import ModelRateLimitError
from pythia.interaction import RetryState
from pythia.interaction import SampleParams
from pythia.interaction import ToolCall
from pythia.interaction import parse_model_catalog
from pythia.interaction import auto
from pythia.interaction import _auto_config
from pythia.interaction import cli
from pythia.interaction import user_tools
from pythia.interaction.default_environment import DefaultEnvironment
from pythia.interaction._account_http import AccountServiceError
from pythia.interaction._gemini_shared import PLANS_URL
from pythia.interaction.gemini_interactions import GeminiInteractionsEndpoint
from pythia.interaction.gemini_interactions import GeminiInteractionsModel
from pythia.interaction.model_config import build_model, build_parser, prepare_namespace, supports_login
from pythia.interaction.node.gateway.acme import jws, p256


def _make_id_token(claims: dict) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"RS256"}').rstrip(b"=").decode("ascii")
    payload = base64.urlsafe_b64encode(
        json.dumps(claims, separators=(",", ":")).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    return f"{header}.{payload}.fake-sig"


class _Headers(dict):
    def get(self, key, default=None):
        lower = key.lower()
        for existing, value in self.items():
            if existing.lower() == lower:
                return value
        return default


class _HttpResponse:
    def __init__(self, payload, *, status: int = 200, headers: dict | None = None):
        self.status = status
        self.headers = _Headers(headers or {})
        if isinstance(payload, bytes):
            self._raw = payload
        else:
            self._raw = json.dumps(payload).encode("utf-8")
        self.closed = False

    def read(self, n: int = -1) -> bytes:
        return self._raw if n < 0 else self._raw[:n]

    def close(self) -> None:
        self.closed = True


class _FakeGoogle:
    """Offline Google OAuth verifier checking PKCE, ES256 DPoP proofs, nonces, and iat."""

    def __init__(
        self,
        *,
        client_id: str = "test-client-id-123",
        client_secret: str | None = "test-client-secret-xyz",
        token_uri: str = gemini_oauth_login.DEFAULT_TOKEN_URI,
        revoke_uri: str = gemini_oauth_login.DEFAULT_REVOKE_URI,
        issuer: str = "https://accounts.google.com",
        granted_scope: str = gemini_oauth_login.SCOPES,
        server_now: int = 1_800_000_000,
        id_token_overrides: dict | None = None,
        require_refresh_nonce: str | None = "refresh-nonce-1",
        clock_skew_fail_once: bool = False,
        refresh_error: str | None = None,
        rotate_refresh_token: str | None = None,
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.token_uri = token_uri
        self.revoke_uri = revoke_uri
        self.issuer = issuer
        self.granted_scope = granted_scope
        self.server_now = server_now
        self.id_token_overrides = dict(id_token_overrides or {})
        self.require_refresh_nonce = require_refresh_nonce
        self.clock_skew_fail_once = clock_skew_fail_once
        self.refresh_error = refresh_error
        self.rotate_refresh_token = rotate_refresh_token

        self.expected_code = "google-auth-code-1"
        self.expected_challenge: str | None = None
        self.expected_nonce: str | None = None
        self.expected_redirect_uri: str | None = None
        self.bound_public_point: tuple[int, int] | None = None
        self.refresh_calls = 0
        self.revoke_calls: list[dict] = []
        self.seen_jtis: set[str] = set()
        self.requests: list[dict] = []

    def record_authorize(self, url: str) -> dict[str, list[str]]:
        q = parse_qs(urlsplit(url).query)
        self.expected_challenge = q["code_challenge"][0]
        self.expected_nonce = q["nonce"][0]
        self.expected_redirect_uri = q["redirect_uri"][0]
        return q

    def _verify_dpop(self, proof: str, *, expected_htu: str, expected_jti: str | None = None) -> tuple[dict, tuple[int, int]]:
        parts = proof.split(".")
        assert len(parts) == 3, "DPoP must be compact JWS"
        header = json.loads(jws.unb64(parts[0]))
        payload = json.loads(jws.unb64(parts[1]))
        sig = jws.unb64(parts[2])
        assert header["typ"] == "dpop+jwt"
        assert header["alg"] == "ES256"
        pub = header["jwk"]
        assert set(pub.keys()) == {"kty", "crv", "x", "y"}
        point = (
            int.from_bytes(jws.unb64(pub["x"]), "big"),
            int.from_bytes(jws.unb64(pub["y"]), "big"),
        )
        assert len(sig) == 2 * p256.SIZE
        r = int.from_bytes(sig[: p256.SIZE], "big")
        s = int.from_bytes(sig[p256.SIZE :], "big")
        assert p256.verify(point, f"{parts[0]}.{parts[1]}".encode("ascii"), (r, s))
        assert payload["htm"] == "POST"
        assert payload["htu"] == expected_htu
        if expected_jti is not None:
            assert payload["jti"] == expected_jti
        assert payload["jti"] not in self.seen_jtis, "DPoP jti must be unique"
        self.seen_jtis.add(payload["jti"])
        return payload, point

    def opener(self, request, *, timeout):
        form = {k: v[0] for k, v in parse_qs(request.data.decode("utf-8")).items()}
        self.requests.append({"url": request.full_url, "form": form, "headers": dict(request.header_items())})
        date_header = email.utils.formatdate(self.server_now, usegmt=True)

        if request.full_url == self.revoke_uri:
            self.revoke_calls.append(form)
            return _HttpResponse(b"", status=200, headers={"Date": date_header})

        assert request.full_url == self.token_uri
        assert form["client_id"] == self.client_id
        if self.client_secret is None:
            assert "client_secret" not in form
        else:
            assert form.get("client_secret") == self.client_secret

        dpop = request.get_header("Dpop")
        assert dpop, "DPoP header required"
        grant_type = form["grant_type"]

        if grant_type == "authorization_code":
            assert form["code"] == self.expected_code
            assert form["redirect_uri"] == self.expected_redirect_uri
            computed = base64.urlsafe_b64encode(
                hashlib.sha256(form["code_verifier"].encode("ascii")).digest()
            ).rstrip(b"=").decode("ascii")
            assert computed == self.expected_challenge
            expected_jti = _oauth_login.code_jti(self.expected_code)
            _, point = self._verify_dpop(dpop, expected_htu=self.token_uri, expected_jti=expected_jti)
            self.bound_public_point = point
            claims = {
                "iss": self.issuer,
                "aud": self.client_id,
                "nonce": self.expected_nonce,
                "exp": self.server_now + 3600,
                "sub": "user-123",
            }
            claims.update(self.id_token_overrides)
            return _HttpResponse(
                {
                    "access_token": "ya29.initial-access",
                    "refresh_token": "1//initial-refresh",
                    "expires_in": 3600,
                    "scope": self.granted_scope,
                    "id_token": _make_id_token(claims),
                },
                status=200,
                headers={"DPoP-Nonce": "exchange-nonce-should-not-be-kept", "Date": date_header},
            )

        if grant_type == "refresh_token":
            self.refresh_calls += 1
            payload, point = self._verify_dpop(dpop, expected_htu=self.token_uri)
            if self.bound_public_point is not None:
                assert point == self.bound_public_point
            if self.clock_skew_fail_once and payload["iat"] != self.server_now:
                self.clock_skew_fail_once = False
                return _HttpResponse(
                    {"error": "invalid_dpop_proof", "error_description": "clock skew"},
                    status=400,
                    headers={"Date": date_header},
                )
            if self.require_refresh_nonce is not None and payload.get("nonce") != self.require_refresh_nonce:
                return _HttpResponse(
                    {"error": "use_dpop_nonce"},
                    status=400,
                    headers={"DPoP-Nonce": self.require_refresh_nonce, "Date": date_header},
                )
            if self.refresh_error is not None:
                return _HttpResponse(
                    {"error": self.refresh_error, "error_description": "SECRET_DESC_MUST_NOT_LEAK"},
                    status=400,
                    headers={"Date": date_header},
                )
            body = {
                "access_token": f"ya29.refreshed-{self.refresh_calls}",
                "expires_in": 3600,
            }
            if self.rotate_refresh_token is not None:
                body["refresh_token"] = self.rotate_refresh_token
            return _HttpResponse(
                body,
                status=200,
                headers={"DPoP-Nonce": f"next-nonce-{self.refresh_calls}", "Date": date_header},
            )

        raise AssertionError(f"Unexpected grant_type: {grant_type}")


class GeminiOAuthEnvAndLoginTests(unittest.TestCase):
    def test_unconfigured_client_id_fails_naming_variables(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(_oauth_login.OAuthConfigError) as caught:
                gemini_oauth_login.client_from_environment()
            self.assertIn(gemini_oauth_login.ENV_CLIENT_ID, str(caught.exception))
            self.assertIn(gemini_oauth_login.ENV_CLIENT_SECRET, str(caught.exception))

            # --status mode allows unset client_id.
            client = gemini_oauth_login.client_from_environment(require_client_id=False)
            self.assertIsNone(client.client_id)
            self.assertIsNone(client.client_secret)
            self.assertEqual(client.auth_uri, gemini_oauth_login.DEFAULT_AUTH_URI)
            self.assertEqual(client.token_uri, gemini_oauth_login.DEFAULT_TOKEN_URI)
            self.assertEqual(client.revoke_uri, gemini_oauth_login.DEFAULT_REVOKE_URI)
            self.assertEqual(client.accepted_issuers(), gemini_oauth_login.DEFAULT_ISSUERS)

    def test_loopback_login_saves_mode_0600_without_exchange_nonce_or_secret(self):
        google = _FakeGoogle()
        env = {
            gemini_oauth_login.ENV_CLIENT_ID: google.client_id,
            gemini_oauth_login.ENV_CLIENT_SECRET: google.client_secret,
        }
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "gemini-oauth" / "credentials.json"
            notices: queue.Queue[str] = queue.Queue()
            cancel = threading.Event()
            with mock.patch.dict(os.environ, env, clear=True):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(
                        gemini_oauth_login.login,
                        auth_file,
                        notify=notices.put,
                        cancel=cancel,
                        callback_port=0,
                        opener=google.opener,
                        now=google.server_now,
                    )
                    auth_url = notices.get(timeout=2).splitlines()[-1]
                    q = google.record_authorize(auth_url)
                    self.assertEqual(q["prompt"], ["consent"])
                    self.assertEqual(q["scope"], [gemini_oauth_login.SCOPES])
                    redirect = urlsplit(q["redirect_uri"][0])
                    self.assertEqual(redirect.path, gemini_oauth_login.CALLBACK_PATH)

                    # Wrong state rejected before real callback.
                    conn = http.client.HTTPConnection("127.0.0.1", redirect.port, timeout=2)
                    conn.request("GET", f"{redirect.path}?code={google.expected_code}&state=wrong")
                    self.assertEqual(conn.getresponse().status, 400)
                    conn.close()

                    # Real callback succeeds.
                    conn = http.client.HTTPConnection("127.0.0.1", redirect.port, timeout=2)
                    conn.request(
                        "GET",
                        f"{redirect.path}?code={google.expected_code}&state={q['state'][0]}",
                    )
                    self.assertEqual(conn.getresponse().status, 200)
                    conn.close()
                    future.result(timeout=3)

            self.assertEqual(stat.S_IMODE(auth_file.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(auth_file.parent.stat().st_mode), 0o700)
            raw_text = auth_file.read_text(encoding="utf-8")
            saved = json.loads(raw_text)
            self.assertEqual(saved["client_id"], google.client_id)
            self.assertEqual(saved["token_uri"], google.token_uri)
            self.assertEqual(saved["access"], "ya29.initial-access")
            self.assertEqual(saved["refresh"], "1//initial-refresh")
            # Exchange nonce is NOT kept; refreshes use a separate nonce.
            self.assertIsNone(saved["dpop_nonce"])
            self.assertNotIn(google.client_secret, raw_text)
            self.assertNotIn("email", saved)

            creds = gemini_oauth_login.load_gemini_credentials(auth_file=auth_file)
            self.assertNotIn("ya29.initial-access", repr(creds))
            self.assertNotIn("1//initial-refresh", repr(creds))

    def test_paste_login_without_client_secret_and_bare_google_issuer(self):
        google = _FakeGoogle(client_secret=None, issuer="accounts.google.com")
        env = {gemini_oauth_login.ENV_CLIENT_ID: google.client_id}
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "credentials.json"
            notices: list[str] = []

            def fake_paste(_prompt: str) -> str:
                auth_url = notices[-1].splitlines()[-1]
                q = google.record_authorize(auth_url)
                return f"{q['redirect_uri'][0]}?code={google.expected_code}&state={q['state'][0]}"

            with mock.patch.dict(os.environ, env, clear=True):
                gemini_oauth_login.login(
                    auth_file,
                    notify=notices.append,
                    cancel=threading.Event(),
                    callback_port=1458,
                    paste=fake_paste,
                    opener=google.opener,
                    now=google.server_now,
                )
            self.assertTrue(auth_file.exists())

    def test_scope_refusal_and_bad_id_token_save_nothing(self):
        cases = [
            ("narrowed-scope", {"granted_scope": "openid email profile"}, "scope"),
            ("bad-aud", {"id_token_overrides": {"aud": "other-client"}}, "ID token"),
            ("bad-nonce", {"id_token_overrides": {"nonce": "wrong-nonce"}}, "ID token"),
            ("bad-iss", {"id_token_overrides": {"iss": "https://evil.example"}}, "ID token"),
            ("expired-id", {"id_token_overrides": {"exp": 1_799_999_000}}, "ID token"),
        ]
        for label, kwargs, pattern in cases:
            with self.subTest(label=label):
                google = _FakeGoogle(**kwargs)
                env = {
                    gemini_oauth_login.ENV_CLIENT_ID: google.client_id,
                    gemini_oauth_login.ENV_CLIENT_SECRET: google.client_secret,
                }
                with tempfile.TemporaryDirectory() as tmp:
                    auth_file = Path(tmp) / "credentials.json"
                    notices: list[str] = []

                    def fake_paste(_prompt: str) -> str:
                        q = google.record_authorize(notices[-1].splitlines()[-1])
                        return f"{q['redirect_uri'][0]}?code={google.expected_code}&state={q['state'][0]}"

                    with mock.patch.dict(os.environ, env, clear=True):
                        with self.assertRaisesRegex(AccountServiceError, pattern):
                            gemini_oauth_login.login(
                                auth_file,
                                notify=notices.append,
                                cancel=threading.Event(),
                                callback_port=1458,
                                paste=fake_paste,
                                opener=google.opener,
                                now=google.server_now,
                            )
                    self.assertFalse(auth_file.exists())

    def test_refresh_handles_dpop_nonce_and_clock_skew_retries_and_rotation(self):
        google = _FakeGoogle(
            clock_skew_fail_once=True,
            require_refresh_nonce="refresh-nonce-1",
            rotate_refresh_token="1//rotated-refresh",
        )
        env = {
            gemini_oauth_login.ENV_CLIENT_ID: google.client_id,
            gemini_oauth_login.ENV_CLIENT_SECRET: google.client_secret,
        }
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "credentials.json"
            notices: list[str] = []

            def fake_paste(_prompt: str) -> str:
                q = google.record_authorize(notices[-1].splitlines()[-1])
                return f"{q['redirect_uri'][0]}?code={google.expected_code}&state={q['state'][0]}"

            with mock.patch.dict(os.environ, env, clear=True):
                gemini_oauth_login.login(
                    auth_file,
                    notify=notices.append,
                    cancel=threading.Event(),
                    callback_port=1458,
                    paste=fake_paste,
                    opener=google.opener,
                    now=google.server_now,
                )
                creds = gemini_oauth_login.load_gemini_credentials(auth_file=auth_file)
                # Pass a skewed local clock (+120s) to trigger invalid_dpop_proof AND use_dpop_nonce.
                refreshed = gemini_oauth_login.refresh_gemini_credentials(
                    creds,
                    opener=google.opener,
                    now=google.server_now + 120,
                )
            # Attempt 1: clock skew -> Date header -> Attempt 2: use_dpop_nonce -> Attempt 3: 200 OK.
            self.assertEqual(google.refresh_calls, 3)
            self.assertEqual(refreshed.access_token, "ya29.refreshed-3")
            self.assertEqual(refreshed.refresh_token, "1//rotated-refresh")
            self.assertEqual(refreshed.dpop_nonce, "next-nonce-3")

    def test_refresh_invalid_grant_and_client_mismatch_fail_cleanly(self):
        google = _FakeGoogle(require_refresh_nonce=None, refresh_error="invalid_grant")
        env = {
            gemini_oauth_login.ENV_CLIENT_ID: google.client_id,
            gemini_oauth_login.ENV_CLIENT_SECRET: google.client_secret,
        }
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "credentials.json"
            notices: list[str] = []
            with mock.patch.dict(os.environ, env, clear=True):
                gemini_oauth_login.login(
                    auth_file,
                    notify=notices.append,
                    cancel=threading.Event(),
                    callback_port=1458,
                    paste=lambda _p: f"{google.record_authorize(notices[-1].splitlines()[-1])['redirect_uri'][0]}?code={google.expected_code}&state={parse_qs(urlsplit(notices[-1].splitlines()[-1]).query)['state'][0]}",
                    opener=google.opener,
                    now=google.server_now,
                )
                creds = gemini_oauth_login.load_gemini_credentials(auth_file=auth_file)
                with self.assertRaises(gemini_oauth_login.GeminiRefreshAuthError) as caught:
                    gemini_oauth_login.refresh_gemini_credentials(creds, opener=google.opener, now=google.server_now)
                self.assertIn("/login", str(caught.exception))
                self.assertNotIn("SECRET_DESC_MUST_NOT_LEAK", str(caught.exception))

            # Changing configured client ID stops refresh before calling Google.
            with mock.patch.dict(
                os.environ,
                {gemini_oauth_login.ENV_CLIENT_ID: "different-client"},
                clear=True,
            ):
                with self.assertRaisesRegex(gemini_oauth_login.GeminiRefreshAuthError, "another OAuth client"):
                    gemini_oauth_login.refresh_gemini_credentials(
                        creds,
                        opener=mock.Mock(side_effect=AssertionError("must not send refresh")),
                    )

    def test_concurrent_refresh_under_lock_performs_only_one_request(self):
        google = _FakeGoogle(require_refresh_nonce=None)
        env = {
            gemini_oauth_login.ENV_CLIENT_ID: google.client_id,
            gemini_oauth_login.ENV_CLIENT_SECRET: google.client_secret,
        }
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "credentials.json"
            notices: list[str] = []
            with mock.patch.dict(os.environ, env, clear=True):
                gemini_oauth_login.login(
                    auth_file,
                    notify=notices.append,
                    cancel=threading.Event(),
                    callback_port=1458,
                    paste=lambda _p: f"{google.record_authorize(notices[-1].splitlines()[-1])['redirect_uri'][0]}?code={google.expected_code}&state={parse_qs(urlsplit(notices[-1].splitlines()[-1]).query)['state'][0]}",
                    opener=google.opener,
                    now=google.server_now,
                )
                creds = gemini_oauth_login.load_gemini_credentials(auth_file=auth_file)
                in_refresh = threading.Event()
                release = threading.Event()

                def slow_opener(request, *, timeout):
                    in_refresh.set()
                    release.wait(timeout=2)
                    return google.opener(request, timeout=timeout)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    f1 = pool.submit(
                        gemini_oauth_login.refresh_gemini_credentials,
                        creds,
                        opener=slow_opener,
                        now=google.server_now,
                    )
                    self.assertTrue(in_refresh.wait(timeout=2))
                    f2 = pool.submit(
                        gemini_oauth_login.refresh_gemini_credentials,
                        creds,
                        opener=slow_opener,
                        now=google.server_now,
                    )
                    time.sleep(0.05)
                    release.set()
                    r1 = f1.result(timeout=3)
                    r2 = f2.result(timeout=3)
            self.assertEqual(google.refresh_calls, 1)
            self.assertEqual(r1.access_token, r2.access_token)

    def test_cli_status_logout_and_revoke(self):
        google = _FakeGoogle(require_refresh_nonce=None)
        env = {
            gemini_oauth_login.ENV_CLIENT_ID: google.client_id,
            gemini_oauth_login.ENV_CLIENT_SECRET: google.client_secret,
        }
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "credentials.json"
            notices: list[str] = []
            with mock.patch.dict(os.environ, env, clear=True):
                gemini_oauth_login.login(
                    auth_file,
                    notify=notices.append,
                    cancel=threading.Event(),
                    callback_port=1458,
                    paste=lambda _p: f"{google.record_authorize(notices[-1].splitlines()[-1])['redirect_uri'][0]}?code={google.expected_code}&state={parse_qs(urlsplit(notices[-1].splitlines()[-1]).query)['state'][0]}",
                    opener=google.opener,
                    now=google.server_now,
                )
                out = io.StringIO()
                err = io.StringIO()
                rc = gemini_oauth_login.main(["--auth-file", str(auth_file), "--status"], stdout=out, stderr=err)
                self.assertEqual(rc, 0, err.getvalue())
                status_text = out.getvalue()
                self.assertIn(f"configured.client_id: {google.client_id}", status_text)
                self.assertIn("configured.client_secret: set (PYTHIA_GEMINI_OAUTH_CLIENT_SECRET)", status_text)
                self.assertNotIn(google.client_secret, status_text)
                self.assertNotIn("ya29.initial-access", status_text)
                self.assertNotIn("1//initial-refresh", status_text)

                # --revoke declined interactively keeps the file.
                out_cancel = io.StringIO()
                rc_cancel = gemini_oauth_login.main(
                    ["--auth-file", str(auth_file), "--revoke"],
                    input_fn=lambda _p: "n",
                    stdout=out_cancel,
                    stderr=err,
                )
                self.assertEqual(rc_cancel, 1)
                self.assertIn("Warning:", out_cancel.getvalue())
                self.assertTrue(auth_file.exists())

                # --revoke --yes revokes remotely (empty 200 body) and deletes the file.
                msg = gemini_oauth_login.revoke(auth_file, opener=google.opener)
                self.assertIn("Revoked", msg)
                self.assertEqual(google.revoke_calls, [{"token": "1//initial-refresh"}])
                self.assertFalse(auth_file.exists())

    def test_no_google_oauth_client_credentials_in_pythia_package(self):
        root = Path(__file__).resolve().parent.parent / "pythia"
        client_id_re = re.compile(r"[0-9]+-[A-Za-z0-9_-]+\.apps\.googleusercontent\.com")
        secret_re = re.compile("GOC" + r"SPX-[A-Za-z0-9_-]+")
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(client_id_re.search(text), f"Google OAuth client ID found in {path}")
            self.assertIsNone(secret_re.search(text), f"Google OAuth client secret found in {path}")


_PLAN_URL = "https://generativelanguage.googleapis.com/v1beta/interactions:createPerUserQuota"
_PLAN_CATALOG = f"""[catalog]
version = 4
[model.gemini-4-hydrogen-plan]
endpoint.api = gemini-interactions
endpoint.model = gemini-4-hydrogen
endpoint.url = {_PLAN_URL}
endpoint.auth = gemini-oauth-login
"""


def _write_gemini_creds(
    auth_file: Path,
    *,
    client_id: str,
    access: str,
    expires_at: float,
    refresh: str = "1//refresh-token",
    token_uri: str = gemini_oauth_login.DEFAULT_TOKEN_URI,
) -> p256.PrivateKey:
    key = _oauth_login.generate_dpop_key()
    _oauth_login.write_private_json(
        auth_file,
        {
            "client_id": client_id,
            "token_uri": token_uri,
            "access": access,
            "expires_at": expires_at,
            "refresh": refresh,
            "dpop_key": _oauth_login.dpop_key_to_jwk(key),
            "dpop_nonce": None,
        },
    )
    return key


def _context() -> InteractionContext:
    return InteractionContext((Init("test"), Message("user", "hello")))


def _ok_interaction(text: str = "pong") -> _HttpResponse:
    return _HttpResponse(
        {
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": text}]}],
        },
        status=200,
    )


class GeminiInteractionsOAuthAdapterTests(unittest.TestCase):
    def test_catalog_enforces_google_host_and_rejects_api_key(self):
        catalog = parse_model_catalog(_PLAN_CATALOG)
        binding = catalog.bind(name="gemini-4-hydrogen-plan")
        self.assertEqual(binding.endpoint.auth, "gemini-oauth-login")
        self.assertTrue(binding.supports_login)
        self.assertFalse(binding.supports_account_services)

        with self.assertRaises(ValueError):
            parse_model_catalog(_PLAN_CATALOG.replace("generativelanguage.googleapis.com", "evil.example"))
        with self.assertRaises(ValueError):
            parse_model_catalog(_PLAN_CATALOG.replace("https://", "http://"))

        parser = build_parser("test")
        with self.assertRaisesRegex(ValueError, "--endpoint-api-key is not used with Gemini OAuth login"):
            prepare_namespace(
                parser.parse_args(["--model", "gemini-4-hydrogen-plan", "--endpoint-api-key", "k"]),
                catalog=catalog,
            )

    def test_unconfigured_env_raises_config_error_while_missing_file_raises_login_unavailable(self):
        catalog = parse_model_catalog(_PLAN_CATALOG)
        parser = build_parser("test")
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            args = prepare_namespace(
                parser.parse_args(["--model", "gemini-4-hydrogen-plan", "--endpoint-auth-file", str(missing)]),
                catalog=catalog,
            )
            self.assertTrue(supports_login(args))

            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ModelConfigurationError) as caught:
                    build_model(args)
                self.assertNotIsInstance(caught.exception, _oauth_login.LoginUnavailable)
                self.assertIn(gemini_oauth_login.ENV_CLIENT_ID, str(caught.exception))

            with mock.patch.dict(os.environ, {gemini_oauth_login.ENV_CLIENT_ID: "cid"}, clear=True):
                with self.assertRaises(gemini_oauth_login.GeminiAuthUnavailable) as caught2:
                    build_model(args)
                self.assertIsInstance(caught2.exception, _oauth_login.LoginUnavailable)

    def test_adapter_sends_bearer_refreshes_proactively_and_after_401(self):
        catalog = parse_model_catalog(_PLAN_CATALOG)
        parser = build_parser("test")
        google = _FakeGoogle(require_refresh_nonce=None)
        env = {
            gemini_oauth_login.ENV_CLIENT_ID: google.client_id,
            gemini_oauth_login.ENV_CLIENT_SECRET: google.client_secret,
        }
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "credentials.json"
            # Start with an expiring token (expires in 60s < 300s margin) to exercise proactive refresh.
            key = _write_gemini_creds(
                auth_file,
                client_id=google.client_id,
                access="ya29.expiring",
                expires_at=time.time() + 60,
            )
            google.bound_public_point = key.public
            args = prepare_namespace(
                parser.parse_args(["--model", "gemini-4-hydrogen-plan", "--endpoint-auth-file", str(auth_file)]),
                catalog=catalog,
            )
            seen_headers: list[dict] = []

            def api_opener(request, *, timeout):
                del timeout
                seen_headers.append({k.lower(): v for k, v in request.header_items()})
                return _ok_interaction("fresh-answer")

            with mock.patch.dict(os.environ, env, clear=True):
                model = build_model(args, opener=api_opener, auth_opener=google.opener)
                sample = model.sample(_context(), sample_params=SampleParams(transient_retries=0))
            self.assertEqual(sample.items[0].content, "fresh-answer")
            self.assertEqual(google.refresh_calls, 1)
            self.assertEqual(seen_headers[0]["authorization"], "Bearer ya29.refreshed-1")
            self.assertNotIn("x-goog-api-key", seen_headers[0])
            self.assertIn("oauth_refresh", sample.recovery)

            # Now write a non-expiring token and return 401 once to test 401 refresh recovery.
            key2 = _write_gemini_creds(
                auth_file,
                client_id=google.client_id,
                access="ya29.stale",
                expires_at=time.time() + 3600,
            )
            google.bound_public_point = key2.public
            api_responses = iter([
                _HttpResponse({"error": {"code": 401, "status": "UNAUTHENTICATED", "message": "expired"}}, status=401),
                _ok_interaction("after-401"),
            ])
            seen_headers_401: list[dict] = []

            def opener_401(request, *, timeout):
                del timeout
                seen_headers_401.append({k.lower(): v for k, v in request.header_items()})
                return next(api_responses)

            with mock.patch.dict(os.environ, env, clear=True):
                model2 = build_model(args, opener=opener_401, auth_opener=google.opener)
                sample2 = model2.sample(_context(), sample_params=SampleParams(transient_retries=0))
            self.assertEqual(sample2.items[0].content, "after-401")
            self.assertEqual(google.refresh_calls, 2)
            self.assertEqual(seen_headers_401[0]["authorization"], "Bearer ya29.stale")
            self.assertEqual(seen_headers_401[1]["authorization"], "Bearer ya29.refreshed-2")
            self.assertIn("oauth_refresh", sample2.recovery)

    def test_plan_error_table_across_all_three_body_shapes(self):
        catalog = parse_model_catalog(_PLAN_CATALOG)
        parser = build_parser("test")
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "credentials.json"
            _write_gemini_creds(
                auth_file,
                client_id="cid",
                access="ya29.valid",
                expires_at=time.time() + 3600,
            )
            args = prepare_namespace(
                parser.parse_args(["--model", "gemini-4-hydrogen-plan", "--endpoint-auth-file", str(auth_file)]),
                catalog=catalog,
            )

            def wrap_shapes(obj: dict) -> list[tuple[str, bytes]]:
                raw = json.dumps(obj).encode("utf-8")
                arr = json.dumps([obj]).encode("utf-8")
                sse = b"event: error\ndata: " + raw + b"\n\n"
                return [("object", raw), ("array", arr), ("sse", sse)]

            def run_error(status: int, raw_body: bytes, *, headers=None, retries: int = 1):
                calls = 0

                def opener(request, *, timeout):
                    nonlocal calls
                    del request, timeout
                    calls += 1
                    return _HttpResponse(raw_body, status=status, headers=headers)

                with mock.patch.dict(os.environ, {gemini_oauth_login.ENV_CLIENT_ID: "cid"}, clear=True):
                    model = build_model(args, opener=opener)
                    model._retry_sleep = lambda _s: None
                    try:
                        model.sample(_context(), sample_params=SampleParams(transient_retries=retries))
                    except Exception as exc:
                        return exc, calls
                raise AssertionError("Expected sample to raise")

            # 1. Per-minute 429: retried, ModelRateLimitError ELIGIBLE.
            for shape, raw in wrap_shapes({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Rate limited"}}):
                with self.subTest(case="per_minute", shape=shape):
                    exc, calls = run_error(429, raw, retries=1)
                    self.assertIsInstance(exc, ModelRateLimitError)
                    self.assertIs(exc.retry_state, RetryState.ELIGIBLE)
                    self.assertEqual(calls, 2)

            # 2. Per-day 429: NOT retried, ModelRateLimitError NONE, reset from Retry-After.
            daily_obj = {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Quota exceeded",
                    "details": [{
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": "GenerateRequestsPerDayPerUser", "quotaValue": "100"}],
                    }],
                }
            }
            for shape, raw in wrap_shapes(daily_obj):
                with self.subTest(case="per_day", shape=shape):
                    exc, calls = run_error(429, raw, headers={"Retry-After": "3600"}, retries=2)
                    self.assertIsInstance(exc, ModelRateLimitError)
                    self.assertIs(exc.retry_state, RetryState.NONE)
                    self.assertEqual(calls, 1)
                    self.assertEqual(exc.retry_after_seconds, 3600.0)
                    self.assertIn("resets in 1h 0m", exc.failure.message)

            # 3. 429 daily limit 0 -> ModelConfigurationError, NOT retried.
            zero_obj = {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Quota exceeded",
                    "details": [{
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": "GenerateRequestsPerDayPerUser", "quotaValue": "0"}],
                    }],
                }
            }
            for shape, raw in wrap_shapes(zero_obj):
                with self.subTest(case="limit_0", shape=shape):
                    exc, calls = run_error(429, raw, retries=2)
                    self.assertIsInstance(exc, ModelConfigurationError)
                    self.assertEqual(exc.failure.category, "configuration")
                    self.assertEqual(calls, 1)

            # 4. 400 not supported for per-user quota -> ModelConfigurationError.
            for shape, raw in wrap_shapes({"error": {"code": 400, "message": "Model not supported for per-user quota"}}):
                with self.subTest(case="not_supported_400", shape=shape):
                    exc, calls = run_error(400, raw, retries=1)
                    self.assertIsInstance(exc, ModelConfigurationError)
                    self.assertEqual(exc.failure.category, "configuration")
                    self.assertEqual(calls, 1)

            # 5. 403 insufficient scopes -> ModelAuthenticationError with auth_source=login.
            scope_obj = {
                "error": {
                    "code": 403,
                    "message": "Insufficient scopes",
                    "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "ACCESS_TOKEN_SCOPE_INSUFFICIENT"}],
                }
            }
            for shape, raw in wrap_shapes(scope_obj):
                with self.subTest(case="insufficient_scopes", shape=shape):
                    exc, _ = run_error(403, raw, retries=0)
                    self.assertIsInstance(exc, ModelAuthenticationError)
                    self.assertEqual(exc.failure.auth_source, "login")
                    self.assertIn("/login", exc.failure.message)

            # 6. 403 SERVICE_DISABLED and unauthorized OAuth client -> ModelConfigurationError.
            disabled_obj = {
                "error": {
                    "code": 403,
                    "message": "Disabled",
                    "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "SERVICE_DISABLED"}],
                }
            }
            for shape, raw in wrap_shapes(disabled_obj):
                with self.subTest(case="service_disabled", shape=shape):
                    exc, _ = run_error(403, raw, retries=0)
                    self.assertIsInstance(exc, ModelConfigurationError)
                    self.assertEqual(exc.failure.category, "configuration")

            exc_client, _ = run_error(
                403,
                json.dumps({"error": {"code": 403, "message": "The OAuth client is not authorized"}}).encode(),
                retries=0,
            )
            self.assertIsInstance(exc_client, ModelConfigurationError)
            self.assertEqual(exc_client.failure.category, "configuration")

            # 7. 402 and other 403 -> ModelAuthenticationError pointing to PLANS_URL.
            for status in (402, 403):
                for shape, raw in wrap_shapes({"error": {"code": status, "message": "No qualifying plan"}}):
                    with self.subTest(case=f"no_plan_{status}", shape=shape):
                        exc, _ = run_error(status, raw, retries=0)
                        self.assertIsInstance(exc, ModelAuthenticationError)
                        self.assertEqual(exc.failure.auth_source, "login")
                        self.assertIn(PLANS_URL, exc.failure.message)


class GeminiOAuthIntegrationTests(unittest.TestCase):
    def test_user_tools_dispatches_gemini_login_allows_resumed_history_and_refuses_quota(self):
        catalog = parse_model_catalog(_PLAN_CATALOG)
        parser = build_parser("test")
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "credentials.json"
            args = prepare_namespace(
                parser.parse_args(["--model", "gemini-4-hydrogen-plan", "--endpoint-auth-file", str(auth_file)]),
                catalog=catalog,
            )
            called = []

            def fake_gemini_login(path, **kwargs):
                called.append((path, kwargs))

            env = user_tools.create_user_environment(
                args,
                notify=lambda _t: None,
                cancel=threading.Event(),
                expected_account=None,
                provider_history=True,  # Resumed Gemini session with thought signatures.
            )
            with mock.patch.object(user_tools, "gemini_login", side_effect=fake_gemini_login):
                res_ok = env.execute_tool_calls((ToolCall("login", "c1", "{}"),)).items[0]
                self.assertTrue(res_ok.success, res_ok.output)
                self.assertIn("Gemini OAuth credentials saved", res_ok.output)
                self.assertEqual(len(called), 1)
                self.assertEqual(called[0][0], auth_file.resolve())

                res_ws = env.execute_tool_calls(
                    (ToolCall("login", "c2", '{"workspace_id":"ws1"}'),)
                ).items[0]
                self.assertFalse(res_ws.success)
                self.assertIn("workspace", res_ws.output)

                res_quota = env.execute_tool_calls((ToolCall("quota", "c3", "{}"),)).items[0]
                self.assertFalse(res_quota.success)

    def test_auto_config_and_credential_checks_for_gemini_oauth_login(self):
        catalog = parse_model_catalog(_PLAN_CATALOG)
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "credentials.json"
            cfg_path = Path(tmp) / "auto.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "version": 3,
                        "main": {
                            "model": "gemini-4-hydrogen-plan",
                            "endpoint_auth": "gemini-oauth-login",
                            "codex_auth_file": str(auth_file),
                        },
                    }
                ),
                encoding="utf-8",
            )
            settings = _auto_config.resolve_config(cfg_path, {}, catalog=catalog)
            binding = _auto_config.namespace(settings[1], catalog).model_binding
            self.assertEqual(binding.endpoint.auth, "gemini-oauth-login")
            self.assertEqual(binding.endpoint.auth_file, str(auth_file.resolve()))

            # Unset client ID fails naming env var.
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(ValueError, gemini_oauth_login.ENV_CLIENT_ID):
                    auto._check_credentials(settings, (1,), catalog)

            # Set client ID but missing credential file fails naming the file.
            with mock.patch.dict(os.environ, {gemini_oauth_login.ENV_CLIENT_ID: "cid"}, clear=True):
                with self.assertRaisesRegex(ValueError, "Gemini OAuth login"):
                    auto._check_credentials(settings, (1,), catalog)

                # Once credential file exists, check succeeds.
                _write_gemini_creds(auth_file, client_id="cid", access="ya29.ok", expires_at=time.time() + 3600)
                auto._check_credentials(settings, (1,), catalog)

    def test_cli_starts_without_gemini_credentials_but_refuses_unconfigured_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat_file = Path(tmp) / "catalog.ini"
            cat_file.write_text(_PLAN_CATALOG, encoding="utf-8")
            auth_file = Path(tmp) / "missing-creds.json"
            save_file = Path(tmp) / "session.jsonl"
            argv = [
                "--model-catalog", str(cat_file),
                "--model", "gemini-4-hydrogen-plan",
                "--endpoint-auth-file", str(auth_file),
                "--save", str(save_file),
                "--toolset", "none",
            ]
            # Unconfigured client ID -> CLI fails immediately with exit code 1 and names env var.
            stderr_unconf = io.StringIO()
            fake_tty = mock.Mock()
            fake_tty.isatty.return_value = True
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(sys, "stdin", fake_tty),
                mock.patch.object(sys, "stdout", fake_tty),
                mock.patch.object(sys, "stderr", stderr_unconf),
            ):
                rc = cli.main(argv)
            self.assertEqual(rc, 1)
            self.assertIn(gemini_oauth_login.ENV_CLIENT_ID, stderr_unconf.getvalue())

            # Configured client ID + missing creds -> interactive _run receives model=None.
            captured = []

            async def fake_run(model, *args, **kwargs):
                captured.append(model)
                return 0

            with (
                mock.patch.dict(os.environ, {gemini_oauth_login.ENV_CLIENT_ID: "cid"}, clear=True),
                mock.patch.object(sys, "stdin", fake_tty),
                mock.patch.object(sys, "stdout", fake_tty),
                mock.patch.object(cli, "_run", side_effect=fake_run),
                mock.patch.object(cli, "PosixTerminal", return_value=mock.Mock()),
            ):
                rc2 = cli.main(argv)
            self.assertEqual(rc2, 0)
            self.assertEqual(captured, [None])

    def test_exec_command_strips_gemini_client_secret_from_subprocess_env(self):
        secret_val = "SECRET_SHOULD_NOT_REACH_CMD"
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                os.environ,
                {
                    gemini_oauth_login.ENV_CLIENT_ID: "visible-client-id",
                    gemini_oauth_login.ENV_CLIENT_SECRET: secret_val,
                },
            ):
                with DefaultEnvironment(cwd=tmp, enable_workspace=True) as env:
                    result = env.execute_tool_calls(
                        (
                            ToolCall(
                                "exec_command",
                                "cmd1",
                                json.dumps(
                                    {
                                        "cmd": (
                                            'python3 -c "import os; '
                                            'print(\'ID=\', os.environ.get(\'PYTHIA_GEMINI_OAUTH_CLIENT_ID\')); '
                                            'print(\'SEC=\', os.environ.get(\'PYTHIA_GEMINI_OAUTH_CLIENT_SECRET\'))"'
                                        ),
                                        "login": False,
                                    }
                                ),
                            ),
                        )
                    ).items[0]
            self.assertTrue(result.success, result.output)
            self.assertIn("ID= visible-client-id", result.output)
            self.assertIn("SEC= None", result.output)
            self.assertNotIn(secret_val, result.output)


if __name__ == "__main__":
    unittest.main()
