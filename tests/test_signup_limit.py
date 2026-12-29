"""The platform limits new free accounts per address: this server must name the
visitor's address and show the platform's reason instead of a login error."""
import httpx
import pytest

from conftest import _mods
from test_mcp_auth import REDIRECT, Client, register

REASON = "This network already has 2 free accounts. Write to support@dreamagent.cloud."


@pytest.fixture
def client(live):
    return Client(live)


def sign_in(client, oauth_client, address):
    return client.http.post("/authorize", headers={"X-Real-IP": address}, follow_redirects=False, data={
        "client_id": oauth_client["client_id"], "redirect_uri": REDIRECT, "response_type": "code",
        "state": "s", "code_challenge": "x" * 43, "code_challenge_method": "S256", "google_credential": "g"})


def platform(monkeypatch, status, body):
    calls = []

    class FakeHttp:
        def __init__(self, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass

        async def post(self, url, json=None, headers=None):
            calls.append((url, headers))
            return httpx.Response(status, json=body)
    oauth = _mods()[1]
    monkeypatch.setattr(oauth.httpx, "AsyncClient", FakeHttp)
    return oauth, calls


def test_visitor_address_is_sent(client, monkeypatch):
    app = register(client)
    _, calls = platform(monkeypatch, 200, {"token": "t", "user": {"id": 1}})
    assert sign_in(client, app, "203.0.113.25").status_code == 302
    assert calls[0][0].endswith("/auth/google") and calls[0][1] == {"X-Signup-Address": "203.0.113.25"}


def test_reason_is_shown_and_is_not_a_failed_login(client, monkeypatch):
    app = register(client)
    oauth, _ = platform(monkeypatch, 403, {"detail": REASON, "code": "signup_limit"})
    failures = []
    monkeypatch.setattr(oauth, "_record_failure", lambda *a: failures.append(a))
    r = sign_in(client, app, "203.0.113.26")
    assert r.status_code == 200 and REASON in r.text and failures == []


@pytest.mark.parametrize("body", [{"detail": "Disposable email domains are not allowed."}, ["odd"]])
def test_other_refusals_stay_a_plain_failure(client, monkeypatch, body):
    app = register(client)
    platform(monkeypatch, 403, body)
    assert "Google sign-in failed" in sign_in(client, app, "203.0.113.27").text
