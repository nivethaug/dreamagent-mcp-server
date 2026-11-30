"""dreamagent_build_publish must not fail (or stack builds) when a build is
simply slow.

2026-11-30, live: builds on the CPU-throttled worker exceeded the API
gateway's 300 s cut. The platform kept building and finished with 200, but
the tool surfaced the gateway's 504 as an error — and each retry started
ANOTHER build for the same project (four of them that morning).

Pinned here:
  * the client turns a timeout or a 504 into {"status": "still_building"}
  * the tool refuses to start a second build while one is running
  * the tool's reply says to poll dreamagent_get_project_status, never retry

Runs against the real server over HTTP with a faked DreamAgent API (same
fixtures as the auth suite).
"""
import asyncio
import base64
import hashlib
import json
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from conftest import API_KEY, _mods

REDIRECT = "https://claude.ai/api/mcp/auth_callback"
ACCEPT = "application/json, text/event-stream"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _rpc(resp):
    if resp.status_code != 200:
        return None
    if "text/event-stream" in resp.headers.get("content-type", ""):
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                return json.loads(line[5:].strip())
        return None
    return resp.json()


def _tool_text(resp) -> str:
    message = _rpc(resp)
    assert message and "error" not in message, message
    result = message["result"]
    assert not result.get("isError"), result
    return "".join(part.get("text", "") for part in result.get("content", []))


class _Client:
    def __init__(self, base):
        self.http = httpx.Client(base_url=base, timeout=30)

    def post(self, method, params=None, headers=None):
        h = {"Accept": ACCEPT, "Content-Type": "application/json"}
        h.update(headers or {})
        body = {"jsonrpc": "2.0", "id": 1, "method": method}
        if params is not None:
            body["params"] = params
        return self.http.post("/mcp", json=body, headers=h)

    def initialize(self, headers=None):
        r = self.post("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                     "clientInfo": {"name": "bp-tests", "version": "1"}}, headers)
        sid = r.headers.get("mcp-session-id")
        if sid:
            self.http.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                           headers={"Accept": ACCEPT, "Content-Type": "application/json",
                                    "Mcp-Session-Id": sid})
        return r, sid

    def call(self, name, arguments=None, headers=None, sid=None):
        h = dict(headers or {})
        if sid:
            h["Mcp-Session-Id"] = sid
        return self.post("tools/call", {"name": name, "arguments": arguments or {}}, h)


def connect(live):
    """Register + sign in + exchange: a client whose calls act as the user."""
    client = _Client(live)
    r = client.http.post("/register", json={"redirect_uris": [REDIRECT], "client_name": "bp-tests",
                                            "token_endpoint_auth_method": "none"})
    assert r.status_code == 201, r.text
    oauth_client = r.json()
    verifier = "bp-verifier-" + "x" * 43
    query = {"client_id": oauth_client["client_id"], "redirect_uri": REDIRECT,
             "response_type": "code", "state": "s1",
             "code_challenge": _b64url(hashlib.sha256(verifier.encode()).digest()),
             "code_challenge_method": "S256"}
    assert client.http.get("/authorize", params=query).status_code == 200
    r = client.http.post("/authorize", data={**query, "email": "u@example.com", "password": "p"},
                         follow_redirects=False)
    assert r.status_code == 302, r.text[:200]
    code = parse_qs(urlsplit(r.headers["location"]).query)["code"][0]
    r = client.http.post("/token", data={"grant_type": "authorization_code", "code": code,
                                         "redirect_uri": REDIRECT, "code_verifier": verifier,
                                         "client_id": oauth_client["client_id"]})
    assert r.status_code == 200, r.text
    return client, {"Authorization": f"Bearer {r.json()['access_token']}"}


# ---------------------------------------------------------------------------
# the client method
# ---------------------------------------------------------------------------

def _api_client():
    """A DreamAgentClient with a request token bound (hosted mode) and a fake
    HTTP pool — no network is possible from these tests."""
    dc = _mods()[2]
    from auth import AuthManager
    api = dc.DreamAgentClient(AuthManager(api_url="http://api.test", email="", password=""))
    dc.set_request_token("da_" + "t" * 48)
    return api


def test_timeout_while_building_means_still_building(monkeypatch):
    api = _api_client()

    class Slow:
        def post(self, *a, **kw):
            raise httpx.ReadTimeout("gateway cut at 300 s")

    monkeypatch.setattr(api, "_http", Slow())
    assert api.build_publish(2240) == {"status": "still_building"}


def test_gateway_504_means_still_building(monkeypatch):
    api = _api_client()

    class Cut:
        def post(self, *a, **kw):
            class R:
                status_code = 504
                text = "<html>504</html>"
                def json(self):
                    return {}
            return R()

    monkeypatch.setattr(api, "_http", Cut())
    assert api.build_publish(2240) == {"status": "still_building"}


def test_a_real_error_is_still_an_error(monkeypatch):
    api = _api_client()

    class Down:
        def post(self, *a, **kw):
            class R:
                status_code = 500
                text = "boom"
                def json(self):
                    return {"detail": "boom"}
            return R()

    monkeypatch.setattr(api, "_http", Down())
    with pytest.raises(Exception) as e:
        api.build_publish(2240)
    assert "500" in str(e.value) or "boom" in str(e.value).lower()


# ---------------------------------------------------------------------------
# the tool, over the real (locally hosted) server
# ---------------------------------------------------------------------------

def _fake_api(monkeypatch, fakes, *, build_result=None, status="ready"):
    server, oauth, dc, _ = _mods()

    class FakeClient:
        def get_plan_slug(self):
            return "pro"

        def get_project_status(self, project_id):
            fakes.status_checks += 1
            return {"status": fakes.project_status}

        def build_publish(self, project_id):
            fakes.builds_started += 1
            if isinstance(build_result, Exception):
                raise build_result
            return build_result or {"status": "ok", "domain": "demo"}

    monkeypatch.setattr(server, "client", lambda: FakeClient())
    fakes.builds_started = 0
    fakes.status_checks = 0
    fakes.project_status = status


def _call_build(live, auth, confirm=True):
    client = _Client(live)
    _, sid = client.initialize(auth)
    return _tool_text(client.call("dreamagent_build_publish", {"project_id": 2240, "confirm": confirm},
                                  headers=auth, sid=sid))


def test_slow_build_reports_running_not_failed(live, fakes, monkeypatch):
    _fake_api(monkeypatch, fakes, build_result={"status": "still_building"})
    client, auth = connect(live)
    text = _call_build(live, auth)
    assert "IS RUNNING" in text and "Do NOT call this tool again" in text
    assert "dreamagent_get_project_status" in text
    assert fakes.builds_started == 1


def test_a_running_build_blocks_a_second_one(live, fakes, monkeypatch):
    _fake_api(monkeypatch, fakes, status="building")
    client, auth = connect(live)
    text = _call_build(live, auth)
    assert "already running" in text and "Do NOT call this again" in text
    assert fakes.builds_started == 0, "no second build may be started"


@pytest.mark.parametrize("busy", ["creating", "deploying", "queued"])
def test_every_in_progress_status_blocks(live, fakes, monkeypatch, busy):
    _fake_api(monkeypatch, fakes, status=busy)
    client, auth = connect(live)
    assert "already running" in _call_build(live, auth)
    assert fakes.builds_started == 0


def test_a_failed_project_can_build_again(live, fakes, monkeypatch):
    _fake_api(monkeypatch, fakes, status="failed")
    client, auth = connect(live)
    text = _call_build(live, auth)
    assert "Build & publish started" in text and fakes.builds_started == 1


def test_status_check_failure_does_not_block_the_build(live, fakes, monkeypatch):
    server, oauth, dc, _ = _mods()

    class FakeClient:
        def get_plan_slug(self):
            return "pro"

        def get_project_status(self, project_id):
            raise dc.DreamAgentAPIError("status lookup failed", 503)

        def build_publish(self, project_id):
            fakes.builds_started = getattr(fakes, "builds_started", 0) + 1
            return {"status": "ok"}

    monkeypatch.setattr(server, "client", lambda: FakeClient())
    fakes.builds_started = 0
    client, auth = connect(live)
    assert "Build & publish started" in _call_build(live, auth)
    assert fakes.builds_started == 1


def test_confirm_is_still_required(live, fakes, monkeypatch):
    _fake_api(monkeypatch, fakes)
    client, auth = connect(live)
    text = _call_build(live, auth, confirm=False)
    assert "CONFIRMATION REQUIRED" in text and fakes.builds_started == 0
