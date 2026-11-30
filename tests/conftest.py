"""Shared fixtures: an isolated OAuth state, fakes for the DreamAgent API, and
the MCP server running over HTTP exactly the way production starts it.

    python -m pytest -q tests
"""
import asyncio
import os
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

REPO = Path(__file__).resolve().parent.parent
API_KEY = "da_" + "a" * 48                 # the connection key the fake API hands out
KEY_ID = 7001
STATE_DIR = None                           # set by the `live` fixture


def _mods():
    """Import the server modules AFTER the isolated env is in place (oauth.py
    reads its file locations and issuer from the environment at import)."""
    sys.path.insert(0, str(REPO))
    import server, oauth, dreamagent_client, mcp_auth  # noqa: E401
    return server, oauth, dreamagent_client, mcp_auth


@pytest.fixture(scope="session")
def live(tmp_path_factory):
    """The server on http://127.0.0.1:<random port>, started like run-mcp.sh
    does — and its address as OAuth issuer and resource (as in production,
    where mcp.dreamagent.cloud hosts both the endpoint and its auth server).
    Returns the base URL."""
    d = tmp_path_factory.mktemp("mcp-oauth")
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    base = f"http://127.0.0.1:{port}"
    os.environ.update({
        "OAUTH_CLIENTS_FILE": str(d / "oauth_clients.json"),
        "OAUTH_GRANTS_FILE": str(d / "oauth_grants.json"),
        "OAUTH_SECRET_FILE": str(d / "oauth_secret.key"),
        "OAUTH_BASE_URL": base,
        # nothing in a test may reach the real API: this port answers nothing,
        # and the fakes below replace the calls anyway
        "DREAMAGENT_API_URL": "http://127.0.0.1:9",
    })
    # hosted mode, default redirect allow-list
    for name in ("DREAMAGENT_EMAIL", "DREAMAGENT_PASSWORD", "TRUSTED_OAUTH_REDIRECTS"):
        os.environ.pop(name, None)
    global STATE_DIR
    STATE_DIR = d

    server = _mods()[0]
    failure = []

    def run():
        try:
            asyncio.run(server.mcp.run_http_async(
                show_banner=False, host="127.0.0.1", port=port,
                middleware=server._http_middleware()))
        except BaseException as e:  # noqa: BLE001 - surfaced through the fixture
            failure.append(e)

    threading.Thread(target=run, daemon=True).start()
    deadline = time.time() + 30
    while time.time() < deadline:
        if failure:
            raise RuntimeError(f"server thread died: {failure[0]!r}")
        try:
            if httpx.get(base + "/health", timeout=2).status_code == 200:
                return base
        except httpx.HTTPError:
            time.sleep(0.1)
    raise RuntimeError("server did not come up in 30 s" + (f": {failure[0]!r}" if failure else ""))


@pytest.fixture(scope="session")
def state_dir(live):
    """Where the server under test keeps its clients, connections and secret."""
    return STATE_DIR


class Fakes:
    def __init__(self):
        self.revoked = set()          # connection keys the platform has revoked
        self.probe_status = 200       # what GET /api/keys answers for any other key
        self.probe_unreachable = False
        self.revoke_calls = []        # (key head, key id) the server asked to revoke
        self.key_names = []           # client names passed when a connection key is made
        self.keys_made = 0
        self.seen_tokens = []         # credentials the tools used against the API
        self.created_labels = []      # labels of sessions the tools created
        self.offset = 0.0             # fake clock: now = time.time() + offset


@pytest.fixture(autouse=True)
def fakes(monkeypatch, live):
    """Fresh OAuth state, a controllable clock, and a DreamAgent API that is
    three async functions instead of HTTP. Autouse: no test can ever talk to
    the real platform."""
    server, oauth, dc, mcp_auth = _mods()
    f = Fakes()

    async def login(email, password):
        return {"token": "dreamagent-session-token", "user": {"id": 42, "email": email}}

    async def create_key(session_token, client_name=""):
        f.keys_made += 1
        f.key_names.append(client_name)
        return {"id": KEY_ID + f.keys_made, "key": f"{API_KEY}{f.keys_made}"}

    async def revoke_key(api_key, key_id):
        f.revoke_calls.append((api_key[:6], key_id))

    async def probe_key(api_key):
        if f.probe_unreachable:
            return None
        return 401 if api_key in f.revoked else f.probe_status

    monkeypatch.setattr(oauth, "_dreamagent_login", login)
    monkeypatch.setattr(oauth, "_create_api_key", create_key)
    monkeypatch.setattr(oauth, "_revoke_key", revoke_key)
    monkeypatch.setattr(oauth, "_probe_key", probe_key)
    monkeypatch.setattr(oauth, "_now", lambda: time.time() + f.offset)

    class FakeClient:
        def list_projects(self, status_filter=None):
            f.seen_tokens.append(dc.get_request_token())
            # type_id 7 is a slug-keyed type: its name has to be looked up
            return [{"id": 1, "name": "demo-site", "type_id": 7,
                     "status": "ready", "domain": "demo.example"}]

        def _request(self, method, path, timeout=None):
            class Reply:
                status_code = 200

                def json(self):
                    return [{"id": 7, "type": "agent"}, {"id": 9, "type": "mcpserver"}]
            return Reply()

        def get_plan_slug(self):
            return "pro"

        def create_session(self, project_id, label=dc.MCP_SESSION_LABEL):
            f.created_labels.append(label)
            return {"id": 5, "session_key": "sess-5", "label": label}

    monkeypatch.setattr(server, "client", lambda: FakeClient())

    for name in ("clients", "codes", "grants", "login_attempts", "register_attempts"):
        monkeypatch.setattr(oauth.STORE, name, {})
    monkeypatch.setattr(oauth, "_KEY_LIVENESS", {})
    return f
