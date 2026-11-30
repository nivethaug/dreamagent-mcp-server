"""Transport auth for /mcp and the token lifecycle behind it.

Covers the auth findings of the 2026-11-28 directory review: an unauthenticated
/mcp request must get 401 + WWW-Authenticate (the only thing that starts an
MCP client's sign-in), and OAuth tokens must expire and refresh instead of
being the user's permanent API key.

The server runs over real HTTP (see conftest.live); the DreamAgent API is
replaced by three async functions, so nothing leaves the machine.
"""
import base64
import hashlib
import json
import os
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest

from conftest import API_KEY, KEY_ID, _mods

REDIRECT = "https://claude.ai/api/mcp/auth_callback"
def metadata(live):
    """The resource-metadata URL the 401 challenge points clients to."""
    return f"{live}/.well-known/oauth-protected-resource/mcp"


ACCEPT = "application/json, text/event-stream"
BEARER_KEY = {"Authorization": f"Bearer {API_KEY}"}


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _claims(token: str) -> dict:
    return jwt.decode(token, options={"verify_signature": False})


class Client:
    """A minimal MCP client for the streamable-HTTP endpoint."""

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
                                     "clientInfo": {"name": "tests", "version": "1"}}, headers)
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


def _rpc(resp):
    """The JSON-RPC message of a streamable-HTTP response (JSON or SSE)."""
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


# ---- OAuth helpers -------------------------------------------------------

def register(client, name="Claude", auth="none"):
    """Register a client; auth="none" -> public (PKCE only, no secret),
    auth="client_secret_post" -> confidential (secret issued, required)."""
    r = client.http.post("/register", json={"redirect_uris": [REDIRECT], "client_name": name,
                                            "token_endpoint_auth_method": auth})
    assert r.status_code == 201, r.text
    return r.json()


def authorize(client, oauth_client):
    """Sign-in + consent, as a browser and the client would do it. Returns the
    /token form for the code."""
    verifier = "test-verifier-" + "x" * 43
    query = {"client_id": oauth_client["client_id"], "redirect_uri": REDIRECT,
             "response_type": "code", "state": "st-1",
             "code_challenge": _b64url(hashlib.sha256(verifier.encode()).digest()),
             "code_challenge_method": "S256"}
    page = client.http.get("/authorize", params=query)
    assert page.status_code == 200, page.text[:300]
    r = client.http.post("/authorize", data={**query, "email": "user@example.com",
                                             "password": "secret"}, follow_redirects=False)
    assert r.status_code == 302, r.text[:300]
    location = r.headers["location"]
    assert location.startswith(REDIRECT + "?") and "state=st-1" in location
    code = parse_qs(urlsplit(location).query)["code"][0]
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": REDIRECT,
            "client_id": oauth_client["client_id"], "code_verifier": verifier}
    if oauth_client.get("client_secret"):
        form["client_secret"] = oauth_client["client_secret"]
    return form


def exchange(client, form):
    r = client.http.post("/token", data=form)
    assert r.status_code == 200, r.text
    return r.json(), r


def refresh(client, oauth_client, refresh_token):
    data = {"grant_type": "refresh_token", "refresh_token": refresh_token,
            "client_id": oauth_client["client_id"]}
    if oauth_client.get("client_secret"):
        data["client_secret"] = oauth_client["client_secret"]
    return client.http.post("/token", data=data)


def connect(live):
    """Register, sign in, exchange the code: a connected client with tokens."""
    client = Client(live)
    oauth_client = register(client)
    tokens, _ = exchange(client, authorize(client, oauth_client))
    return client, oauth_client, tokens


def bearer(tokens):
    return {"Authorization": f"Bearer {tokens['access_token']}"}


# ===========================================================================
# The blocker: unauthenticated /mcp requests
# ===========================================================================

def test_initialize_without_a_credential_gets_401_with_resource_metadata(live):
    client = Client(live)
    r, sid = client.initialize()
    assert r.status_code == 401
    assert sid is None, "no session may be created for an anonymous request"
    assert r.headers["www-authenticate"] == (
        f'Bearer resource_metadata="{metadata(live)}", scope="dreamagent"')
    assert r.headers["cache-control"] == "no-store"
    assert json.loads(r.text)["error"] == "invalid_token"
    # tools/list and tools/call are protected the same way
    assert client.post("tools/list").status_code == 401
    assert client.call("dreamagent_list_projects").status_code == 401


def test_get_and_delete_without_a_credential_get_401(live):
    client = Client(live)
    for response in (client.http.get("/mcp", headers={"Accept": ACCEPT}),
                     client.http.request("DELETE", "/mcp", headers={"Mcp-Session-Id": "x"})):
        assert response.status_code == 401
        assert f'resource_metadata="{metadata(live)}"' in response.headers["www-authenticate"]


def test_preflight_and_public_routes_stay_open(live, fakes):
    client = Client(live)
    assert client.http.options("/mcp", headers={"Origin": "https://chatgpt.com",
                                                "Access-Control-Request-Method": "POST"}).status_code != 401
    assert client.http.get("/health").status_code == 200
    for path in ("/.well-known/oauth-authorization-server",
                 "/.well-known/oauth-authorization-server/mcp",
                 "/.well-known/oauth-protected-resource",
                 "/.well-known/oauth-protected-resource/mcp"):
        assert client.http.get(path).status_code == 200
    assert client.http.post("/token", data={"grant_type": "authorization_code"}).status_code == 401
    assert register(client)["client_id"]


def test_api_key_in_the_header_passes_and_reaches_the_tool(live, fakes):
    client = Client(live)
    r, sid = client.initialize(BEARER_KEY)
    assert r.status_code == 200
    listing = _rpc(client.post("tools/list", headers={**BEARER_KEY, "Mcp-Session-Id": sid}))
    assert any(t["name"] == "dreamagent_list_projects" for t in listing["result"]["tools"])
    assert "demo-site" in _tool_text(client.call("dreamagent_list_projects", headers=BEARER_KEY, sid=sid))
    assert fakes.seen_tokens == [API_KEY], "the tool used the key exactly as presented"


def test_api_key_in_the_query_string_passes(live, fakes):
    r = Client(live).http.post("/mcp?key=" + API_KEY, headers={"Accept": ACCEPT, "Content-Type": "application/json"},
                               json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                     "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                                "clientInfo": {"name": "tests", "version": "1"}}})
    assert r.status_code == 200


def test_a_revoked_api_key_gets_401(live, fakes):
    fakes.revoked.add(API_KEY)
    r, _ = Client(live).initialize(BEARER_KEY)
    assert r.status_code == 401
    assert 'error="invalid_token"' in r.headers["www-authenticate"]
    assert f'resource_metadata="{metadata(live)}"' in r.headers["www-authenticate"]


def test_when_the_platform_cannot_be_asked_the_key_is_assumed_valid(live, fakes):
    fakes.probe_unreachable = True
    fakes.revoked.add(API_KEY)
    assert Client(live).initialize(BEARER_KEY)[0].status_code == 200


def test_a_bearer_that_is_not_an_api_key_is_left_to_the_platform(live, fakes):
    r, _ = Client(live).initialize({"Authorization": "Bearer some-opaque-session-token"})
    assert r.status_code == 200


def test_a_wrong_bearer_scheme_counts_as_missing(live):
    r = Client(live).http.post("/mcp", headers={"Accept": ACCEPT, "Authorization": "Basic abc"},
                               json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Bearer resource_metadata=")


def test_a_garbage_bearer_never_breaks_the_endpoint(live):
    # neither an access token nor an API key: refused, never a 500
    assert Client(live).initialize({"Authorization": "Bearer é.é.é".encode("latin-1")})[0].status_code == 401


def test_client_credentials_may_come_as_http_basic(live):
    client = Client(live)
    oauth_client = register(client, auth="client_secret_post")
    body = {k: v for k, v in authorize(client, oauth_client).items()
            if k not in ("client_id", "client_secret")}
    r = client.http.post("/token", data=body,
                         auth=httpx.BasicAuth(oauth_client["client_id"], oauth_client["client_secret"]))
    assert r.status_code == 200 and "access_token" in r.json()
    r = client.http.post("/token", data={"grant_type": "refresh_token", "refresh_token": "x"},
                         auth=httpx.BasicAuth(oauth_client["client_id"], "not-the-secret"))
    assert r.status_code == 401 and r.json()["error"] == "invalid_client"
    # both methods in one request: the body wins, Basic is ignored. A
    # confidential client presenting no secret in the body is refused (401);
    # a PUBLIC client lands on the normal unknown-token path (400).
    r = client.http.post("/token", data={"grant_type": "refresh_token", "refresh_token": "x",
                                         "client_id": oauth_client["client_id"]},
                         auth=httpx.BasicAuth(oauth_client["client_id"], "not-the-secret"))
    assert r.status_code == 401 and r.json()["error"] == "invalid_client",         "confidential client, no secret in the body"
    public_client = register(client, auth="none")
    r = client.http.post("/token", data={"grant_type": "refresh_token", "refresh_token": "x",
                                         "client_id": public_client["client_id"]},
                         auth=httpx.BasicAuth(public_client["client_id"], "not-the-secret"))
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant",         "public client, Basic ignored -> unknown token"


# ===========================================================================
# The OAuth code flow: short-lived access token + refresh token
# ===========================================================================

def test_the_code_grant_issues_a_one_hour_token_and_a_refresh_token(live, fakes):
    client = Client(live)
    oauth_client = register(client, name="Claude")
    tokens, response = exchange(client, authorize(client, oauth_client))
    assert response.headers["cache-control"] == "no-store"
    assert tokens["token_type"] == "Bearer" and tokens["scope"] == "dreamagent"
    assert tokens["expires_in"] == 3600
    assert tokens["refresh_token"].startswith("dar_")
    claims = _claims(tokens["access_token"])
    assert claims["aud"] == f"{live}/mcp" and claims["iss"] == live
    assert claims["sub"] == "42" and claims["client_id"] == oauth_client["client_id"]
    assert claims["exp"] - claims["iat"] == 3600
    # the client never sees the connection's API key
    assert API_KEY[:20] not in json.dumps(tokens)


def test_the_access_token_is_exchanged_for_the_connection_key(live, fakes):
    client, _, tokens = connect(live)
    r, sid = client.initialize(bearer(tokens))
    assert r.status_code == 200
    assert "demo-site" in _tool_text(client.call("dreamagent_list_projects", headers=bearer(tokens), sid=sid))
    assert fakes.seen_tokens == [f"{API_KEY}1"], "the tools act with the connection key, not the JWT"


def test_the_connection_key_is_named_after_the_client(live, fakes):
    connect(live)
    assert fakes.key_names == ["Claude"]


def test_an_expired_access_token_gets_401(live, fakes):
    fakes.offset = -7200                       # issued "two hours ago"
    client, _, tokens = connect(live)
    fakes.offset = 0
    r = client.initialize(bearer(tokens))[0]
    assert r.status_code == 401
    assert "expired" in r.headers["www-authenticate"]


def test_a_tampered_access_token_gets_401(live):
    client, _, tokens = connect(live)
    head, payload, signature = tokens["access_token"].split(".")
    forged = f"{head}.{payload}." + ("A" if signature[0] != "A" else "B") + signature[1:]
    assert client.initialize({"Authorization": f"Bearer {forged}"})[0].status_code == 401


def test_an_access_token_for_another_audience_is_refused(live):
    oauth = _mods()[1]
    client, oauth_client, tokens = connect(live)
    claims = dict(_claims(tokens["access_token"]), aud=f"{live}/something-else")
    elsewhere = jwt.encode({k: v for k, v in claims.items()}, oauth._SIGN_KEY,
                           algorithm="HS256", headers={"kid": "dreamagent-mcp"})
    assert client.initialize({"Authorization": f"Bearer {elsewhere}"})[0].status_code == 401


def test_revoking_the_connection_key_ends_the_connection(live, fakes):
    client, oauth_client, tokens = connect(live)
    fakes.revoked.add(f"{API_KEY}1")           # the user revoked it in the dashboard
    r = client.initialize(bearer(tokens))[0]
    assert r.status_code == 401 and 'error="invalid_token"' in r.headers["www-authenticate"]
    assert refresh(client, oauth_client, tokens["refresh_token"]).status_code == 400


def test_authorize_page_names_the_client_and_error_pages_name_none(live):
    client = Client(live)
    page = client.http.get("/authorize").text
    assert "Connect your DreamAgent account" in page and "ChatGPT" not in page
    oauth_client = register(client, name="Claude")
    query = {"client_id": oauth_client["client_id"], "redirect_uri": REDIRECT, "response_type": "code",
             "code_challenge": "x" * 43, "code_challenge_method": "S256"}
    assert "Connect your account to <b>Claude</b>" in client.http.get("/authorize", params=query).text


def test_a_code_that_is_never_redeemed_takes_its_key_with_it(live, fakes):
    oauth = _mods()[1]
    client = Client(live)
    form = authorize(client, register(client))
    fakes.offset = 121
    r = client.http.post("/token", data=form)
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant"
    assert fakes.revoke_calls == [(API_KEY[:6], KEY_ID + 1)]
    assert oauth.STORE.grants == {}


def test_the_wrong_pkce_verifier_burns_the_code_and_its_key(live, fakes):
    client = Client(live)
    form = authorize(client, register(client))
    form["code_verifier"] = "wrong-verifier-" + "y" * 45
    assert client.http.post("/token", data=form).json()["error"] == "invalid_grant"
    assert len(fakes.revoke_calls) == 1


# ===========================================================================
# Refresh: rotation, racing refreshes, reuse detection, expiry
# ===========================================================================

def test_refresh_rotates_the_token_and_an_old_one_revokes_the_connection(live, fakes):
    oauth = _mods()[1]
    client, oauth_client, tokens = connect(live)
    first = refresh(client, oauth_client, tokens["refresh_token"])
    assert first.status_code == 200, first.text
    rotated = first.json()
    assert rotated["refresh_token"] != tokens["refresh_token"]
    assert rotated["expires_in"] == 3600
    # the already-rotated token, outside the grace window: it is in use
    # somewhere else -> the whole connection goes, key included
    fakes.offset = 31
    assert refresh(client, oauth_client, tokens["refresh_token"]).json()["error"] == "invalid_grant"
    assert oauth.STORE.grants == {}
    assert fakes.revoke_calls == [(API_KEY[:6], KEY_ID + 1)]
    # …and nothing of that connection works any more
    assert refresh(client, oauth_client, rotated["refresh_token"]).json()["error"] == "invalid_grant"
    assert client.initialize({"Authorization": f"Bearer {rotated['access_token']}"})[0].status_code == 401


def test_two_refreshes_racing_on_one_token_both_succeed(live, fakes):
    client, oauth_client, tokens = connect(live)
    first = refresh(client, oauth_client, tokens["refresh_token"]).json()
    second = refresh(client, oauth_client, tokens["refresh_token"])
    assert second.status_code == 200
    assert second.json()["refresh_token"] == first["refresh_token"]
    # …and the connection is still alive afterwards
    fakes.offset = 7200
    assert refresh(client, oauth_client, first["refresh_token"]).status_code == 200


def test_refresh_is_bound_to_the_client_it_was_issued_to(live):
    client, _, tokens = connect(live)
    other = register(client, name="Someone else")
    assert refresh(client, other, tokens["refresh_token"]).json()["error"] == "invalid_grant"


def test_an_expired_refresh_token_is_invalid_grant(live, fakes):
    client, oauth_client, tokens = connect(live)
    fakes.offset = 31 * 24 * 3600          # unused for 31 days
    assert refresh(client, oauth_client, tokens["refresh_token"]).json()["error"] == "invalid_grant"
    assert _mods()[1].STORE.grants == {}
    assert fakes.revoke_calls == [(API_KEY[:6], KEY_ID + 1)], "the connection key is revoked with it"


def test_a_connection_ends_180_days_after_sign_in_even_when_kept_alive(live, fakes):
    client, oauth_client, tokens = connect(live)
    # used every 29 days: the sliding 30-day window never closes …
    for day in range(29, 175, 29):
        fakes.offset = day * 24 * 3600
        r = refresh(client, oauth_client, tokens["refresh_token"])
        assert r.status_code == 200, f"day {day}: {r.text}"
        tokens = r.json()
    # … but the connection still ends at day 180
    fakes.offset = 203 * 24 * 3600
    assert refresh(client, oauth_client, tokens["refresh_token"]).json()["error"] == "invalid_grant"


def test_an_unknown_refresh_token_is_invalid_grant(live):
    client = Client(live)
    oauth_client = register(client)
    r = refresh(client, oauth_client, "dar_dg-doesnotexist_" + "z" * 43)
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant"


def test_the_token_endpoint_rejects_bad_requests(live):
    client = Client(live)
    oauth_client = register(client)
    assert client.http.post("/token", data={"grant_type": "password", "username": "x"}).json()[
        "error"] == "unsupported_grant_type"
    assert client.http.post("/token", data={"grant_type": "refresh_token", "refresh_token": "x",
                                            "client_id": "da-mcp-unknown"}).status_code == 401
    r = client.http.post("/token", data={"grant_type": "refresh_token", "refresh_token": "x",
                                         "client_id": oauth_client["client_id"],
                                         "client_secret": "wrong-secret"})
    assert r.status_code == 401 and r.json()["error"] == "invalid_client"


def test_discovery_advertises_the_refresh_grant_and_the_header_method(live):
    http = Client(live).http
    auth_server = http.get("/.well-known/oauth-authorization-server").json()
    assert auth_server["grant_types_supported"] == ["authorization_code", "refresh_token"]
    assert auth_server["issuer"] == live
    for path in ("/.well-known/oauth-protected-resource",
                 "/.well-known/oauth-protected-resource/mcp"):
        resource = http.get(path).json()
        assert resource["resource"] == f"{live}/mcp"
        assert resource["authorization_servers"] == [live]
        assert resource["bearer_methods_supported"] == ["header"]
    registered = Client(live).http.post("/register", json={
        "redirect_uris": [REDIRECT], "client_name": "x", "token_endpoint_auth_method": "none"}).json()
    assert registered["grant_types"] == ["authorization_code", "refresh_token"]


# ===========================================================================
# What is on disk
# ===========================================================================

def test_the_connection_key_is_encrypted_at_rest_and_tokens_survive_a_restart(live, fakes, state_dir):
    oauth = _mods()[1]
    connect(live)
    raw = (state_dir / "oauth_grants.json").read_text(encoding="utf-8")
    assert f"{API_KEY}1" not in raw and "key_ct" in raw
    assert "dar_" not in raw, "no refresh-token material is stored"
    secret_file = state_dir / "oauth_secret.key"
    assert oauth._load_or_create_secret() == oauth.SECRET, "the secret is read back, not recreated"
    if os.name != "nt":                     # POSIX file modes
        for path in (state_dir / "oauth_grants.json", secret_file):
            assert oct(path.stat().st_mode & 0o777) == "0o600", path
    grant = next(iter(oauth.STORE.grants.values()))
    assert oauth._decrypt_key(next(iter(oauth.STORE.grants)), grant["key_ct"]) == f"{API_KEY}1"


# ===========================================================================
# Wording
# ===========================================================================

def test_new_sessions_are_labelled_mcp_not_chatgpt(live, fakes):
    client, _, tokens = connect(live)
    _, sid = client.initialize(bearer(tokens))
    assert 'Session #5 "MCP" created' in _tool_text(client.call(
        "dreamagent_create_session", {"project_id": 1}, headers=bearer(tokens), sid=sid))
    assert fakes.created_labels == ["MCP"]


def test_existing_chatgpt_sessions_are_still_reused():
    dc = _mods()[2]
    api = dc.DreamAgentClient.__new__(dc.DreamAgentClient)
    sessions = [{"id": 7, "label": "ChatGPT", "archived": False, "session_key": "k7"},
                {"id": 8, "label": "My dashboard chat", "archived": False, "session_key": "k8"}]
    api.list_sessions = lambda project_id: list(sessions)
    api.create_session = lambda project_id, label=dc.MCP_SESSION_LABEL: {"label": label, "session_key": "new"}
    sessions.insert(0, {"id": 9, "label": "MCP", "archived": False, "session_key": "k9"})
    assert api.ensure_mcp_session(1)["session_key"] == "k9"
    sessions.pop(0)
    assert api.ensure_mcp_session(1)["session_key"] == "k7", "a pre-2026-11-28 session is still ours"
    sessions.pop(0)
    created = api.ensure_mcp_session(1)
    assert created == {"label": "MCP", "session_key": "new"}, "never the user's own dashboard session"


def test_the_no_account_error_does_not_name_a_client():
    server, _, dc, _ = _mods()
    dc.set_request_token(None)
    try:
        server._err(server.AuthError("no token"))
    except server.ToolError as e:
        message = str(e)
    assert "ChatGPT" not in message and "https://dreamagent.cloud/help" in message


def test_local_mode_needs_no_transport_auth(monkeypatch):
    server = _mods()[0]
    assert len(server._http_middleware()) == 1
    monkeypatch.setenv("DREAMAGENT_EMAIL", "me@example.com")
    monkeypatch.setenv("DREAMAGENT_PASSWORD", "secret")
    assert server._http_middleware() == []


# ===========================================================================
# The official MCP client library, end to end
# ===========================================================================

def _official_client(live, monkeypatch, browser):
    """The MCP client library's own OAuth provider, with "the browser" faked:
    the sign-in page is served by the same app, the redirect is handed back
    straight away."""
    from fastmcp import Client
    from fastmcp.client.auth.oauth import OAuthClientProvider
    from mcp.shared.auth import OAuthClientMetadata
    from pydantic import AnyUrl

    class Storage:
        def __init__(self):
            self.client_info = None
            self.tokens = None

        async def get_client_info(self):
            return self.client_info

        async def set_client_info(self, info):
            self.client_info = info

        async def get_tokens(self):
            return self.tokens

        async def set_tokens(self, tokens):
            self.tokens = tokens

    storage = Storage()

    async def redirect_handler(authorization_url):
        browser["signins"] = browser.get("signins", 0) + 1
        parts = urlsplit(authorization_url)
        query = {k: v[0] for k, v in parse_qs(parts.query).items()}
        r = httpx.post(live + parts.path, data={**query, "email": "user@example.com",
                                                "password": "secret"}, follow_redirects=False)
        assert r.status_code == 302, r.text[:200]
        browser["redirect_back"] = r.headers["location"]

    async def callback_handler():
        assert browser["redirect_back"].startswith("http://127.0.0.1:8765/callback?")
        query = {k: v[0] for k, v in parse_qs(urlsplit(browser["redirect_back"]).query).items()}
        return query["code"], query.get("state")

    provider = OAuthClientProvider(
        server_url=f"{live}/mcp",
        client_metadata=OAuthClientMetadata(
            redirect_uris=[AnyUrl("http://127.0.0.1:8765/callback")],
            client_name="Claude (test)", token_endpoint_auth_method="none",
            grant_types=["authorization_code", "refresh_token"], response_types=["code"]),
        storage=storage, redirect_handler=redirect_handler, callback_handler=callback_handler)

    async def list_projects():
        async with Client(f"{live}/mcp", auth=provider) as client:
            names = [t.name for t in await client.list_tools()]
            return names, await client.call_tool("dreamagent_list_projects", {})

    return storage, list_projects


def test_the_official_mcp_client_library_connects_and_refreshes(live, fakes, monkeypatch):
    """The whole flow through the MCP client library's own OAuth code — the
    steps a Claude-type connector takes: 401 → resource metadata → auth-server
    metadata → dynamic registration → authorize → token → authenticated call.
    When the access token then expires, the library refreshes it by itself
    from expires_in: nobody is asked to sign in again."""
    import asyncio

    oauth = _mods()[1]
    monkeypatch.setattr(oauth, "ACCESS_TOKEN_TTL_SECONDS", 2)   # so that time really passes
    browser = {}
    storage, list_projects = _official_client(live, monkeypatch, browser)

    names, result = asyncio.run(list_projects())
    assert "dreamagent_list_projects" in names and "demo-site" in str(result)
    assert browser["signins"] == 1
    assert storage.tokens.expires_in == 2 and storage.tokens.refresh_token.startswith("dar_")
    assert fakes.seen_tokens == [f"{API_KEY}1"], "the library's token was exchanged for the connection key"
    first_refresh_token = storage.tokens.refresh_token

    time.sleep(3)
    names, result = asyncio.run(list_projects())
    assert "demo-site" in str(result)
    assert browser["signins"] == 1, "no second sign-in"
    assert storage.tokens.refresh_token != first_refresh_token, "the refresh token was rotated"
    assert fakes.key_names == ["Claude (test)"], "still the one connection"


def test_a_revoked_connection_makes_the_library_sign_in_again(live, fakes):
    """Unexpected 401 (the user revoked the connection in the dashboard): the
    library cannot refresh that away and signs in again — a new connection."""
    import asyncio

    browser = {}
    storage, list_projects = _official_client(live, None, browser)
    asyncio.run(list_projects())
    fakes.revoked.add(f"{API_KEY}1")
    fakes.offset = 61                      # past the server's one-minute "key is valid" cache

    names, result = asyncio.run(list_projects())
    assert "demo-site" in str(result)
    assert browser["signins"] == 2 and fakes.key_names == ["Claude (test)", "Claude (test)"]


def test_list_projects_names_slug_keyed_project_types(live, fakes):
    """Agent / git / MCP-server types have no fixed id: the tool looks the
    name up (it used to call a variable that did not exist and silently fell
    back to the bare id)."""
    client, _, tokens = connect(live)
    _, sid = client.initialize(bearer(tokens))
    assert '#1 [agent] "demo-site"' in _tool_text(client.call(
        "dreamagent_list_projects", headers=bearer(tokens), sid=sid))


# -- confidential vs public clients (directory-review note 2026-11-30) ------

def test_a_confidential_client_must_present_its_secret(live):
    """A client registered WITH a secret may not skip authentication at /token
    -- not for the code grant, not for the refresh grant."""
    client = Client(live)
    oauth_client = register(client, auth="client_secret_post")
    assert oauth_client.get("client_secret")
    form = authorize(client, oauth_client)
    without = {k: v for k, v in form.items() if k != "client_secret"}
    r = client.http.post("/token", data=without)
    assert r.status_code == 401 and r.json()["error"] == "invalid_client"
    tokens, _ = exchange(client, form)
    assert tokens["refresh_token"].startswith("dar_")
    r = client.http.post("/token", data={"grant_type": "refresh_token",
                                         "refresh_token": tokens["refresh_token"],
                                         "client_id": oauth_client["client_id"]})
    assert r.status_code == 401 and r.json()["error"] == "invalid_client"


def test_a_public_client_registers_without_a_secret_and_needs_none(live):
    """token_endpoint_auth_method="none" -> no secret issued, PKCE alone."""
    client = Client(live)
    oauth_client = register(client, auth="none")
    assert "client_secret" not in oauth_client
    assert oauth_client["token_endpoint_auth_method"] == "none"
    tokens, _ = exchange(client, authorize(client, oauth_client))
    assert tokens["refresh_token"].startswith("dar_")
    r = refresh(client, oauth_client, tokens["refresh_token"])
    assert r.status_code == 200, r.text
