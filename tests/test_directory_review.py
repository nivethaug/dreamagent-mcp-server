"""Directory-submission review (2026-11-30): limits sized for hosted clients,
no forged-token revocation, protected sign-in page, honest tool metadata."""
import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest

from conftest import _mods
from test_mcp_auth import Client, authorize, connect, refresh, register


def _request(headers=None):
    return SimpleNamespace(headers=headers or {}, client=SimpleNamespace(host="127.0.0.1"))


def test_the_client_ip_comes_from_the_proxy_not_the_caller():
    oauth = _mods()[1]
    assert oauth._client_ip(_request({"x-real-ip": "203.0.113.7",
                                      "x-forwarded-for": "1.1.1.1"})) == "203.0.113.7"
    assert oauth._client_ip(_request({"x-forwarded-for": "1.1.1.1, 203.0.113.7"})) == "203.0.113.7"
    assert oauth._client_ip(_request()) == "127.0.0.1"


def test_one_visitors_failed_logins_do_not_block_another():
    oauth = _mods()[1]
    for _ in range(oauth.LOGIN_RATE_LIMIT):
        oauth._record_failure("203.0.113.7")
    assert oauth._rate_limited("203.0.113.7")
    assert not oauth._rate_limited("203.0.113.8")


def test_a_shared_egress_address_can_register_many_clients(live):
    client = Client(live)
    for i in range(25):
        register(client, name=f"user {i}")


def _entry(age, **extra):
    return {"redirect_uris": [], "name": "x", "created": time.time() - age, **extra}


def test_a_full_registry_makes_room_and_keeps_what_is_in_use(live, monkeypatch):
    oauth = _mods()[1]
    monkeypatch.setattr(oauth, "OAUTH_MAX_CLIENTS", 5)
    old = oauth.GRANT_MAX_LIFETIME_SECONDS + 10
    oauth.STORE.clients.update({
        "legacy": {"redirect_uris": [], "name": "no flags"},
        "permanent-key": _entry(old, token_issued=True),         # before refresh tokens
        "connected": _entry(old, token_issued=True, grant_issued=True),
        "ended": _entry(old, token_issued=True, grant_issued=True),
        "abandoned": _entry(7200, token_issued=False),
    })
    oauth.STORE.grants["dg-x"] = {"client_id": "connected"}
    register(Client(live))                                        # 201, not 429
    assert {"legacy", "permanent-key", "connected"} <= set(oauth.STORE.clients)
    assert "ended" not in oauth.STORE.clients


def test_abandoned_registrations_cannot_lock_new_users_out(live, monkeypatch):
    oauth = _mods()[1]
    monkeypatch.setattr(oauth, "OAUTH_MAX_CLIENTS", 3)
    oauth.STORE.clients.update({f"spam{i}": _entry(4000 + i, token_issued=False) for i in range(3)})
    register(Client(live))
    assert "spam2" not in oauth.STORE.clients and "spam0" in oauth.STORE.clients


def test_a_registry_full_of_live_connections_still_answers_429(live, monkeypatch):
    oauth = _mods()[1]
    monkeypatch.setattr(oauth, "OAUTH_MAX_CLIENTS", 1)
    oauth.STORE.clients["c"] = _entry(10, token_issued=True, grant_issued=True)
    r = httpx.post(live + "/register", json={
        "redirect_uris": ["https://claude.ai/api/mcp/auth_callback"]})
    assert r.status_code == 429


def test_a_forged_refresh_token_does_not_end_the_connection(live, fakes):
    oauth = _mods()[1]
    client, oauth_client, tokens = connect(live)
    grant_id = next(iter(oauth.STORE.grants))
    r = refresh(client, oauth_client, f"dar_{grant_id}_forged")
    assert r.json()["error"] == "invalid_grant"
    assert grant_id in oauth.STORE.grants and fakes.revoke_calls == []
    assert refresh(client, oauth_client, tokens["refresh_token"]).status_code == 200


def test_a_token_from_two_rotations_ago_still_counts_as_reuse(live, fakes):
    oauth = _mods()[1]
    client, oauth_client, tokens = connect(live)
    second = refresh(client, oauth_client, tokens["refresh_token"]).json()
    assert refresh(client, oauth_client, second["refresh_token"]).status_code == 200
    refresh(client, oauth_client, tokens["refresh_token"])
    assert oauth.STORE.grants == {}


def test_an_unknown_bearer_gets_401(live, fakes):
    fakes.revoked.add("garbage")
    r, _ = Client(live).initialize({"Authorization": "Bearer garbage"})
    assert r.status_code == 401 and "resource_metadata=" in r.headers["www-authenticate"]


def test_a_403_is_final_only_for_api_keys(fakes):
    oauth = _mods()[1]
    fakes.probe_status = 403
    assert asyncio.run(oauth.key_is_alive("opaque-session"))
    assert not asyncio.run(oauth.key_is_alive("da_" + "b" * 48))


def test_the_sign_in_page_cannot_be_framed_or_cached(live):
    r = httpx.get(live + "/authorize")
    assert r.status_code == 400
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["content-security-policy"] == "frame-ancestors 'none'"
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["content-type"].startswith("text/html")


def _tools():
    from fastmcp import Client as McpClient
    server = _mods()[0]

    async def run():
        async with McpClient(server.mcp) as c:
            return {t.name: t for t in await c.list_tools()}
    return asyncio.run(run())


def test_tool_metadata_is_complete_and_honest(live):
    tools = _tools()
    assert len(tools) == 25
    for name, t in tools.items():
        a, text = t.annotations, t.description or ""
        assert len(name) <= 64 and (t.title or a.title), name
        assert a.readOnlyHint is not None and a.destructiveHint is not None, name
        assert len(text) < 2000, name
        others = [o for o in tools if o != name and o in text]
        assert not others, f"{name} directs the model to {others}"
    publishes = {"edit_file", "write_file", "delete_file", "commit_push", "build_publish",
                 "design_mode", "chat"}
    for n in publishes:
        a = tools["dreamagent_" + n].annotations
        assert a.destructiveHint and a.openWorldHint and not a.readOnlyHint, n
    assert tools["dreamagent_release_project_lock"].annotations.destructiveHint
    assert tools["dreamagent_create_project"].annotations.openWorldHint


def test_the_instructions_match_which_tools_ask_for_confirmation(live):
    server = _mods()[0]
    assert "Write tools require confirm=true" not in server.mcp.instructions
    confirm = {n for n, t in _tools().items() if "confirm" in t.inputSchema["properties"]}
    assert confirm == {"dreamagent_" + n for n in (
        "create_project", "edit_file", "write_file", "delete_file", "commit_push",
        "build_publish", "design_mode")}


@pytest.mark.parametrize("error,says", [
    (httpx.ReadTimeout("x"), "too long"), (httpx.ConnectError("x"), "could not be reached"),
    (KeyError("secret-detail"), "could not read"), (RuntimeError("secret-detail"), "went wrong")])
def test_unexpected_errors_say_what_to_do_and_leak_nothing(live, error, says):
    text = str(_mods()[0]._unexpected(error, "List projects"))
    assert says in text and "reference" in text and "secret-detail" not in text


def test_edit_file_reports_the_plan_gate_as_is(live, fakes, monkeypatch):
    server = _mods()[0]
    monkeypatch.setattr(server, "_require_paid", lambda: server.FREE_PLAN_MSG)
    fn = getattr(server.dreamagent_edit_file, "fn", server.dreamagent_edit_file)
    with pytest.raises(server.ToolError) as e:
        fn(1, "a.txt", [{"find": "a", "replace": "b"}], confirm=True)
    assert str(e.value) == server.FREE_PLAN_MSG
