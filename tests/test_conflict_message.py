"""A 409 shows the API's own reason; the generic hint is only a fallback."""
import httpx

from conftest import _mods

BUSY = "another creation/edit is already active"


def message(status, **body):
    client = _mods()[2].DreamAgentClient
    return str(client._friendly_error(httpx.Response(status, **body), "Creating project"))


def test_token_refusal_shows_only_the_real_reason():
    reason = "This bot is already used by your project 'Polls'."
    m = message(409, json={"detail": reason})
    assert reason in m and BUSY not in m


def test_busy_conflict_keeps_its_reason():
    assert "already in progress" in message(409, json={"detail": "A creation is already in progress"})


def test_conflict_without_reason_uses_the_hint():
    assert BUSY in message(409, text="")


def test_other_statuses_keep_their_hint():
    assert "billing" in message(402, json={"detail": "No credits"})
    assert "not your project" in message(403, json={"detail": "Forbidden"})
