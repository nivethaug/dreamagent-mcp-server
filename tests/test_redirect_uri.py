"""Redirect-URI validation: https on allowed hosts, http only on loopback
(localhost, 127.0.0.1 and IPv6 [::1] — RFC 8252 §7.3), loopback ports free."""
import pytest

from conftest import _mods


@pytest.fixture(scope="module")
def oauth(live):
    return _mods()[1]


@pytest.mark.parametrize("uri", [
    "https://claude.ai/api/mcp/auth_callback",
    "http://localhost:53412/callback",
    "http://127.0.0.1:53412/callback",
    "http://[::1]:53412/callback",
])
def test_accepted(oauth, uri):
    assert oauth._valid_redirect_uri(uri)


@pytest.mark.parametrize("uri", [
    "http://claude.ai/callback",                 # http off loopback
    "http://localhost.evil.example/callback",
    "http://[::2]:5000/callback",
    "http://[::1]:5000/callback#frag",
    "http://user@[::1]:5000/callback",
    "https://evil.example/callback",
])
def test_rejected(oauth, uri):
    assert not oauth._valid_redirect_uri(uri)


def test_ipv6_loopback_port_may_change(oauth):
    assert oauth._redirect_allowed("http://[::1]:5000/callback",
                                   "http://[::1]:6000/callback")
    assert not oauth._redirect_allowed("http://[::1]:5000/callback",
                                       "http://localhost:6000/callback")
    assert not oauth._redirect_allowed("http://[::1]:5000/callback",
                                       "http://[::1]:6000/other")
