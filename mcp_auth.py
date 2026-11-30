"""
DreamAgent MCP — transport authentication for the MCP endpoint.

Every /mcp request must carry a credential. One without it gets HTTP 401 with

    WWW-Authenticate: Bearer resource_metadata="<…>/.well-known/oauth-protected-resource/mcp"

which is the only thing that makes Claude (and other MCP clients) start the
OAuth sign-in. Until 2026-11-28 unauthenticated requests reached FastMCP and
got a 200: initialize and tools/list worked with no account, so no client ever
asked anyone to log in, and a tool call then failed with "No DreamAgent
account connected" wrapped in a 200 — which no client treats as "sign in".
(Anthropic: "a tool handler can't produce that response — the 401 must come
from the HTTP layer". The same 401 format is what FastMCP's own auth emits;
a 200 that merely carries the header is ignored by clients.)

Accepted credentials, in priority order:
  1. Authorization: Bearer <OAuth access token> — a short-lived JWT issued by
     this server's /token endpoint. It is verified here (signature, issuer,
     audience, expiry) and exchanged for the connection's DreamAgent API key,
     which is what the DreamAgent API and every tool then see.
  2. Authorization: Bearer da_... — a DreamAgent API key (API clients, and
     access tokens issued before 2026-11-28, which were the key itself).
  3. ?key=da_... — for connector settings that cannot send headers.
A DreamAgent API key the platform has revoked gets the same 401, so the client
asks the user to sign in again instead of failing every tool call.
"""

import json
import logging
from urllib.parse import parse_qs

logger = logging.getLogger("dreamagent.mcp.transport_auth")

_REQUIRED = ("Authentication required: connect your DreamAgent account (the "
             "client's OAuth sign-in) or send a DreamAgent API key as "
             "'Authorization: Bearer'.")


class InvalidToken(Exception):
    """The presented access token cannot be used (bad signature, expired, revoked)."""


class McpTransportAuth:
    """ASGI middleware: requests to the MCP endpoint must carry a valid credential.

    oauth.py supplies the two callbacks:
      exchange(token) -> api_key | None
          An access token is turned into the connection's DreamAgent API key;
          None for anything that is not one of our access tokens (it is then
          treated as an API key and checked as such). Raises InvalidToken for
          an access token that must be refused.
      key_alive(api_key) -> bool
          False only when the DreamAgent platform says the key is revoked.
    """

    def __init__(self, app, *, path: str, resource_url: str, metadata_url: str,
                 exchange, key_alive):
        self.app = app
        self.path = "/" + path.strip("/")
        self.resource_url = resource_url
        self.metadata_url = metadata_url
        self.exchange = exchange
        self.key_alive = key_alive

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope.get("method") == "OPTIONS"
                or scope.get("path", "").rstrip("/") != self.path):
            # preflight requests, and every non-MCP route (discovery docs,
            # /register, /authorize, /token, /health) — those are public by design
            await self.app(scope, receive, send)
            return

        token = _bearer(scope)
        if token is None:
            token = _query_key(scope)
        if not token:
            await self._unauthorized(send, None)
            return

        try:
            api_key = await self.exchange(token)
            if api_key is None:
                api_key = token            # not an access token: an API key as-is
            elif api_key != token:
                _swap_bearer(scope, api_key)
            if not await self.key_alive(api_key):
                await self._unauthorized(
                    send, "The credential is not valid or was revoked. Sign in again.")
                return
        except InvalidToken as e:
            await self._unauthorized(send, str(e) or "The access token is invalid.")
            return
        except Exception:
            # The auth plumbing itself failed (store I/O, …). Never lock
            # everyone out on that: pass the request through — the DreamAgent
            # API still checks the credential on every tool call.
            logger.exception("transport auth: could not verify the credential; "
                             "letting the request through")
        await self.app(scope, receive, send)

    async def _unauthorized(self, send, description) -> None:
        """401 + WWW-Authenticate (RFC 6750 §3, RFC 9728).

        The `error` attribute is added only when credentials were presented and
        refused; for a request without any it is omitted, which is what tells a
        client "start the OAuth flow" rather than "your token is bad".
        """
        if description:
            description = " ".join(description.split())[:200].replace('"', "'")
            challenge = (f'Bearer error="invalid_token", error_description="{description}", '
                         f'resource_metadata="{self.metadata_url}", scope="dreamagent"')
        else:
            description = _REQUIRED
            challenge = f'Bearer resource_metadata="{self.metadata_url}", scope="dreamagent"'
        body = json.dumps({"error": "invalid_token", "error_description": description}).encode()
        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"cache-control", b"no-store"),
                (b"www-authenticate", challenge.encode("latin-1", "replace")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


def _bearer(scope) -> str | None:
    for name, value in scope.get("headers", []):
        if name.lower() == b"authorization":
            parts = value.decode("latin-1").split()
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1]:
                return parts[1]
            return None
    return None


def _query_key(scope) -> str | None:
    """?key=<api key> — for connectors whose settings cannot send headers."""
    try:
        values = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("key")
    except Exception:
        return None
    return values[0].strip() if values and values[0].strip() else None


def _swap_bearer(scope, api_key: str) -> None:
    """Replace the Authorization header with the connection's API key, so the
    tools (and the DreamAgent API) see what they have always seen."""
    headers = [(n, v) for n, v in scope.get("headers", []) if n.lower() != b"authorization"]
    headers.append((b"authorization", f"Bearer {api_key}".encode("latin-1")))
    scope["headers"] = headers
