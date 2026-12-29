"""
DreamAgent MCP — OAuth 2.1 Authorization Server.

Lets ChatGPT / Claude / any listed MCP client use the standard "Connect" flow:

    Client ── DCR ───► POST /register            (client_id/secret)
    Client ──────────► GET  /authorize?...       (login + consent page)
    User logs in with DreamAgent email/password or Google
    Server ─creates──► DreamAgent API key (da_...) via POST /api/keys
    Server ─302───────► redirect_uri?code=...&state=...
    Client ──────────► POST /token (code + PKCE verifier)
    Server ──────────► {"access_token": "<1h JWT>", "expires_in": 3600,
                        "refresh_token": "<opaque, rotating>"}   (2026-11-28)

The connection (a "grant") keeps that API key server-side; each tool call is
made with it, so the DreamAgent API's ownership checks, plan limits and billing
apply exactly as in the dashboard, and revoking the key in the dashboard ends
the connection (the next request gets 401, the next refresh `invalid_grant`).

Before 2026-11-28 the access token WAS the user's permanent API key: no
expiry, no refresh token, and a permanent credential sitting in every client's
token store. Tokens issued that way keep working until revoked.

  access token   HS256 JWT, `aud` = the MCP resource, 1 hour (OAUTH_ACCESS_TOKEN_TTL)
  refresh token  30 days sliding (OAUTH_REFRESH_TOKEN_TTL), rotated on every
                 use; a rotated token presented again outside a 30 s grace
                 window is treated as theft and revokes the connection; the
                 connection also ends 180 days after the sign-in

Refresh tokens are not stored at all: they are derived (HMAC) from the server
secret and a per-connection generation counter. The connection's API key is
stored encrypted (AES-GCM) in oauth_grants.json (0600). The secret lives in
oauth_secret.key (0600, created on first start) — losing it invalidates every
issued token and users simply reconnect.

Endpoints (all on the same fastmcp HTTP app):
    GET  /.well-known/oauth-authorization-server[.json|/mcp]
    GET  /.well-known/oauth-protected-resource[/mcp]
    POST /register     — RFC 7591 dynamic client registration
    GET  /authorize    — login + consent page
    POST /authorize    — credential check → code → redirect
    POST /token        — authorization_code + PKCE (S256), refresh_token
"""

import base64
import hashlib
import hmac
import html
import json
import logging
import os
import secrets
import tempfile
import time
from typing import Optional
from urllib.parse import urlencode, quote, unquote_plus

import httpx
import jwt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from mcp_auth import InvalidToken

logger = logging.getLogger("dreamagent.mcp.oauth")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OAUTH_BASE_URL = os.getenv("OAUTH_BASE_URL", "https://mcp.dreamagent.cloud")  # issuer
DREAMAGENT_API = os.getenv("DREAMAGENT_API_URL", "https://api.dreamagent.cloud")
# Same Google OAuth client ID the backend uses for /auth/google (optional —
# when unset the authorize page shows email/password only).
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()

# Durable client registry — survives restarts so ChatGPT/Claude connectors
# don't have to re-register after every deploy. (Auth codes stay in-memory:
# they're single-use and expire in 120s anyway.)
CLIENTS_FILE = os.getenv(
    "OAUTH_CLIENTS_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "oauth_clients.json"),
)

# Connections ("grants") and the secret behind the tokens (see the module
# docstring). Both files are 0600 and live next to the client registry.
_BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))
GRANTS_FILE = os.getenv("OAUTH_GRANTS_FILE", os.path.join(_BASE_DIR, "oauth_grants.json"))
SECRET_FILE = os.getenv("OAUTH_SECRET_FILE", os.path.join(_BASE_DIR, "oauth_secret.key"))

# The MCP endpoint is the OAuth "resource" (RFC 9728 / RFC 8707): every access
# token is issued for exactly this URL and refused elsewhere.
RESOURCE_URL = f"{OAUTH_BASE_URL}/mcp"
RESOURCE_METADATA_URL = f"{OAUTH_BASE_URL}/.well-known/oauth-protected-resource/mcp"
SCOPE = "dreamagent"

ACCESS_TOKEN_TTL_SECONDS = int(os.getenv("OAUTH_ACCESS_TOKEN_TTL", "3600"))          # 1 hour
CLOCK_LEEWAY_SECONDS = 5        # tolerated clock skew when checking a token's time fields
REFRESH_TOKEN_TTL_SECONDS = int(os.getenv("OAUTH_REFRESH_TOKEN_TTL", str(30 * 24 * 3600)))  # 30 days, sliding
GRANT_MAX_LIFETIME_SECONDS = int(os.getenv("OAUTH_GRANT_MAX_LIFETIME", str(180 * 24 * 3600)))
REFRESH_REPLAY_GRACE_SECONDS = 30   # two refreshes racing on one token both succeed
KEY_LIVENESS_CACHE_SECONDS = 60     # "key still valid" answers from the DreamAgent API:
                                    # how long a revoked connection can still
                                    # get past the transport (its tool calls
                                    # fail at the API at once either way)
KEY_DEATH_CACHE_SECONDS = 30

# MCP gateways/directories that connect WITHOUT dynamic client registration
# and expect their callback to be pre-allowed. When /authorize arrives with
# an unknown client_id whose redirect_uri matches this set, a public client
# is auto-registered on the fly (PKCE still mandatory, so the flow stays
# safe). Extend via TRUSTED_OAUTH_REDIRECTS="uri1,uri2".
TRUSTED_REDIRECT_URIS = {
    "https://glama.ai/api/app/mcp/oauth/callback",
}
for _extra in os.getenv("TRUSTED_OAUTH_REDIRECTS", "").split(","):
    _extra = _extra.strip()
    if _extra:
        TRUSTED_REDIRECT_URIS.add(_extra)
# Hosts whose https redirect URIs dynamic client registration accepts
# (exact host or any subdomain). Extend via OAUTH_ALLOWED_REDIRECT_HOSTS.
# Google clients (Gemini / AI Studio MCP connectors) redirect through
# gstm.co deep links (2026-11-22: "Google redirect URL was rejected" fix).
_ALLOWED_REDIRECT_HOSTS = {
    h.strip().lower()
    for h in os.getenv(
        "OAUTH_ALLOWED_REDIRECT_HOSTS",
        "claude.ai,claude.com,chatgpt.com,platform.openai.com,glama.ai,"
        "gstm.co,ai.studio.google.com,gemini.google.com,"
        # Google registers SIX redirect URIs (prod/sandbox/test x /r//a/) on
        # oauth-redirect{,-sandbox,-test}.googleusercontent.com; the parent
        # domain is Google-exclusive, so one entry covers every variant
        # (2026-11-22 Gemini custom connected apps fix).
        "googleusercontent.com",
    ).split(",") if h.strip()
}
CODE_TTL_SECONDS = 120
# DCR abuse limits: total client cap, per-IP registration rate, and the
# age beyond which a client that never redeemed a token may be pruned
# when the cap is reached.
# Hosted clients (Claude, ChatGPT) register from a handful of shared egress
# addresses, one registration per connecting user: both limits are sized for
# that, not for one person's browser (2026-11-30).
OAUTH_MAX_CLIENTS = int(os.getenv("OAUTH_MAX_CLIENTS", "5000"))
REGISTER_RATE_LIMIT = int(os.getenv("OAUTH_REGISTER_RATE_LIMIT", "300"))  # per IP per window
REGISTER_RATE_WINDOW = 3600     # seconds
PRUNE_NEVER_USED_AGE = 7 * 24 * 3600   # a client that never signed in: 7 days
PRUNE_WHEN_FULL_AGE = 3600             # ... or 1 hour, oldest first, when full
LOGIN_RATE_LIMIT = 10          # FAILED attempts per IP per window
LOGIN_RATE_WINDOW = 300        # seconds
ACCOUNT_RATE_LIMIT = 10        # FAILED attempts per account per window
ACCOUNT_RATE_WINDOW = 900      # 15 minutes


def _now() -> float:
    return time.time()


class _Stores:
    """In-memory OAuth state (single-instance; codes are short-lived)."""

    def __init__(self):
        self.clients: dict = {}   # client_id -> {secret, redirect_uris, name}
        self.codes: dict = {}     # code -> {client_id, redirect_uri, challenge, key, exp}
        self.login_attempts: dict = {}  # ip -> [timestamps]
        self.register_attempts: dict = {}  # ip -> [timestamps] (DCR rate limit)
        self.grants: dict = {}    # grant_id -> connection record (see _create_grant)


STORE = _Stores()


def _atomic_write(path: str, data: bytes) -> None:
    """Write a 0600 file atomically (temp file + os.replace), so a crash
    mid-write can never leave a truncated registry or store."""
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path) or ".",
                                    prefix="." + os.path.basename(path) + "-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _save_clients() -> None:
    """Persist the client registry so restarts don't force re-registration."""
    try:
        _atomic_write(CLIENTS_FILE, json.dumps(STORE.clients).encode())
    except Exception as e:
        logger.warning("oauth: could not persist clients: %s", e)


def _hash_secret(secret: str) -> str:
    """sha256 hex digest — client secrets are stored hashed at rest."""
    return hashlib.sha256(secret.encode()).hexdigest()


def _load_clients() -> None:
    """Restore the client registry at boot. Entries that still carry a
    plaintext `secret` (pre-hashing format) are migrated to `secret_hash`
    in memory and the file is rewritten."""
    try:
        with open(CLIENTS_FILE, "r", encoding="utf-8") as f:
            STORE.clients = json.load(f)
        migrated = False
        for client in STORE.clients.values():
            if isinstance(client, dict) and client.get("secret") not in (None,):
                plain = client.pop("secret")
                if plain:  # non-empty plaintext -> hash it (never log it)
                    client["secret_hash"] = _hash_secret(plain)
                    migrated = True
        if migrated:
            _save_clients()
        logger.info("oauth: loaded %d persisted client(s)", len(STORE.clients))
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning("oauth: could not load clients (%s) — starting empty", e)


_load_clients()


# ---------------------------------------------------------------------------
# Server secret, connections (grants), access + refresh tokens
# ---------------------------------------------------------------------------

def _load_or_create_secret() -> bytes:
    """32 random bytes, created on first start and kept in SECRET_FILE (0600).

    Signs access tokens, derives refresh tokens and encrypts connection keys
    at rest (three derived sub-keys, so none reveals another). Losing the
    file invalidates every issued token — users simply reconnect.
    """
    try:
        with open(SECRET_FILE, "r", encoding="ascii") as f:
            secret = bytes.fromhex(f.read().strip())
        if len(secret) >= 32:
            return secret
        logger.warning("oauth: %s is too short — recreating it",
                       os.path.basename(SECRET_FILE))
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning("oauth: could not read the secret (%s) — recreating it", e)
    secret = secrets.token_bytes(32)
    try:
        _atomic_write(SECRET_FILE, secret.hex().encode())
    except Exception as e:
        logger.warning("oauth: could not persist the secret (%s): tokens will "
                       "not survive a restart", e)
    return secret


SECRET = _load_or_create_secret()


def _subkey(purpose: str) -> bytes:
    return hmac.new(SECRET, ("dreamagent-mcp:" + purpose).encode(),
                    hashlib.sha256).digest()


_SIGN_KEY = _subkey("access-token")
_REFRESH_KEY = _subkey("refresh-token")
_ENC_KEY = _subkey("connection-key")


def _b64decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _encrypt_key(grant_id: str, api_key: str) -> str:
    nonce = secrets.token_bytes(12)
    ct = AESGCM(_ENC_KEY).encrypt(nonce, api_key.encode(), grant_id.encode())
    return _b64url(nonce + ct)


def _decrypt_key(grant_id: str, key_ct: str) -> str:
    raw = _b64decode(key_ct)
    return AESGCM(_ENC_KEY).decrypt(raw[:12], raw[12:], grant_id.encode()).decode()


def _save_grants() -> None:
    try:
        _atomic_write(GRANTS_FILE, json.dumps(STORE.grants).encode())
    except Exception as e:
        logger.warning("oauth: could not persist connections: %s", e)


def _load_grants() -> None:
    try:
        with open(GRANTS_FILE, "r", encoding="utf-8") as f:
            grants = json.load(f)
        STORE.grants = {gid: g for gid, g in grants.items()
                        if isinstance(g, dict) and g.get("key_ct") and g.get("gen")}
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning("oauth: could not load connections (%s) — users reconnect", e)
    logger.info("oauth: loaded %d connection(s)", len(STORE.grants))


_load_grants()


def _grant_expired(g: dict, now: float) -> bool:
    return (g.get("refresh_exp", 0) < now
            or g.get("created", 0) + GRANT_MAX_LIFETIME_SECONDS < now)


async def _revoke_key(api_key: str, key_id) -> None:
    """DELETE /api/keys/<id> as the key's own user. Best effort: the key may
    be gone already (the user revoked it in the dashboard) or unreachable."""
    if key_id is None:
        return
    try:
        key_id = int(key_id)
    except (TypeError, ValueError):
        return
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.delete(
                f"{DREAMAGENT_API}/api/keys/{key_id}",
                headers={"Authorization": f"Bearer {api_key}"})
        logger.info("oauth: connection key %s revoked (HTTP %s)", key_id,
                    resp.status_code)
    except (httpx.HTTPError, ValueError, TypeError) as e:
        logger.warning("oauth: could not revoke connection key %s: %s", key_id, e)


async def _revoke_api_key(g: dict, grant_id: str) -> None:
    try:
        api_key = _decrypt_key(grant_id, g["key_ct"])
    except Exception:
        return
    await _revoke_key(api_key, g.get("key_id"))


async def _revoke_grant(grant_id: str, why: str) -> None:
    """End a connection and revoke its DreamAgent API key."""
    g = STORE.grants.pop(grant_id, None)
    if g is None:
        return
    logger.info("oauth: connection %s revoked (%s)", grant_id, why)
    await _revoke_api_key(g, grant_id)
    _save_grants()


async def _prune_grants() -> None:
    """Drop ended connections (refresh token expired, or past the maximum
    lifetime) and revoke their DreamAgent API keys."""
    now = _now()
    for grant_id in [gid for gid, g in STORE.grants.items() if _grant_expired(g, now)]:
        await _revoke_grant(grant_id, "expired")


def _create_grant(user_id, client_id: str, client_name: str,
                  api_key: str, key_id) -> str:
    grant_id = "dg-" + secrets.token_hex(12)
    now = _now()
    STORE.grants[grant_id] = {
        "user_id": user_id,
        "client_id": client_id,
        "client_name": " ".join((client_name or "").split())[:100],
        "key_id": key_id,
        "key_ct": _encrypt_key(grant_id, api_key),
        "gen": 1,                      # refresh-token generation
        "rotated_at": now,             # when the current generation was issued
        "refresh_exp": now + REFRESH_TOKEN_TTL_SECONDS,
        "created": now,
        "last_used": now,
    }
    _save_grants()
    return grant_id


# ---- access tokens -------------------------------------------------------

def _is_access_token(token: str) -> bool:
    """True for a JWT this server issued (by its key id); anything else is
    treated as a DreamAgent API key."""
    try:
        return jwt.get_unverified_header(token).get("kid") == "dreamagent-mcp"
    except (jwt.PyJWTError, ValueError, TypeError, AttributeError):
        return False


def _issue_access_token(grant_id: str, g: dict) -> tuple[str, int]:
    now = int(_now())
    token = jwt.encode(
        {"iss": OAUTH_BASE_URL, "sub": str(g["user_id"]), "aud": RESOURCE_URL,
         "iat": now, "exp": now + ACCESS_TOKEN_TTL_SECONDS,
         "jti": secrets.token_hex(8), "client_id": g["client_id"],
         "scope": SCOPE, "sid": grant_id},
        _SIGN_KEY, algorithm="HS256", headers={"kid": "dreamagent-mcp"})
    return token, ACCESS_TOKEN_TTL_SECONDS


async def exchange_access_token(token: str) -> Optional[str]:
    """Access token -> the connection's DreamAgent API key (for mcp_auth).

    Returns None when the token is not one of ours (it is then used as an API
    key as-is); raises InvalidToken when it is ours and must be refused.
    """
    if not _is_access_token(token):
        return None
    try:
        # Signature, issuer and audience are checked by the library; "not yet
        # valid" and "expired" are checked below against the same clock that
        # issued the token (_now), so every token lifetime in this module
        # reads one clock.
        claims = jwt.decode(
            token, _SIGN_KEY, algorithms=["HS256"], audience=RESOURCE_URL,
            issuer=OAUTH_BASE_URL,
            options={"require": ["exp", "iat", "sub", "aud", "iss", "sid"],
                     "verify_exp": False, "verify_iat": False})
        issued, expires = float(claims["iat"]), float(claims["exp"])
    except jwt.PyJWTError:
        raise InvalidToken("The access token is not valid for this server.")
    except (TypeError, ValueError):
        raise InvalidToken("The access token is not valid for this server.")
    now = _now()
    if expires + CLOCK_LEEWAY_SECONDS < now:
        raise InvalidToken("The access token has expired.")
    if issued - CLOCK_LEEWAY_SECONDS > now:
        raise InvalidToken("The access token is not valid yet.")
    grant_id = claims["sid"]
    g = STORE.grants.get(grant_id)
    if g is None:
        raise InvalidToken("This connection was revoked. Sign in again.")
    try:
        api_key = _decrypt_key(grant_id, g["key_ct"])
    except Exception:
        raise InvalidToken("This connection can no longer be opened. Sign in again.")
    g["last_used"] = _now()
    return api_key


# ---- refresh tokens ------------------------------------------------------

def _refresh_token(grant_id: str, generation: int) -> str:
    """Derived from the server secret: the server stores no refresh-token
    material at all, only the generation a connection is on."""
    digest = hmac.new(_REFRESH_KEY, f"{grant_id}:{generation}".encode(),
                      hashlib.sha256).digest()
    return f"dar_{grant_id}_{_b64url(digest)}"


def _refresh_matches(token: str, grant_id: str, generation: int) -> bool:
    expected = _refresh_token(grant_id, generation).encode()
    return hmac.compare_digest(token.encode(), expected)


def _grant_id_from_refresh(token: str) -> Optional[str]:
    if not token.startswith("dar_"):
        return None
    grant_id, sep, mac = token[4:].partition("_")
    return grant_id if sep and mac else None


# ---- is an API key still valid? ------------------------------------------

_KEY_LIVENESS: dict = {}   # sha256(key)[:32] -> (alive, cached_until)


async def _probe_key(api_key: str) -> Optional[int]:
    """HTTP status of GET /api/keys with this key, or None when unreachable."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{DREAMAGENT_API}/api/keys",
                                    headers={"Authorization": f"Bearer {api_key}"})
    except httpx.HTTPError as e:
        logger.warning("oauth: could not check an API key (%s) — assuming valid",
                       type(e).__name__)
        return None
    return resp.status_code


async def key_is_alive(api_key: str) -> bool:
    """False only when the DreamAgent platform says this API key is revoked.

    Any bearer is checked, not only `da_` keys: an unknown token must get a 401
    so the client offers sign-in instead of failing every tool call. Answers
    are cached (valid 1 min, refused 30 s). If the platform cannot be asked the
    key is assumed alive: the API itself checks it on every tool call, and an
    auth check must never be the reason nobody can connect.
    """
    if not api_key.isascii():       # cannot be a credential (nor an HTTP header)
        return False
    fp = hashlib.sha256(api_key.encode()).hexdigest()[:32]
    now = _now()
    cached = _KEY_LIVENESS.get(fp)
    if cached and cached[1] > now:
        return cached[0]
    status = await _probe_key(api_key)
    if status is None:
        return True
    # 403 on an API key means it was disabled; on another credential it may
    # only mean "not allowed to list keys", so that is left to the API.
    alive = status != 401 and not (status == 403 and api_key.startswith("da_"))
    if len(_KEY_LIVENESS) > 10000:
        for stale in [k for k, v in _KEY_LIVENESS.items() if v[1] <= now]:
            _KEY_LIVENESS.pop(stale, None)
        if len(_KEY_LIVENESS) > 10000:      # a flood of made-up tokens
            _KEY_LIVENESS.clear()
    _KEY_LIVENESS[fp] = (alive, now + (KEY_LIVENESS_CACHE_SECONDS if alive
                                       else KEY_DEATH_CACHE_SECONDS))
    if not alive:
        logger.info("oauth: refused a credential (HTTP %s)", status)
    return alive


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _pkce_matches(verifier: str, challenge: str, method: str) -> bool:
    if method != "S256":
        return False
    return _b64url(hashlib.sha256(verifier.encode()).digest()) == challenge


def _rate_limited(ip: str, email: Optional[str] = None) -> bool:
    """True when this IP or this account has too many FAILED attempts in
    the window. Only failures are recorded (authorize_post calls
    _record_failure on each unsuccessful login)."""
    now = time.time()
    ip_attempts = [t for t in STORE.login_attempts.get(ip, [])
                   if now - t < LOGIN_RATE_WINDOW]
    STORE.login_attempts[ip] = ip_attempts
    if len(ip_attempts) >= LOGIN_RATE_LIMIT:
        return True
    if email:
        key = _account_key(email)
        acct_attempts = [t for t in STORE.login_attempts.get(key, [])
                         if now - t < ACCOUNT_RATE_WINDOW]
        STORE.login_attempts[key] = acct_attempts
        if len(acct_attempts) >= ACCOUNT_RATE_LIMIT:
            return True
    return False


def _account_key(email: str) -> str:
    """Per-account throttle key: hash of the lower-cased email."""
    return "acct:" + hashlib.sha256(email.strip().lower().encode()).hexdigest()[:24]


def _record_failure(ip: str, email: Optional[str] = None) -> None:
    STORE.login_attempts.setdefault(ip, []).append(time.time())
    if email:
        STORE.login_attempts.setdefault(_account_key(email), []).append(time.time())


async def _dreamagent_login(email: str, password: str) -> Optional[dict]:
    """Verify DreamAgent credentials; return {token, user} or None."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{DREAMAGENT_API}/auth/login",
                json={"email": email, "password": password},
            )
    except httpx.HTTPError as e:
        logger.warning("oauth login call failed: %s", e)
        return None
    if resp.status_code != 200:
        return None
    data = resp.json()
    if not data.get("token"):
        return None
    return data


class SignupRefused(Exception):
    """The backend will not create another account from this network; str() is its reason."""


async def _dreamagent_google_login(credential: str, visitor_ip: str = "") -> Optional[dict]:
    """Verify a Google ID token via the backend's POST /auth/google.

    The backend verifies the token against GOOGLE_CLIENT_ID and returns a
    DreamAgent session token (creating the user if it's their first login).

    The backend sees this server as the caller, so we name the visitor: it limits
    new free accounts per person's address. Raises SignupRefused over that limit.
    """
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{DREAMAGENT_API}/auth/google",
                json={"credential": credential},
                headers={"X-Signup-Address": visitor_ip},
            )
    except httpx.HTTPError as e:
        logger.warning("oauth google login call failed: %s", e)
        return None
    if resp.status_code == 403:
        try:
            body = resp.json()
        except ValueError:
            body = {}
        if isinstance(body, dict) and body.get("code") == "signup_limit":
            raise SignupRefused(str(body.get("detail") or "This network cannot create another account."))
    if resp.status_code != 200:
        return None
    data = resp.json()
    if not data.get("token"):
        return None
    return data


async def _create_api_key(session_token: str, client_name: str = "") -> Optional[dict]:
    """Create the connection's DreamAgent API key for the logged-in user.

    Returns {"id", "key"} — the key is shown to nobody: it stays with this
    server (see _create_grant); the user sees it by name in DreamAgent →
    Settings, where they can revoke it.
    """
    # The name is what the user reads in their key list, so it says WHICH app
    # this connection belongs to ("Claude via MCP, 2026-11-28").
    label = " ".join("".join(ch for ch in client_name if ch.isprintable()).split())[:40]
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{DREAMAGENT_API}/api/keys",
                json={"name": f"{label or 'MCP client'} via MCP, "
                              f"{time.strftime('%Y-%m-%d')}"},
                headers={"Authorization": f"Bearer {session_token}"},
            )
    except httpx.HTTPError as e:
        logger.warning("oauth key creation failed: %s", e)
        return None
    if resp.status_code not in (200, 201):
        return None
    data = resp.json()
    if not data.get("key"):
        return None
    return {"id": data.get("id"), "key": data["key"]}


async def _expire_codes() -> None:
    """Drop authorization codes past their TTL and revoke the connection keys
    they were holding: the user signed in, but the client never came back for
    the code, so nothing should stay behind in the user's key list. Called
    before any code is created or redeemed, which is what enforces the TTL."""
    now = _now()
    for code in [c for c, v in STORE.codes.items() if v["exp"] < now]:
        entry = STORE.codes.pop(code, None)
        if entry and entry.get("key"):
            await _revoke_key(entry["key"], entry.get("key_id"))


# ---------------------------------------------------------------------------
# Route handlers (registered via @mcp.custom_route in server.py)
# ---------------------------------------------------------------------------

async def discovery_authorization_server(request: Request) -> JSONResponse:
    base = OAUTH_BASE_URL
    return JSONResponse({
        "issuer": base,
        "authorization_endpoint": f"{base}/authorize",
        "token_endpoint": f"{base}/token",
        "registration_endpoint": f"{base}/register",
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none", "client_secret_post"],
        "scopes_supported": [SCOPE],
        "service_documentation": "https://dreamagent.cloud/mcp",   # the connector's own page — /documentation has no MCP content
    })


async def discovery_protected_resource(request: Request) -> JSONResponse:
    return JSONResponse({
        "resource": RESOURCE_URL,
        "authorization_servers": [OAUTH_BASE_URL],
        # credentials travel in the header; the ?key= form is an undocumented
        # compatibility path for connectors that cannot send headers
        "bearer_methods_supported": ["header"],
        "scopes_supported": [SCOPE],
        "resource_name": "DreamAgent",
    })


# Loopback redirect hosts (RFC 8252 §7.3: localhost, IPv4 and IPv6 loopback).
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def _valid_redirect_uri(u) -> bool:
    """Strict redirect-URI validator (registration AND authorize/token).

    Accepts https on an ALLOWED host (exact or subdomain, port None/443,
    no userinfo, no backslash, no fragment), or plain http on loopback
    (localhost / 127.0.0.1 / [::1] exactly, no userinfo). Everything else —
    userinfo tricks (`...claude.ai:x@evil.example`), fragment/query
    suffixes, backslashes, `localhost.evil.example` — is rejected.
    """
    if not isinstance(u, str) or not u:
        return False
    if "\\" in u or "#" in u:  # OAuth redirect URIs carry no fragment
        return False
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(u)
        hostname = parts.hostname          # lowercased by urlsplit
        port = parts.port                   # raises ValueError on junk ports
    except ValueError:
        return False
    if hostname is None:
        return False
    if parts.username is not None or parts.password is not None:
        return False
    if parts.scheme == "https":
        return port in (None, 443) and _host_allowed(hostname)
    if parts.scheme == "http":
        return hostname in _LOOPBACK_HOSTS
    return False


def _host_allowed(host: str) -> bool:
    """Exact match against an allowlisted host or any of its subdomains."""
    for allowed in _ALLOWED_REDIRECT_HOSTS:
        if host == allowed or host.endswith("." + allowed):
            return True
    return False


def _redirect_allowed(registered: str, presented: str) -> bool:
    """Exact match, except loopback URIs ignore the port (RFC 8252 §7.3)."""
    if registered == presented:
        return True
    from urllib.parse import urlsplit
    try:
        r, p = urlsplit(registered), urlsplit(presented)
    except Exception:
        return False
    if r.scheme.startswith("http") and r.hostname in _LOOPBACK_HOSTS:
        return (r.scheme == p.scheme and r.hostname == p.hostname
                and r.path == p.path and r.query == p.query)
    return False


def _client_ip(request: Request) -> str:
    """Real client IP, as set by the LOCAL nginx proxy.

    uvicorn binds to 127.0.0.1 only, so nginx is the sole connector. The nginx
    site MUST set X-Real-IP from $remote_addr (2026-11-30: it set neither
    header, so all visitors shared one 127.0.0.1 bucket and one person's failed
    logins blocked everyone). The LAST X-Forwarded-For entry is the one the
    proxy wrote; anything before it is whatever the caller sent."""
    real = request.headers.get("x-real-ip", "").strip()
    last = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return real or last or (request.client.host if request.client else "?")


def _make_room_for_client() -> bool:
    """Free registry slots when the cap is reached; False when none could be.

    Order: never-used clients past PRUNE_NEVER_USED_AGE; then signed-in ones
    whose connection has ended (no live grant, registered longer ago than a
    connection can last); then the oldest never-used ones, so a burst of
    abandoned registrations can never lock new users out. Legacy entries (no
    token_issued flag or no created stamp) are always kept.
    """
    now = _now()
    in_use = {g.get("client_id") for g in STORE.grants.values()}
    in_use |= {c.get("client_id") for c in STORE.codes.values()}

    def age(c):
        created = c.get("created")
        return now - created if isinstance(created, (int, float)) else -1

    removable = {cid: c for cid, c in STORE.clients.items()
                 if cid not in in_use and age(c) >= 0}
    drop = [cid for cid, c in removable.items()
            if (c.get("token_issued") is False and age(c) > PRUNE_NEVER_USED_AGE)
            or (c.get("token_issued") is True and c.get("grant_issued")
                and age(c) > GRANT_MAX_LIFETIME_SECONDS)]
    for cid in drop:
        STORE.clients.pop(cid, None)
    if len(STORE.clients) >= OAUTH_MAX_CLIENTS:
        stale = sorted((c["created"], cid) for cid, c in removable.items()
                       if cid in STORE.clients and c.get("token_issued") is False
                       and age(c) > PRUNE_WHEN_FULL_AGE)
        for _, cid in stale[:max(1, OAUTH_MAX_CLIENTS // 10)]:
            STORE.clients.pop(cid, None)
    _save_clients()
    logger.info("oauth: client registry full, pruned to %d", len(STORE.clients))
    return len(STORE.clients) < OAUTH_MAX_CLIENTS


async def dynamic_register(request: Request) -> Response:
    """RFC 7591 dynamic client registration (ChatGPT/Claude use this)."""
    # Per-IP registration rate limit (in memory).
    ip = _client_ip(request)
    now = time.time()
    attempts = [t for t in STORE.register_attempts.get(ip, [])
                if now - t < REGISTER_RATE_WINDOW]
    if len(attempts) >= REGISTER_RATE_LIMIT:
        return JSONResponse(
            {"error": "rate_limited",
             "error_description": "too many client registrations from this IP"},
            status_code=429)
    attempts.append(now)
    STORE.register_attempts[ip] = attempts

    try:
        body = await request.json()
    except Exception:
        logger.warning("DCR reject %s: unparseable body", ip)
        return JSONResponse({"error": "invalid_client_metadata"}, status_code=400)

    redirect_uris = body.get("redirect_uris") or []
    if not isinstance(redirect_uris, list) or not redirect_uris or \
            not all(_valid_redirect_uri(u) for u in redirect_uris):
        # Diagnostics (2026-11-22 Google connector): log WHAT was offered so
        # a rejected host can be identified from the logs instead of guessing.
        bad = [u for u in (redirect_uris if isinstance(redirect_uris, list) else [])
               if not _valid_redirect_uri(u)]
        logger.warning(
            "DCR reject %s: invalid redirect_uris=%r bad=%r auth=%r name=%r",
            ip, redirect_uris, bad,
            body.get("token_endpoint_auth_method"), body.get("client_name"))
        return JSONResponse(
            {"error": "invalid_redirect_uri",
             "error_description": "redirect_uris must be non-empty https URLs "
                                  "on allowed hosts (loopback http allowed)"},
            status_code=400)

    if len(STORE.clients) >= OAUTH_MAX_CLIENTS and not _make_room_for_client():
        return JSONResponse(
            {"error": "registration_cap_reached",
             "error_description": "client registry is full"},
            status_code=429)

    # token_endpoint_auth_method decides the client's type (RFC 7591 §2):
    # "none" = public client — PKCE is its authentication, no secret is
    # issued, and /token must not demand one. Anything else = confidential,
    # issued a secret it must present at /token (directory-review note
    # 2026-11-30: every client used to get a secret it could then omit).
    auth_method = str(body.get("token_endpoint_auth_method") or "").strip().lower() or "client_secret_post"
    public = auth_method == "none"

    client_id = f"da-mcp-{secrets.token_hex(12)}"
    entry = {
        "public": public,
        "redirect_uris": redirect_uris,
        "name": str(body.get("client_name") or "MCP client")[:100],
        "created": time.time(),
        "token_issued": False,
    }
    response = {
        "client_id": client_id,
        "client_id_issued_at": int(time.time()),
        "redirect_uris": redirect_uris,
        "token_endpoint_auth_method": auth_method,
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
    }
    if not public:
        # Secret stored hashed at rest; the plaintext is returned ONLY in
        # this registration response.
        client_secret = _b64url(secrets.token_bytes(32))
        entry["secret_hash"] = _hash_secret(client_secret)
        response["client_secret"] = client_secret
    STORE.clients[client_id] = entry
    logger.info("oauth: registered %s client %s (%s) uris=%s",
                "public" if public else "confidential",
                client_id, entry["name"], redirect_uris)
    _save_clients()

    return JSONResponse(response, status_code=201)


_AUTHORIZE_FORM = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Connect DreamAgent</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         display: flex; min-height: 100vh; margin: 0; align-items: center; justify-content: center;
         background: #0f1117; color: #e7e9ee; }}
  .card {{ background: #171a23; border: 1px solid #262b38; border-radius: 16px;
          padding: 32px; width: 100%; max-width: 380px; margin: 16px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px;
       background: linear-gradient(135deg,#6366f1,#8b5cf6); -webkit-background-clip: text;
       -webkit-text-fill-color: transparent; }}
  p.sub {{ color: #9aa1af; font-size: 13px; margin: 0 0 20px; }}
  ul {{ color: #9aa1af; font-size: 13px; margin: 0 0 20px; padding-left: 18px; }}
  label {{ display: block; font-size: 12px; color: #9aa1af; margin: 12px 0 4px; }}
  input[type=email], input[type=password] {{ width: 100%; box-sizing: border-box;
      padding: 10px 12px; border-radius: 10px; border: 1px solid #2c3242;
      background: #0f1117; color: #e7e9ee; font-size: 14px; }}
  button {{ width: 100%; margin-top: 20px; padding: 12px; border: 0; border-radius: 10px;
      background: linear-gradient(135deg,#6366f1,#8b5cf6); color: #fff; font-weight: 600;
      font-size: 14px; cursor: pointer; }}
  .err {{ color: #f87171; font-size: 13px; margin-top: 12px; white-space: pre-line; }}
  .foot {{ color: #6b7280; font-size: 11px; margin-top: 16px; text-align: center; }}
  .divider {{ display: flex; align-items: center; gap: 10px; margin: 18px 0 4px;
             color: #6b7280; font-size: 12px; }}
  .divider::before, .divider::after {{ content: ""; flex: 1; height: 1px; background: #2c3242; }}
  #gbtn {{ margin-top: 14px; display: flex; justify-content: center; min-height: 40px; }}
</style></head><body>
<div class="card">
  <h1>DreamAgent</h1>
  <p class="sub">{sub_line}</p>
  <ul>
    <li>Build &amp; edit your apps and bots</li>
    <li>Read project status and logs</li>
    <li>Uses your plan's AI credits</li>
    <li>You will be sent back to: <b>{redirect_host}</b></li>
  </ul>
  {hidden}
  <input type="hidden" name="google_credential" id="google_cred" value="">
  {google_block}
  <div class="divider">or with email</div>
  <label for="email">DreamAgent email</label>
  <input id="email" name="email" type="email" autocomplete="username" autofocus>
  <label for="password">Password</label>
  <input id="password" name="password" type="password" autocomplete="current-password">
  {error_html}
  <button type="submit">Sign in &amp; Connect</button>
  <p class="foot">This app gets a revocable connection to your DreamAgent account.<br>
     Manage or revoke it any time in DreamAgent &rarr; Settings.</p>
</div>
<script>
function dreamagentOnGoogle(response) {{
  document.getElementById('google_cred').value = response.credential;
  document.getElementById('oauth-form').submit();
}}
</script>
</body></html>"""

_GOOGLE_BLOCK = """
<div id="gbtn">
  <div id="g_id_onload"
       data-client_id="{client_id}"
       data-callback="dreamagentOnGoogle"
       data-auto_prompt="false">
  </div>
  <div class="g_id_signin" data-type="standard" data-size="large"
       data-theme="filled_black" data-text="signin_with"
       data-shape="pill"></div>
</div>
<script src="https://accounts.google.com/gsi/client" async defer></script>
"""


class _SignInPage(HTMLResponse):
    """The sign-in page takes a password: never framed, never cached."""

    def init_headers(self, headers=None):
        super().init_headers({
            "X-Frame-Options": "DENY",
            "Content-Security-Policy": "frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff",
            # Google sign-in needs the origin, so not "no-referrer"
            "Referrer-Policy": "strict-origin-when-cross-origin",
            "Cache-Control": "no-store",
            **(headers or {}),
        })


def _authorize_page(client_name: Optional[str], fields: dict, error: Optional[str]) -> str:
    """The sign-in + consent page. `client_name` is the connecting app as it
    registered itself; None on error pages (bad or missing parameters), which
    then simply ask to connect a DreamAgent account instead of naming a
    client the request never proved it was."""
    redirect_uri = fields.get("redirect_uri") or ""
    try:
        from urllib.parse import urlsplit
        redirect_host = (urlsplit(redirect_uri).hostname or "") if redirect_uri else ""
    except Exception:
        redirect_host = ""
    sub_line = (f"Connect your account to <b>{html.escape(client_name)}</b>"
                if client_name else "Connect your DreamAgent account")
    hidden = "".join(
        f'<input type="hidden" name="{html.escape(k)}" value="{html.escape(v)}">'
        for k, v in fields.items() if v is not None
    )
    google_block = _GOOGLE_BLOCK.format(client_id=html.escape(GOOGLE_CLIENT_ID)) \
        if GOOGLE_CLIENT_ID else ""
    return ("<form method=\"post\" action=\"/authorize\" id=\"oauth-form\">"
            + _AUTHORIZE_FORM.format(
                sub_line=sub_line,
                redirect_host=html.escape(redirect_host or "this app"),
                hidden=hidden,
                google_block=google_block,
                error_html=f'<p class="err">{html.escape(error)}</p>' if error else "",
            ) + "</form>")


def _validate_authorize_params(q) -> tuple[Optional[dict], Optional[str]]:
    """Common validation for GET and POST of /authorize."""
    client_id = q.get("client_id")
    redirect_uri = q.get("redirect_uri")
    response_type = q.get("response_type")
    code_challenge = q.get("code_challenge")
    # NB: `or` (not dict-default) — callers may pass the key with value None
    # (form submissions don't include the method field).
    challenge_method = q.get("code_challenge_method") or "S256"

    client = STORE.clients.get(client_id or "")
    if not client:
        # Trusted MCP gateway (e.g. glama.ai) connecting without DCR:
        # auto-register a public client if the redirect_uri is pre-trusted.
        if redirect_uri in TRUSTED_REDIRECT_URIS and client_id:
            STORE.clients[client_id] = {
                "secret": None,  # public client — PKCE is the protection
                "redirect_uris": [redirect_uri],
                "name": f"gateway:{client_id[:24]}",
                "created": time.time(),
            }
            _save_clients()
            logger.info("oauth: auto-registered trusted gateway client %s "
                        "(redirect %s)", client_id, redirect_uri)
            client = STORE.clients[client_id]
        else:
            return None, "Unknown client_id — the connector must re-register."
    # Same strict validator as registration applies to the PRESENTED uri.
    if not redirect_uri or not _valid_redirect_uri(redirect_uri):
        return None, "redirect_uri is not a valid https/loopback redirect URI."
    if not any(
            _redirect_allowed(u, redirect_uri) for u in client["redirect_uris"]):
        return None, "redirect_uri does not match the registered redirect URIs."
    if response_type != "code":
        return None, "Only response_type=code is supported."
    if not code_challenge or challenge_method != "S256":
        return None, "PKCE with code_challenge_method=S256 is required."

    return {
        "client_id": client_id,
        "client_name": client["name"],
        "response_type": "code",          # echoed into the form hidden fields
        "redirect_uri": redirect_uri,
        "state": q.get("state"),
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",  # echoed into the form hidden fields
    }, None


async def authorize_get(request: Request) -> Response:
    fields, err = _validate_authorize_params(request.query_params)
    if not fields:
        return _SignInPage(_authorize_page(None, {}, err), status_code=400)
    return _SignInPage(_authorize_page(fields["client_name"], fields, None))


async def authorize_post(request: Request) -> Response:
    form = await request.form()
    q = {k: form.get(k) for k in (
        "client_id", "redirect_uri", "response_type", "state",
        "code_challenge", "code_challenge_method", "email", "password",
        "google_credential")}
    fields, err = _validate_authorize_params(q)
    if not fields:
        return _SignInPage(_authorize_page(None, {}, err), status_code=400)

    redirect_uri = fields["redirect_uri"]

    # Client IP: X-Forwarded-For from the local nginx proxy ONLY — the app
    # binds to 127.0.0.1:8800, so the sole connector is nginx and the header
    # cannot be spoofed by outsiders. Without this, every visitor shares the
    # single 127.0.0.1 rate-limit bucket (observed 2026-11-22: Google's
    # connector hit "too many registrations" because probe traffic shared it).
    ip = _client_ip(request)

    google_credential = (q.get("google_credential") or "").strip()
    email = (q.get("email") or "").strip()
    password = q.get("password") or ""

    if _rate_limited(ip, email or None):
        logger.warning("oauth: rate limited login from %s", ip)
        # Redirect with error per OAuth spec (user-visible page is confusing mid-abuse)
        sep = "&" if "?" in redirect_uri else "?"
        return RedirectResponse(f"{redirect_uri}{sep}error=access_denied", status_code=302)

    login = None
    if google_credential:
        # Google Sign-In path (users without a DreamAgent password)
        try:
            login = await _dreamagent_google_login(google_credential, ip)
        except SignupRefused as e:
            # Not a failed login: do not count it towards the login block.
            logger.info("oauth: sign-up limit reached")
            return _SignInPage(_authorize_page(fields["client_name"], fields, str(e)))
        if not login:
            _record_failure(ip)
            logger.info("oauth: failed google login from %s", ip)
            return _SignInPage(_authorize_page(
                fields["client_name"], fields,
                "Google sign-in failed. Please try again."))
    elif email and password:
        login = await _dreamagent_login(email, password)
        if not login:
            # Same generic message for unknown account and wrong password.
            _record_failure(ip, email)
            logger.info("oauth: failed login for %s from %s", email[:3] + "***", ip)
            return _SignInPage(_authorize_page(
                fields["client_name"], fields,
                "Invalid email or password (or email not verified)."))
    else:
        return _SignInPage(_authorize_page(
            fields["client_name"], fields,
            "Sign in with Google, or enter your email and password."))

    created = await _create_api_key(login["token"], fields["client_name"])
    if not created:
        return _SignInPage(_authorize_page(
            fields["client_name"], fields,
            "Could not create a connection key for your account. Try again."))

    await _expire_codes()
    code = secrets.token_urlsafe(32)
    STORE.codes[code] = {
        "client_id": fields["client_id"],
        "client_name": fields["client_name"],
        "redirect_uri": redirect_uri,
        "challenge": fields["code_challenge"],
        "key": created["key"],
        "key_id": created.get("id"),
        "user_id": (login.get("user") or {}).get("id"),
        "exp": _now() + CODE_TTL_SECONDS,
    }
    logger.info("oauth: authorized user=%s key=%s... for client %s (%s)",
                (login.get("user") or {}).get("id"), created["key"][:8],
                fields["client_id"], fields["client_name"])

    params = {"code": code}
    if fields.get("state"):
        params["state"] = fields["state"]
    sep = "&" if "?" in redirect_uri else "?"
    return RedirectResponse(f"{redirect_uri}{sep}{urlencode(params)}", status_code=302)


def _basic_credentials(request: Request) -> tuple[Optional[str], Optional[str]]:
    """Client credentials from an HTTP Basic header, the other form RFC 6749
    §2.3.1 allows (both parts are form-urlencoded there)."""
    scheme, _, value = (request.headers.get("authorization") or "").partition(" ")
    if scheme.lower() != "basic" or not value:
        return None, None
    try:
        client_id, sep, secret = base64.b64decode(value).decode("utf-8").partition(":")
        client_id, secret = unquote_plus(client_id), unquote_plus(secret)
    except Exception:
        return None, None
    return (client_id, secret) if sep and client_id else (None, None)


async def _token_params(request: Request) -> dict:
    """Token-request parameters: RFC 6749 form encoding, or a JSON body."""
    if "application/json" in (request.headers.get("content-type") or "").lower():
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            return {}
        params = {k: (v if isinstance(v, str) else str(v))
                  for k, v in body.items() if isinstance(v, (str, int))}
    else:
        form = await request.form()
        params = {k: form.get(k) for k in form.keys()}
    # one authentication method per request: Basic only when the body carries none
    basic_id, basic_secret = _basic_credentials(request)
    if basic_id is not None and "client_id" not in params and "client_secret" not in params:
        params["client_id"], params["client_secret"] = basic_id, basic_secret
    return params


def _token_json(payload: dict, status_code: int = 200) -> JSONResponse:
    """Token endpoint responses are never cached (RFC 6749 §5.1)."""
    return JSONResponse(payload, status_code=status_code,
                        headers={"Cache-Control": "no-store", "Pragma": "no-cache"})


def _token_error(code: str, description: str = "", status_code: int = 400) -> JSONResponse:
    payload = {"error": code}
    if description:
        payload["error_description"] = description
    return _token_json(payload, status_code)


def _authenticated_client(params: dict) -> tuple[Optional[dict], Optional[str]]:
    """The client a token request comes from, or (None, error code).

    If the client presents a secret it must match (constant time against the
    stored hash). An EMPTY-STRING secret is still "presented" and must fail
    verification; only full omission is allowed — PKCE (S256) is mandatory in
    the code flow either way, which secures the flow for public-style clients
    (trusted gateways, browser extensions).
    """
    client = STORE.clients.get(params.get("client_id") or "")
    if not client:
        return None, "invalid_client"
    stored_hash = client.get("secret_hash") or ""
    secret = params.get("client_secret")
    if secret is None:
        # A confidential client may not skip authentication (directory-review
        # note 2026-11-30); a public one authenticates by PKCE alone.
        if stored_hash:
            return None, "invalid_client"
        return client, None
    # An EMPTY-STRING secret counts as presented and fails verification.
    if not stored_hash or not hmac.compare_digest(_hash_secret(str(secret)), stored_hash):
        return None, "invalid_client"
    return client, None


def _tokens_response(grant_id: str, g: dict) -> JSONResponse:
    access, ttl = _issue_access_token(grant_id, g)
    return _token_json({
        "access_token": access,
        "token_type": "Bearer",
        "expires_in": ttl,
        "refresh_token": _refresh_token(grant_id, int(g["gen"])),
        "scope": SCOPE,
    })


async def _token_authorization_code(params: dict) -> Response:
    client, err = _authenticated_client(params)
    if err:
        return _token_error(err, status_code=401)

    code = params.get("code") or ""
    redirect_uri = params.get("redirect_uri")
    verifier = params.get("code_verifier")

    await _expire_codes()
    entry = STORE.codes.get(code)
    if not entry:
        return _token_error("invalid_grant",
                            "code is invalid, expired, or already used")
    STORE.codes.pop(code, None)  # single use

    # A code that is consumed without producing a connection takes its key
    # with it — nothing may stay behind in the user's key list.
    async def _burned(description: str) -> JSONResponse:
        await _revoke_key(entry["key"], entry.get("key_id"))
        return _token_error("invalid_grant", description)

    # Same strict validator as registration applies to the PRESENTED uri.
    if not redirect_uri or not _valid_redirect_uri(redirect_uri):
        return await _burned("invalid redirect_uri")
    if entry["client_id"] != params.get("client_id") or entry["redirect_uri"] != redirect_uri:
        return await _burned("code was issued to another client or redirect URI")
    if not verifier or not _pkce_matches(verifier, entry["challenge"], "S256"):
        return await _burned("PKCE verification failed")

    # The code carried the connection key; the grant keeps it, the client
    # only ever sees short-lived tokens for it.
    await _prune_grants()
    grant_id = _create_grant(entry.get("user_id"), entry["client_id"],
                             entry.get("client_name") or "", entry["key"],
                             entry.get("key_id"))

    logger.info("oauth: connection %s issued to client %s (user %s)",
                grant_id[:11], entry["client_id"], entry.get("user_id"))
    client["token_issued"] = True  # protect from never-used pruning
    client["grant_issued"] = True  # its connection lives in STORE.grants
    _save_clients()
    return _tokens_response(grant_id, STORE.grants[grant_id])


async def _token_refresh(params: dict) -> Response:
    client, err = _authenticated_client(params)
    if err:
        return _token_error(err, status_code=401)

    presented = params.get("refresh_token")
    if not isinstance(presented, str):
        presented = None
    grant_id = _grant_id_from_refresh(presented) if presented else None
    g = STORE.grants.get(grant_id) if grant_id else None
    if g is None or g["client_id"] != params.get("client_id"):
        return _token_error("invalid_grant",
                            "refresh token is invalid, expired, or revoked")

    now = _now()
    if _grant_expired(g, now):
        await _revoke_grant(grant_id, "expired")
        return _token_error("invalid_grant",
                            "refresh token is invalid, expired, or revoked")

    generation = int(g["gen"])
    if _refresh_matches(presented, grant_id, generation):
        pass                                     # the current token: rotate below
    elif (_refresh_matches(presented, grant_id, generation - 1)
          and now - g["rotated_at"] <= REFRESH_REPLAY_GRACE_SECONDS):
        # A second refresh raced the first one on the same token (two calls
        # expiring together). It gets the pair the first one produced, so
        # both callers end up holding the same new refresh token.
        return _tokens_response(grant_id, g)
    else:
        # Only a token this server really issued earlier proves reuse; a forged
        # one must not be able to end somebody's connection.
        if any(_refresh_matches(presented, grant_id, old)
               for old in range(generation - 1, 0, -1)):
            await _revoke_grant(grant_id, "refresh token reuse")
        return _token_error("invalid_grant",
                            "refresh token is invalid, expired, or revoked")

    # The connection key must still be valid — the user may have revoked it
    # in the dashboard since the last refresh.
    try:
        api_key = _decrypt_key(grant_id, g["key_ct"])
    except Exception:
        api_key = ""
    if not api_key or not await key_is_alive(api_key):
        await _revoke_grant(grant_id, "connection key revoked")
        return _token_error("invalid_grant",
                            "refresh token is invalid, expired, or revoked")

    g["gen"] = generation + 1
    g["rotated_at"] = now
    g["refresh_exp"] = now + REFRESH_TOKEN_TTL_SECONDS
    g["last_used"] = now
    _save_grants()
    return _tokens_response(grant_id, g)


async def token(request: Request) -> Response:
    params = await _token_params(request)
    grant_type = params.get("grant_type")
    if grant_type == "authorization_code":
        return await _token_authorization_code(params)
    if grant_type == "refresh_token":
        await _prune_grants()       # sweep ended connections while we are here
        return await _token_refresh(params)
    return _token_error("unsupported_grant_type",
                        "grant_type must be authorization_code or refresh_token")


def register_oauth_routes(mcp) -> None:
    """Attach all OAuth routes to the fastmcp app."""
    mcp.custom_route("/.well-known/oauth-authorization-server", methods=["GET"])(
        discovery_authorization_server)
    mcp.custom_route("/.well-known/oauth-authorization-server/mcp", methods=["GET"])(
        discovery_authorization_server)
    mcp.custom_route("/.well-known/oauth-protected-resource", methods=["GET"])(
        discovery_protected_resource)
    mcp.custom_route("/.well-known/oauth-protected-resource/mcp", methods=["GET"])(
        discovery_protected_resource)
    mcp.custom_route("/register", methods=["POST"])(dynamic_register)
    mcp.custom_route("/authorize", methods=["GET"])(authorize_get)
    mcp.custom_route("/authorize", methods=["POST"])(authorize_post)
    mcp.custom_route("/token", methods=["POST"])(token)
