#!/usr/bin/env python3
"""
DreamAgent MCP Server — standalone.

Lets ChatGPT, Claude or any other MCP client operate the user's DreamAgent
account:
create projects (websites, Telegram/Discord bots, AI agents, automations), check their
status, and edit them conversationally through DreamAgent's AI agent.

Uses ONLY existing DreamAgent REST endpoints — the backend is never
modified, and all server-side ownership checks apply unchanged.

Run:
  stdio (local testing):        python server.py
  HTTP (remote MCP — ChatGPT, Claude, …): python server.py --http --port 8800

Config (env or .env):
  DREAMAGENT_API_URL    default https://api.dreamagent.cloud
  DREAMAGENT_EMAIL      the user's DreamAgent account email
  DREAMAGENT_PASSWORD   the user's DreamAgent account password
"""

import argparse
import base64
import logging
import os
import re
import sys

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

import fastmcp
import httpx
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_headers
from mcp.types import ImageContent, TextContent, ToolAnnotations
from starlette.middleware import Middleware

from auth import AuthManager, AuthError
from dreamagent_client import DreamAgentClient, DreamAgentAPIError, PROJECT_TYPES
from dreamagent_client import (
    set_request_token, get_request_token, MCP_SESSION_LABEL)
from mcp_auth import McpTransportAuth
import oauth as oauth_as

# ---------------------------------------------------------------------------
# MCP tool annotations (readOnlyHint / openWorldHint / destructiveHint).
# Shared objects so all 24 tools expose consistent, explicit metadata.
# ---------------------------------------------------------------------------
_READ_ONLY = ToolAnnotations(
    readOnlyHint=True, openWorldHint=False, destructiveHint=False)
_WRITE_DESTRUCTIVE = ToolAnnotations(
    readOnlyHint=False, openWorldHint=False, destructiveHint=True)
_WRITE_SAFE = ToolAnnotations(
    readOnlyHint=False, openWorldHint=False, destructiveHint=False)
# Reaches outside the account: pushes to GitHub and/or changes a public site.
_WRITE_PUBLISH = ToolAnnotations(
    readOnlyHint=False, openWorldHint=True, destructiveHint=True)
# Adds something new and public, changes nothing that exists.
_CREATE_PUBLIC = ToolAnnotations(
    readOnlyHint=False, openWorldHint=True, destructiveHint=False)


def _titled(hints: ToolAnnotations, title: str) -> ToolAnnotations:
    """The directory reads the display name from annotations.title."""
    return hints.model_copy(update={"title": title})

# AI media-generation add-ons (song/video/voice/image generation) are NOT
# exposed through MCP: DreamAgent offers no direct MCP tool call that
# generates media - those add-ons run inside the user's project only
# (owner decision 2026-11-30). They are filtered out of the superpowers
# listing; processing utilities (ffmpeg, transcription, PDF, image
# processing, slideshow assembly) are not generation and stay listed.
_MEDIA_GENERATION_KEYS = {
    "song",           # Song Generation
    "video-gen",      # Music Video Maker
    "ai-video",       # AI Video Generation
    "voiceover",      # TTS Voiceover
    "voice-clone",    # Voice Clone
    "image-gen",      # Image Generator
    "lip-sync",       # Lip Sync
    # Video and image utilities, also kept off the MCP surface for now
    # (owner decision 2026-12-16). They still work on the website.
    "ffmpeg",         # FFmpeg
    "remotion",       # Slideshow Maker
    "sharp",          # Sharp (image processing)
    "video-utils",    # Video Merge & Shorts
}

register_oauth = oauth_as.register_oauth_routes

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("dreamagent.mcp")

mcp = FastMCP(
    "DreamAgent",
    instructions=(
        "DreamAgent MCP server: create and manage projects (websites, "
        "Telegram bots, Discord bots, AI agents) on the user's DreamAgent "
        "account, edit project files, and apply changes to existing projects "
        "through DreamAgent's AI agent.\n\n"
        "Chat, build and create operations are asynchronous: they return "
        "immediately and their state is available from the status tools "
        "until it is terminal. Raw bot tokens are never accepted as inputs; "
        "bots are created from credentials saved in DreamAgent.\n\n"
        "Creating a project, changing or deleting files, committing, "
        "redesigning and publishing require confirm=true. Chat edits, "
        "session changes, releasing a lock and cancelling run as soon as "
        "they are called."
    ),
)

# OAuth 2.1 authorization server routes (the clients' "Connect" flow):
# /register (DCR), /authorize, /token, and the /.well-known discovery docs.
register_oauth(mcp)


def _http_middleware() -> list:
    """Transport auth for the MCP endpoint — hosted mode only.

    Hosted mode: every request speaks for a DreamAgent account, so a request
    without a valid credential gets 401 + WWW-Authenticate — the only thing
    that makes an MCP client start its OAuth sign-in (mcp_auth.py). With env
    credentials (a personal self-host) the operator's own account is used and
    nothing is required.
    """
    if os.getenv("DREAMAGENT_EMAIL") and os.getenv("DREAMAGENT_PASSWORD"):
        return []
    return [Middleware(
        McpTransportAuth,
        path=fastmcp.settings.streamable_http_path,
        resource_url=oauth_as.RESOURCE_URL,
        metadata_url=oauth_as.RESOURCE_METADATA_URL,
        exchange=oauth_as.exchange_access_token,
        key_alive=oauth_as.key_is_alive,
    )]


# Health endpoint for MCP gateways/directories (Glama & co. probe GET /health).
@mcp.custom_route("/health", methods=["GET"])
async def health_endpoint(_request):
    from starlette.responses import JSONResponse
    return JSONResponse({"status": "healthy", "service": "dreamagent-mcp"})


# OpenAI apps domain verification (developers.openai.com plugin submission).
# Serves the challenge token at the origin-root well-known URL:
#   https://mcp.dreamagent.cloud/.well-known/openai-apps-challenge
# Override with OPENAI_APPS_CHALLENGE_TOKEN if OpenAI re-issues a token.
_OPENAI_APPS_CHALLENGE_TOKEN = os.getenv(
    "OPENAI_APPS_CHALLENGE_TOKEN",
    "kg-v0lpsx3LeONG6yV6MWOr3ViPnz3sgeZAeMGilgpM",
)


@mcp.custom_route("/.well-known/openai-apps-challenge", methods=["GET"])
async def openai_apps_challenge(_request):
    from starlette.responses import PlainTextResponse
    return PlainTextResponse(_OPENAI_APPS_CHALLENGE_TOKEN)

_client: DreamAgentClient | None = None
_local_auth: AuthManager | None = None  # set only when env credentials exist

# Repeat-call confirmations for dreamagent_create_project:
# {(caller_key, request_fingerprint): first_attempt_ts} — a second identical
# call within 5 minutes confirms, for clients whose cached schema predates
# the `confirm` parameter.
_PENDING_CREATES: dict = {}


def client() -> DreamAgentClient:
    """Return the shared client.

    Hosted mode (default): no DREAMAGENT_EMAIL/PASSWORD — every tool call
    authenticates with the Bearer token from the incoming MCP request: the
    user's DreamAgent API key (mcp_auth.py has already turned an OAuth access
    token into it). Local mode: env credentials log in once and the token is
    cached.
    """
    global _client, _local_auth
    if _local_auth is None and _client is None:
        # First call: try env credentials; fall back to hosted (header) mode.
        import os
        if os.getenv("DREAMAGENT_EMAIL") and os.getenv("DREAMAGENT_PASSWORD"):
            try:
                _local_auth = AuthManager.from_env()
            except AuthError:
                _local_auth = None
        if _client is None:
            auth = _local_auth or AuthManager(
                api_url=os.getenv("DREAMAGENT_API_URL", "https://api.dreamagent.cloud"),
                email="", password="",
            )
            _client = DreamAgentClient(auth)
    return _client


def _bind_request_token() -> None:
    """Bind the incoming MCP request's credential (hosted mode).

    Called at the top of every tool. Credential sources (both were already
    checked by mcp_auth.py before the request got this far):
      1. Authorization: Bearer <da_...> header — the user's DreamAgent API
         key. An OAuth access token is exchanged for it by mcp_auth.py, so
         this always sees the key. NOTE: fastmcp's get_http_headers() STRIPS
         the Authorization header, so we read it from the raw starlette
         request instead.
      2. ?key=<da_...> URL query parameter — for connector settings that
         cannot send headers.
    """
    token = None
    try:
        from fastmcp.server.dependencies import get_http_request
        request = get_http_request()
        if request is not None:
            auth_header = request.headers.get("authorization") or ""
            parts = auth_header.split()
            if len(parts) == 2 and parts[0].lower() == "bearer":
                token = parts[1]
            if not token:
                token = request.query_params.get("key") or None
    except Exception:
        pass
    set_request_token(token)


def _err(e: Exception) -> None:
    """Surface a caught exception as a real MCP tool error (isError=true)."""
    # No account bound to this request (a stdio / self-hosted run without
    # credentials; over HTTP, mcp_auth.py answers such requests with 401
    # before any tool runs). The wording is for any MCP client.
    if isinstance(e, AuthError) and not get_request_token() and _local_auth is None:
        raise ToolError(
            "No DreamAgent account connected. Reconnect this app and sign in with "
            "your DreamAgent account, or create an API key at dreamagent.cloud → "
            "Settings and add it to this app's connector settings. "
            "Help: https://dreamagent.cloud/help"
        )
    raise ToolError(str(e))


def _unexpected(e: Exception, action: str) -> ToolError:
    """A failure nobody planned for: log it with a reference the user can quote,
    and say what happened and what to do, without leaking internals."""
    import uuid
    ref = uuid.uuid4().hex[:8]
    logger.error("unexpected error [%s] in '%s'", ref, action, exc_info=e)
    if isinstance(e, httpx.TimeoutException):
        why = ("DreamAgent took too long to answer. The action may still have "
               "gone through, so check the project before repeating a change")
    elif isinstance(e, httpx.TransportError):
        why = "DreamAgent could not be reached. Wait a minute and try again"
    elif isinstance(e, (KeyError, TypeError, ValueError, AttributeError)):
        why = ("DreamAgent sent an answer this server could not read. Check that "
               "the ids and arguments are right, then try once more")
    else:
        why = "Something went wrong on the DreamAgent side. Try once more"
    return ToolError(f"'{action}' did not complete: {why}. If it keeps happening, "
                     f"contact DreamAgent support at https://dreamagent.cloud/help "
                     f"with reference {ref}.")


FREE_PLAN_MSG = (
    "File changes and publishing over MCP need a paid DreamAgent plan; this "
    "account is on the free plan. Reading files and project status work on "
    "every plan. Plans: https://dreamagent.cloud/pricing"
)


def _require_paid() -> str | None:
    """Return FREE_PLAN_MSG when the connected account is on the free plan.

    Call inside write/delete tools AFTER _bind_request_token(); returning
    a non-None value means the action must be refused.
    """
    try:
        return FREE_PLAN_MSG if client().get_plan_slug() == "free" else None
    except Exception:
        # Plan lookup failing must not block paying users — fail open;
        # the downstream API still enforces ownership and credits.
        return None


# ---------------------------------------------------------------------------
# Tool 1 — list projects
# ---------------------------------------------------------------------------

@mcp.tool(title="List DreamAgent projects", annotations=_titled(_READ_ONLY, "List DreamAgent projects"))
def dreamagent_list_projects(status: str | None = None) -> str:
    """
    List the user's DreamAgent projects.

    Returns each project's name, ID, type, status, and live domain (when
    available). Project names resolve to IDs here.

    Args:
        status: optional exact-match filter (e.g. 'ready', 'failed').
            During creation, projects report intermediate phases
            (creating/building/deploying/…), so filtering by 'creating'
            does not match every in-progress project.
"""
    try:
        _bind_request_token()
        projects = client().list_projects(status)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "List DreamAgent projects") from e

    if not projects:
        return "No projects found." if not status else f"No projects with status '{status}'."

    type_names = {v: k for k, v in PROJECT_TYPES.items() if v is not None}
    try:  # slug-keyed types (agent/gitproject/mcpserver): id differs per env
        _tr = client()._request("GET", "/project-types", timeout=10.0)
        if _tr.status_code == 200:
            _types = _tr.json()
            if isinstance(_types, dict):
                _types = _types.get("project_types", _types.get("data", []))
            for t in (_types if isinstance(_types, list) else []):
                if isinstance(t, dict) and t.get("id") is not None:
                    type_names.setdefault(t["id"], t.get("type"))
    except Exception:
        pass
    lines = []
    for p in projects:
        lines.append(
            f"#{p.get('id')} [{type_names.get(p.get('type_id'), p.get('type_id'))}] "
            f"\"{p.get('name')}\" — status: {p.get('status')}, "
            f"domain: {p.get('domain')}, created: {p.get('created_at')}"
        )
    return "\n".join(lines)


@mcp.tool(title="Get MCP server connection details", annotations=_titled(_READ_ONLY, "Get MCP server connection details"))
def dreamagent_get_mcp_connection(project_id: int) -> str:
    """
    READ — connection details for an MCP Server project: the endpoint URL,
    the auth token, and the last request time. The token is the project's
    only credential; anyone holding it can use the server. (Claude
    Code: claude mcp add --transport http <name> <endpoint>
    --header "Authorization: Bearer <token>"). Works only for the owner's
    own MCP Server projects.
    """
    try:
        _bind_request_token()
        data = client()._request(
            "GET", f"/projects/{project_id}/mcp/connect", timeout=30.0)
        if data.status_code != 200:
            raise client()._friendly_error(
                data, f"Reading the MCP connection for project {project_id}")
        d = data.json()
        return (
            f"endpoint: {d.get('endpoint')}\n"
            f"token: {d.get('token')}\n"
            f"last_request_at: {d.get('last_request_at') or 'no requests yet'}\n"
            f"Keep the token private - rotate it from the project's "
            f"Connect panel if it leaks."
        )
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Get MCP server connection details") from e


# ---------------------------------------------------------------------------
# Tool 2 — create project
# ---------------------------------------------------------------------------

@mcp.tool(title="List connected integrations", annotations=_titled(_READ_ONLY, "List connected integrations"))
def dreamagent_list_global_integrations() -> str:
    """
    List the user's saved credentials (Global Integrations).

    Saved credentials are referenced by ID when creating projects:
    bot_token_integration_id for bot tokens, global_integration_ids for
    other keys. Secret values are never returned — only IDs and metadata
    (type, key name, verified, title). New credentials are added at
    dreamagent.cloud → Settings → Global Integrations.
"""
    try:
        _bind_request_token()
        items = client().list_global_integrations()
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "List connected integrations") from e

    # Connected OAuth services (Nango) — agents can use these for
    # YouTube, GitHub, Discord, Notion, X, Google Sheets, Slack actions
    # without any credential ids. Fail-soft: empty when Nango is off.
    oauth_connected: list[str] = []
    try:
        for p in client().list_oauth_providers():
            if not p.get("connected"):
                continue
            name = p.get("title") or p.get("provider", "?")
            accounts = p.get("connected_accounts") or []
            if len(accounts) > 1:
                labels = ", ".join(
                    f'"{a.get("label")}"' + (" (default)" if a.get("is_default") else "")
                    for a in accounts)
                oauth_connected.append(f"{name} — accounts: {labels}")
            else:
                oauth_connected.append(name)
    except Exception:
        pass

    oauth_note = ""
    if oauth_connected:
        oauth_note = ("\n\nConnected OAuth services (usable by AI agents and "
                      "projects, no credential id needed): "
                      + "; ".join(sorted(oauth_connected))
                      + ". Providers listing multiple accounts: target one "
                        "via the proxy's `account` parameter (label).")
    elif items:
        oauth_note = ("\n\nNo OAuth services connected yet. Agents that need "
                      "YouTube/GitHub/Discord/Notion/X/Sheets/Slack actions "
                      "should direct the user to dreamagent.cloud → Integrations.")

    if not items:
        base = ("No saved credentials yet. The user must add them at "
                "dreamagent.cloud → Settings → Global Integrations "
                "(one-time, verified, reusable). Tokens are never accepted "
                "in chat — wait for them to save it, then call this tool again. "
                "Help: https://dreamagent.cloud/help")
        return base + oauth_note
    lines = []
    for gi in items:
        v = " ✓verified" if gi.get("verified") else ""
        lines.append(
            f"#{gi.get('id')} [{gi.get('token_type')}] {gi.get('key_name')} — "
            f"{gi.get('title') or 'no title'}{v}"
        )
    return ("\n".join(lines)
            + "\nUse these ids in dreamagent_create_project instead of asking "
              "the user to paste tokens." + oauth_note)


@mcp.tool(title="List project environment variables", annotations=_titled(_READ_ONLY, "List project environment variables"))
def dreamagent_list_project_env(project_id: int) -> str:
    """
    List a project's environment variables with their details.

    Shows each key's name, title, description, docs URL, and category —
    values are masked (secrets are never returned). Use to see which
    integrations a project already has before adding more, or to answer
    "what keys does my project have?".

    These are PROJECT-SPECIFIC variables — distinct from the user's
    Global Integrations (API-key credentials and connected OAuth services).

    Args:
        project_id: the project to inspect.
"""
    try:
        _bind_request_token()
        data = client().list_project_env(project_id)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "List project environment variables") from e

    variables = data.get("variables") or []
    if not variables:
        return f"Project {project_id} has no environment variables configured."
    lines = [f"Project {data.get('project_name', project_id)} env keys:"]
    for v in variables:
        parts = [f"{v.get('key')}"]
        if v.get("title"):
            parts.append(f"— {v.get('title')}")
        if v.get("category"):
            parts.append(f"[{v.get('category')}]")
        if v.get("is_sensitive") or v.get("masked"):
            parts.append("(sensitive, value hidden)")
        lines.append("  " + " ".join(parts))
        if v.get("description"):
            lines.append(f"      {v.get('description')}")
        if v.get("docs_url"):
            lines.append(f"      docs: {v.get('docs_url')}")
    return "\n".join(lines)


@mcp.tool(title="List available superpowers", annotations=_titled(_READ_ONLY, "List available superpowers"))
def dreamagent_list_superpowers() -> str:
    """
    List the account's processing add-ons (transcription and PDF utilities)
    with their enabled state. Read-only; no usage consumed. Video and image
    add-ons are not listed here.
    """
    try:
        _bind_request_token()
        tools = client().list_superpowers()
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "List available superpowers") from e
    tools = [t for t in tools
             if str(t.get("key", "")).strip().lower() not in _MEDIA_GENERATION_KEYS]
    if not tools:
        return "No superpowers found."
    lines = []
    for t in tools:
        state = "enabled" if t.get("enabled") else "disabled"
        price = ""
        if t.get("category") == "paid":
            price = f" — {t.get('credit_cost_beta')} credits (beta) per {t.get('credit_unit', 'use')}"
        avail = "" if t.get("available") else " [coming soon]"
        lines.append(f"- {t['name']} ({state}{price}){avail}: {t['description']}")
    enabled_count = sum(1 for t in tools if t.get("enabled"))
    return (f"Superpowers ({enabled_count}/{len(tools)} enabled):\n"
            + "\n".join(lines))


_MAX_LISTED_FILES = 500
# Installed or generated, never edited by hand.
_GENERATED_DIRS = {"node_modules", "__pycache__", "venv", "dist", "coverage"}


def _source_files(tree) -> tuple:
    """Flatten the API's file tree -> ([(full path, size)], {skipped folders}).

    Full paths are built from the folder names: the API reports a nested
    node's path relative to its own parent, not to the project.
    """
    files, hidden = [], set()

    def walk(nodes, prefix):
        for n in nodes or []:
            full = prefix + (n.get("name") or str(n["path"]).rsplit("/", 1)[-1])
            if n.get("type") != "folder":
                files.append((full, n.get("size")))
            elif n.get("name") in _GENERATED_DIRS:
                hidden.add(full)
            else:
                walk(n.get("children"), full + "/")

    walk(tree, "")
    return files, hidden


@mcp.tool(title="List project files", annotations=_titled(_READ_ONLY, "List project files"))
def dreamagent_list_files(project_id: int, folder: str = "") -> str:
    """
    List the source files of a DreamAgent project with their full
    project-relative paths and sizes. Installed packages and generated
    output (node_modules, dist, caches) and hidden files like .env are left
    out. Long listings are cut with a notice; folder narrows them.

    Args:
        project_id: the project.
        folder: optional project-relative folder, e.g. "frontend/src".
    """
    try:
        _bind_request_token()
        tree = client().list_files(project_id)
        files, hidden = _source_files(tree)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "List project files") from e

    where = folder.strip().strip("/")
    if where:
        files = [f for f in files if f[0].startswith(where + "/")]
        if not files:
            raise ToolError(
                f"No source files under '{where}' in project {project_id}. "
                "Check the folder path, or leave folder empty for all files.")
    if not files:
        return "No files found."
    out = f"Project {project_id} files" + (f" under {where}" if where else "")
    out += f" ({len(files)}):\n" + "\n".join(
        path + (f" ({size}B)" if size is not None else "")
        for path, size in files[:_MAX_LISTED_FILES])
    if len(files) > _MAX_LISTED_FILES:
        out += (f"\n... list cut: showing {_MAX_LISTED_FILES} of {len(files)} files. "
                "Pass folder to see one part of the project.")
    if hidden:
        out += "\nNot listed (installed or generated): " + ", ".join(sorted(hidden)[:10])
    return out


@mcp.tool(title="Read a project file", annotations=_titled(_READ_ONLY, "Read a project file"))
def dreamagent_read_file(project_id: int, file_path: str) -> str:
    """
    Read a source file from a DreamAgent project. file_path is the
    project-relative path, e.g.
    "src/pages/Home.tsx" or "telegram/main.py". Hidden files (.env) and
    binaries are not readable.
    """
    try:
        _bind_request_token()
        data = client().read_file(project_id, file_path)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Read a project file") from e
    if data.get("is_binary"):
        return f"'{file_path}' is a binary file ({data.get('size')} bytes) — content not shown."
    content = data.get("content") or ""
    return f"'{file_path}' ({data.get('size')} bytes):\n{content}"


def _commit_project(project_id: int, message: str) -> str:
    """Commit+push all pending changes of a project and record a system
    entry in its MCP session history + version history (commit_log).
    Never raises — returns a short status line instead."""
    try:
        c = client()
        session = c.ensure_mcp_session(project_id)
        session_id = int((session or {}).get("id"))
        r = c.commit_and_push(project_id, session_id, message[:80])
    except Exception as e:
        detail = f" ({e})" if isinstance(e, (AuthError, DreamAgentAPIError)) else ""
        return (f"COMMIT FAILED{detail} — the edit itself IS saved; retry with "
                "dreamagent_commit_push.")
    if not r.get("success"):
        return (f"COMMIT FAILED ({r.get('error') or r.get('status')}) — the edit "
                "itself IS saved; retry with dreamagent_commit_push.")
    h = (r.get("commit_hash") or "")[:8]
    where = "Recorded in session history & version history (restorable)."
    if r.get("status") == "pushed":
        return f"Committed {h} and pushed to GitHub. {where}"
    return f"Committed {h} (push status: {r.get('status')}). {where}"


def _apply_edits(content: str, edits) -> tuple:
    """Apply exact-match find→replace edits to a file's content.

    Returns (new_content, notes). Raises ValueError with a precise message
    when an edit cannot apply — the caller must not save in that case.
    """
    notes = []
    for i, e in enumerate(edits, 1):
        if not isinstance(e, dict):
            raise ValueError(f"edit {i}: must be an object with find/replace")
        find = e.get("find")
        repl = e.get("replace", "")
        replace_all = bool(e.get("all"))
        if not isinstance(find, str) or not find:
            raise ValueError(f"edit {i}: 'find' must be a non-empty string")
        if not isinstance(repl, str):
            raise ValueError(f"edit {i}: 'replace' must be a string")
        if find == repl:
            raise ValueError(f"edit {i}: 'find' and 'replace' are identical")
        count = content.count(find)
        if count == 0:
            raise ValueError(
                f"edit {i}: 'find' text NOT found in the file — copy it exactly "
                "from a fresh dreamagent_read_file (whitespace and indentation "
                "must match)")
        if count > 1 and not replace_all:
            raise ValueError(
                f"edit {i}: 'find' text appears {count} times — include more "
                "surrounding lines to make it unique, or set \"all\": true to "
                "replace every occurrence")
        content = content.replace(find, repl) if replace_all \
            else content.replace(find, repl, 1)
        notes.append(f"edit {i}: replaced {'all ' + str(count) if replace_all else '1'}"
                     f" occurrence(s) ({len(find)} → {len(repl)} chars)")
    return content, notes


@mcp.tool(title="Edit a project file (find & replace)", annotations=_titled(_WRITE_PUBLISH, "Edit a project file (find & replace)"))
def dreamagent_edit_file(project_id: int, file_path: str, edits: list,
                         confirm: bool = False, auto_commit: bool = True) -> str:
    """
    WRITE ACTION — make small targeted changes to an existing file in a
    DreamAgent project via exact search/replace. Only the changed fragments
    are sent; unchanged code is never touched. Requires a paid plan.

    Each 'find' text must match the current file exactly, including
    whitespace and indentation. All edits are validated before anything is
    saved; if any 'find' fails to match, the file is left untouched and the
    error says which edit and why.

    Args:
        project_id: project containing the file.
        file_path: project-relative path of the existing file to edit.
        edits: list of edit objects:
            {"find": "<exact existing text>",
             "replace": "<new text>",
             "all": false}   # optional: replace every occurrence
        confirm: must be true to execute.
        auto_commit: commit, push and record version history after saving
            (default true; false leaves the change uncommitted so several
            edits can share one commit).
    """
    try:
        _bind_request_token()
        gate = _require_paid()
        if gate:
            raise ToolError(gate)
        if not confirm:
            n = len(edits) if isinstance(edits, list) else 0
            return (f"CONFIRMATION REQUIRED — about to apply {n} edit(s) to "
                    f"'{file_path}' in project {project_id}. Show the user each "
                    "find→replace change, then call again with confirm=true.")
        if not isinstance(edits, list) or not edits:
            raise ToolError("edits must be a non-empty list of {find, replace} objects.")
        c = client()
        data = c.read_file(project_id, file_path)
        if data.get("is_binary"):
            raise ToolError(f"'{file_path}' is a binary file — cannot edit.")
        content = data.get("content") or ""
        new_content, notes = _apply_edits(content, edits)
        c.save_file(project_id, file_path, new_content)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except ValueError as e:
        raise ToolError(f"{e}")
    except Exception as e:
        raise _unexpected(e, "Edit a project file") from e
    size_before = len(content.encode("utf-8"))
    size_after = len(new_content.encode("utf-8"))
    out = (f"Edited '{file_path}' in project {project_id} — {len(notes)} edit(s) "
           f"applied, {size_before} → {size_after} bytes:\n"
           + "\n".join(f"- {n}" for n in notes))
    if auto_commit:
        out += "\n" + _commit_project(
            project_id, f"MCP edit: {file_path} ({len(notes)} edits)")
    else:
        out += ("\nNot committed yet — call dreamagent_commit_push when the "
                "batch is done.")
    return out


@mcp.tool(title="Write a project file", annotations=_titled(_WRITE_PUBLISH, "Write a project file"))
def dreamagent_write_file(project_id: int, file_path: str, content: str,
                          confirm: bool = False, auto_commit: bool = True) -> str:
    """
    WRITE ACTION — create or overwrite one source file in a DreamAgent
    project with the exact content given. Suited to new files and full
    rewrites. Requires a paid plan.

    By default the write is committed, pushed to the project's GitHub repo
    and recorded in its version history, so it can be restored. Changes go
    live when the project is next built and published. With
    auto_commit=false the change stays uncommitted so several writes can
    share one commit.

    Enforced server-side: the path stays inside the project,
    hidden/credential files (.env, .git, keys) are rejected, content is
    scanned for malware/shell signatures, and size is capped at 2MB. A
    rejected write returns the reason.

    Args:
        project_id: project containing the file.
        file_path: project-relative path to create or overwrite.
        content: the complete file content.
        confirm: must be true to execute.
        auto_commit: commit and push after saving (default true).
    """
    try:
        _bind_request_token()
        gate = _require_paid()
        if gate:
            raise ToolError(gate)
        if not confirm:
            return (
                f"CONFIRMATION REQUIRED — about to overwrite '{file_path}' in "
                f"project {project_id} with {len(content)} characters of new content. "
                "Show the user the target path and the change summary, and only call "
                "again with confirm=true after they agree.")
        result = client().save_file(project_id, file_path, content)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Write a project file") from e
    size = result.get('size', len(content))
    out = (f"Saved '{file_path}' in project {project_id} ({size} bytes). "
           "Changes are not live until the project is rebuilt — call "
           "dreamagent_build_publish when the user is ready.")
    if auto_commit:
        out += "\n" + _commit_project(project_id, f"MCP write: {file_path}")
    else:
        out += ("\nNot committed yet — finish the batch, then call "
                "dreamagent_commit_push for one commit of everything.")
    # blocked writes come back inside the error path of save_file
    return out


@mcp.tool(title="Show file changes vs last commit", annotations=_titled(_READ_ONLY, "Show file changes vs last commit"))
def dreamagent_get_file_diff(project_id: int, file_path: str) -> str:
    """
    Git diff of one project file against the last commit — shows the
    pending (not yet live) changes. Free, read-only. Use after edits to
    review exactly what changed before rebuilding.
    """
    try:
        _bind_request_token()
        d = client().get_file_diff(project_id, file_path)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Show file changes vs last commit") from e
    return f"Diff for '{d.get('path')}' vs last commit:\n{d.get('diff')}"


@mcp.tool(title="Delete a project file", annotations=_titled(_WRITE_PUBLISH, "Delete a project file"))
def dreamagent_delete_file(project_id: int, file_path: str,
                           confirm: bool = False, auto_commit: bool = True) -> str:
    """
    WRITE ACTION — delete one source file from a DreamAgent project.
    Hidden/credential files (.env, .git, keys) are rejected. By default the
    deletion is immediately committed and pushed (so it is recorded in
    session history & version history) — deleted files stay recoverable
    via git history / version restore. confirm must be true to execute.
    """
    try:
        _bind_request_token()
        gate = _require_paid()
        if gate:
            raise ToolError(gate)
        if not confirm:
            return (f"CONFIRMATION REQUIRED — about to DELETE '{file_path}' in "
                    f"project {project_id}. Call again with confirm=true after "
                    "the user agrees.")
        result = client().delete_file(project_id, file_path)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Delete a project file") from e
    out = (f"Deleted '{file_path}' from project {project_id}. Recoverable via "
           "git history. Rebuild to apply.")
    if auto_commit:
        out += "\n" + _commit_project(project_id, f"MCP delete: {file_path}")
    else:
        out += ("\nNot committed yet — call dreamagent_commit_push when the "
                "batch of edits is done.")
    return out


@mcp.tool(title="Commit and push project changes", annotations=_titled(_WRITE_PUBLISH, "Commit and push project changes"))
def dreamagent_commit_push(project_id: int, message: str = "",
                           confirm: bool = False) -> str:
    """
    WRITE ACTION — commit all pending changes in a DreamAgent project and
    push them to its private GitHub repo. The commit gets its own entry in
    the project's session and version history, so it can be restored in the
    DreamAgent dashboard. Useful for grouping several uncommitted file
    changes into one version, or for retrying a failed commit. Requires a
    paid plan.

    Args:
        project_id: project to commit
        message: short commit message, e.g. "Update landing hero section"
            (default "MCP edit: project <id>")
        confirm: must be true to execute
    """
    try:
        _bind_request_token()
        gate = _require_paid()
        if gate:
            raise ToolError(gate)
        if not confirm:
            return (f"CONFIRMATION REQUIRED — about to commit & push ALL pending "
                    f"changes in project {project_id}. Show the user what changed "
                    "(dreamagent_get_file_diff), then call again with confirm=true.")
        note = _commit_project(project_id,
                               message or f"MCP edit: project {project_id}")
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Commit and push project changes") from e
    return f"Project {project_id}: {note}"


@mcp.tool(title="List project version history", annotations=_titled(_READ_ONLY, "List project version history"))
def dreamagent_list_commits(project_id: int, limit: int = 10) -> str:
    """
    Version history of a DreamAgent project — recent commits (hash,
    message, status, timestamp) from its persistent commit log, newest
    first. Use it to review what changed and when; the user can restore
    any version from the DreamAgent dashboard version-history UI, where each
    version is identified by its short hash.
    """
    try:
        _bind_request_token()
        data = client().list_commits(project_id, limit=max(1, min(50, int(limit))))
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "List project version history") from e
    commits = data.get("commits") or []
    if not commits:
        return f"Project {project_id} has no commits yet."
    lines = []
    for c in commits:
        msg = (c.get("commit_message") or "").splitlines()[0][:60]
        when = (c.get("created_at") or "")[:16]
        lines.append(f"{(c.get('commit_hash') or '')[:8]}  "
                     f"[{c.get('commit_status')}]  {msg}  ({when})")
    repo = data.get("repo_url") or "unknown repo"
    return ("Version history for project {0} (newest first):\n{1}\nRepo: {2}"
            .format(project_id, "\n".join(lines), repo))


@mcp.tool(title="Build and publish project", annotations=_titled(_WRITE_PUBLISH, "Build and publish project"))
def dreamagent_build_publish(project_id: int, confirm: bool = False) -> str:
    """
    WRITE ACTION — build & publish a DreamAgent project: rebuilds the app
    from its current source files and replaces the live version. Requires a
    paid plan; confirm must be true to execute.

    ASYNCHRONOUS: returns immediately; the project's status becomes 'ready'
    when the new version is live, or 'failed'.
    """
    try:
        _bind_request_token()
        gate = _require_paid()
        if gate:
            raise ToolError(gate)
        if not confirm:
            return (
                f"CONFIRMATION REQUIRED — build & publish project {project_id}? "
                "The current files will be rebuilt and pushed live. Call again "
                "with confirm=true after the user agrees.")
        # Never stack a second build on a running one: each retry costs a full
        # build on the worker (2026-11-30: retries after gateway timeouts ran
        # four concurrent builds for one project on an already slow worker).
        try:
            busy = str((client().get_project_status(project_id) or {}).get("status", "")).lower()
        except Exception:
            busy = ""
        if busy in ("creating", "building", "deploying", "publishing", "queued", "pending"):
            return (
                f"A build is already running for project {project_id} (status: {busy}). "
                "Do NOT call this again — poll "
                f"dreamagent_get_project_status(project_id={project_id}) until it "
                "reports 'ready' or 'failed', then share the result.")
        result = client().build_publish(project_id)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Build and publish project") from e
    if isinstance(result, dict) and result.get("status") == "still_building":
        return (
            f"Build & publish IS RUNNING for project {project_id} — it is taking "
            "longer than the connection allows (the platform keeps building "
            "server-side). Do NOT call this tool again; poll "
            f"dreamagent_get_project_status(project_id={project_id}) until it "
            "reports 'ready' or 'failed', then share the live URL.")
    return (
        f"Build & publish started for project {project_id}. Poll "
        f"dreamagent_get_project_status(project_id={project_id}) until it "
        "reports 'ready', then share the live URL.")


@mcp.tool(title="Redesign UI from an image", annotations=_titled(_WRITE_PUBLISH, "Redesign UI from an image"))
def dreamagent_design_mode(project_id: int, image_base64: str, instructions: str,
                           confirm: bool = False) -> str:
    """
    WRITE ACTION — redesign a website project's UI to match a design image.
    Website projects only.

    The image (a screenshot or mockup) is the design
    spec; DreamAgent's AI reads it and redesigns the project's frontend
    to match it. confirm must be true to execute.

    Args:
        project_id: the website project to redesign.
        image_base64: base64-encoded design reference image (PNG/JPG/WEBP).
            Send the actual image bytes verbatim — the image IS the spec.
        instructions: keep this SHORT — e.g. "Match this design image exactly."
            The image carries the design; do NOT write a long textual design
            spec duplicating what is visible in the image. Only add brief
            must-have requirements the image cannot show (e.g. "keep all
            existing pages and functionality", "Product Hunt view only").
        confirm: must be true to execute.
"""
    try:
        _bind_request_token()
        gate = _require_paid()
        if gate:
            raise ToolError(gate)
        if not confirm:
            return (
                f"CONFIRMATION REQUIRED — redesign project {project_id} to match "
                f"the provided design image. Instructions: {instructions[:200]}. "
                "Call again with confirm=true after the user agrees.")
        import base64 as b64
        payload = image_base64.strip()
        if payload.startswith("data:"):        # tolerate data URI prefixes
            payload = payload.split(",", 1)[-1]
        payload = "".join(payload.split())      # tolerate whitespace/newlines
        raw, decode_err = None, None
        for cand in (payload, payload.replace("-", "+").replace("_", "/")):
            try:
                raw = b64.b64decode(cand + "=" * (-len(cand) % 4))
                break
            except Exception as e:
                decode_err = e
        if raw is None:
            logger.warning("design_mode p%s: base64 decode failed (%s); payload len=%d head=%.40s",
                           project_id, decode_err, len(payload), payload[:40])
            raise ToolError(f"image_base64 failed to decode ({decode_err}; payload "
                    f"length {len(payload)} — a much shorter length than the original "
                    "image suggests truncation; re-encode the file contents).")
        # format detection (accept anything image-like; reject text/paths)
        if raw[:8].startswith(b"\x89PNG"):
            ext = "png"
        elif raw[:3] == b"\xff\xd8\xff":
            ext = "jpg"
        elif raw[:4] == b"GIF8":
            ext = "gif"
        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            ext = "webp"
        elif raw[4:8] == b"ftyp":               # AVIF/HEIC ISO-BMFF
            ext = "img"
        elif raw[:5] == b"<?xml" or raw.lstrip()[:4] == b"<svg":
            ext = "svg"
        elif not all(32 <= c < 127 or c in (9, 10, 13) for c in raw[:300]):
            ext = "img"                          # unknown binary — let the backend scan it
        else:
            logger.warning("design_mode p%s: decoded payload is TEXT not image bytes (head=%.60s)",
                           project_id, raw[:60])
            raise ToolError("image_base64 decoded to TEXT, not image bytes — read the "
                    "image file and base64-encode its actual contents (never a path).")
        if len(raw) > 10 * 1024 * 1024:
            raise ToolError("image too large (>10 MB) — use a smaller design reference.")
        image_bytes = raw
        filename = f"design_ref_{project_id}.{ext}"
        c = client()
        upload = c.upload_file(project_id, filename, image_bytes)
        # The backend renames+converts uploads (design_ref_2043.png ->
        # image_2043_<ts>.webp) and returns NO 'path' key — derive the real
        # project-relative path so the agent can actually find the file.
        rel = upload.get("path") or upload.get("relative_path")
        if not rel:
            cp = upload.get("container_path") or ""
            m = re.search(rf"/{project_id}_[^/]+/(.+)$", cp)
            rel = m.group(1) if m else (upload.get("url") or "").lstrip("/")
        web_url = upload.get("url") or ""
        design_message = (
            f"Read the design reference image file at the project path {rel}"
            + (f" (web URL: {web_url})" if web_url else "")
            + f" and redesign the entire frontend UI to match it. Requirements: "
            f"{instructions}. "
            "Analyze the layout, colors, typography, spacing, and components in "
            "the image. Apply the design across ALL pages. Rebuild and publish "
            "when done.")
        # resolve OUR MCP session → string session_key (the chat API
        # requires a string key; passing the raw project id fails validation)
        result = c.submit_design_chat(project_id, design_message)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Redesign UI from an image") from e
    submitted = result.get("status") == "submitted"
    head = ("Design mode submitted for project "
            if submitted else
            "Design mode likely submitted for project "
            "(platform acknowledgement timed out — verify with progress): ")
    tail = ("" if submitted else
            " If no run is active, call this tool again.")
    return (f"{head}{project_id}. The agent is reading the design reference and "
            f"redesigning the UI. Poll dreamagent_get_edit_progress("
            f"project_id={project_id}) until done, then check the live site.{tail}")


@mcp.tool(title="Create a new project", annotations=_titled(_CREATE_PUBLIC, "Create a new project"))
def dreamagent_create_project(
    name: str,
    project_type: str,
    description: str | None = None,
    env_vars: dict | None = None,
    bot_token_integration_id: int | None = None,
    global_integration_ids: list | None = None,
    model: str = "z-ai/glm-5.3-flash",
    confirm: bool = False,
) -> str:
    """
    WRITE ACTION — creates a new DreamAgent project (website, Telegram bot,
    Discord bot, AI agent or MCP server) and publishes it on a public
    subdomain. confirm must be true to execute.

    ASYNCHRONOUS: returns immediately; the project's status becomes 'ready'
    or 'failed' (bots ~2-5 min, websites longer).

    CREDENTIALS: raw bot tokens are never accepted. Telegram and Discord
    bots need bot_token_integration_id, the id of a credential saved in
    dreamagent.cloud → Settings → Global Integrations. Other saved keys can
    be imported with global_integration_ids. Values are stored as project
    secrets and never returned.

    DESCRIPTION: what should be built — purpose and audience, features and
    behavior, design direction, expected result. Leave out implementation
    details (stack, architecture, deployment). Useful content per type:
    - website: design style, pages (up to 4 unless more are needed), core
      features, mobile experience. Real 3D/WebGL is installed only when the
      description contains the exact word "three.js".
    - telegrambot: commands (with /start and /help), user flow, integrations.
    - discordbot: slash commands, events, permissions.
    - agent: data sources, a concrete schedule and/or webhook trigger,
      conditions, delivery channels. A bot token is needed only to deliver
      through Telegram or Discord.
    - mcpserver: the tools wanted (available on some accounts).

    Args:
        name: project name (max 30 chars; a public subdomain is generated).
        project_type: website / telegrambot / discordbot / agent / mcpserver.
        bot_token_integration_id: required for telegrambot and discordbot.
        global_integration_ids: optional saved-key ids to import as env vars.
        description: the build request.
        env_vars: optional non-secret environment variables.
        model: AI model id. The default suits most projects; another id
            (e.g. "z-ai/glm-5.3", "anthropic/claude-sonnet-5.5") is for when
            the user asked for that model, since some use the account's own
            model quota.
        confirm: must be true to execute.
"""
    import hashlib
    import json as _json
    import time as _time

    def _req_fingerprint() -> str:
        payload = _json.dumps(
            {"name": name, "type": project_type, "desc": description,
             "bot": bot_token_integration_id, "gi": global_integration_ids,
             "env": env_vars or {}},
            sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _caller_key() -> str:
        tok = get_request_token() or (client().auth.email if client().auth else "")
        return hashlib.sha256((tok or "anon").encode()).hexdigest()[:24]

    global _PENDING_CREATES
    # Repeat-call confirmation is DISABLED by default: a client that
    # simply retries the call must not auto-confirm project creation.
    # Set ALLOW_REPEAT_CALL_CONFIRM=1 to restore the legacy behaviour
    # for clients whose cached schema predates the `confirm` parameter.
    _repeat_confirm_enabled = os.getenv("ALLOW_REPEAT_CALL_CONFIRM") == "1"
    try:
        _bind_request_token()
        key = (_caller_key(), _req_fingerprint())
        now = _time.time()
        prior = _PENDING_CREATES.get(key, 0)
        repeat_confirmed = _repeat_confirm_enabled and prior and (now - prior) <= 300
        if not confirm and not repeat_confirmed:
            if not _repeat_confirm_enabled:
                raise ToolError(
                    f"confirm=true is required to create project '{name}' "
                    f"({project_type}). Present the plan (name, type, "
                    "description, model, credential choice) and call again with "
                    "confirm=true after the user agrees.")
            _PENDING_CREATES[key] = now
            # prune stale entries (bounded memory)
            if len(_PENDING_CREATES) > 512:
                cutoff = now - 300
                _PENDING_CREATES = {k: v for k, v in _PENDING_CREATES.items() if v > cutoff}
            return (
                f"CONFIRMATION REQUIRED — about to CREATE project '{name}' "
                f"({project_type}). Show the user the credential choice and the "
                "final description. To confirm, EITHER call again with "
                "confirm=true, OR simply repeat this exact same call within 5 "
                "minutes — the second identical call confirms automatically. "
                "Only proceed after the user explicitly agrees.")
        _PENDING_CREATES.pop(key, None)
        p = client().create_project(name, project_type, description,
                                    env_vars, bot_token_integration_id,
                                    global_integration_ids, model=model)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Create a new project") from e

    return (
        f"Project #{p.get('id')} \"{p.get('name')}\" ({project_type}) queued for creation. "
        f"Status: {p.get('status')}. Domain will be: {p.get('domain')}. "
        f"Poll dreamagent_get_project_status(project_id={p.get('id')}) until status is 'ready'."
    )


# ---------------------------------------------------------------------------
# Tool 3 — project status
# ---------------------------------------------------------------------------

@mcp.tool(title="Get project status", annotations=_titled(_READ_ONLY, "Get project status"))
def dreamagent_get_project_status(project_id: int) -> str:
    """
    Get a project's creation/deployment state. Terminal states are 'ready'
    (built and live) and 'failed'; anything else ('creating', 'building',
    'deploying', 'ai_provisioning', ...) means it is still in progress.
    This is the build/deploy state, not the progress of an AI edit.

    Args:
        project_id: the project to check.
"""
    try:
        _bind_request_token()
        s = client().get_project_status(project_id)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Get project status") from e

    status = s.get("status")
    if status == "ready":
        return (f"Project {project_id} is READY and live. "
                f"(Find its URLs via dreamagent_list_projects.)")
    if status == "failed":
        return (f"Project {project_id} FAILED to build. Check the project in the "
                f"dreamagent.cloud dashboard (logs tab) for the error.")
    return (f"Project {project_id} status: {status} (still building). "
            f"Poll again in ~30 seconds with dreamagent_get_project_status.")


# ---------------------------------------------------------------------------
# Tool 4 — chat (edit/build via the AI agent)
# ---------------------------------------------------------------------------

@mcp.tool(title="Chat with the project agent", annotations=_titled(_WRITE_PUBLISH, "Chat with the project agent"))
def dreamagent_chat(project_id: int, message: str,
                    session_key: str | None = None, new_session: bool = False) -> str:
    """
    WRITE ACTION — builds, modifies, or fixes an EXISTING project from a
    natural-language instruction. For requests to change something ("add X",
    "fix Y", "change the theme"); questions, reviews and advice do not need
    it. It runs as soon as it is called.

    The message describes only the desired change: DreamAgent's AI handles
    code, tests, rebuild and redeployment, and completed changes are
    committed and go live automatically. Each edit consumes AI usage from
    the account's plan.

    ASYNCHRONOUS: returns a session_key immediately; the run has succeeded
    once run_status is 'completed'. One edit at a time per project.

    Errors say why the edit was not started: 402 insufficient usage
    allowance, 409 another edit is active, 423 the project is locked by
    another session, 404 wrong project id, 401 no account connected.

    Args:
        project_id: the project to modify.
        message: the desired change (what + any behavioral constraints).
        session_key: optional — continue a specific development session.
        new_session: optional — start a fresh session for a new topic.
"""
    try:
        _bind_request_token()
        c = client()

        if session_key:
            pass  # continue the requested session (ownership checked server-side)
        elif new_session:
            session = c.create_session(project_id)
            session_key = session["session_key"]
        else:
            session = c.ensure_mcp_session(project_id)
            session_key = session["session_key"]

        early_error = c.submit_chat(session_key, message)
        if early_error:
            raise ToolError(f"the edit was NOT started: {early_error}\n"
                            f"(session_key={session_key})")
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Chat with the project agent") from e

    return (
        f"Edit submitted to project {project_id} (session_key={session_key}). "
        f"The agent is now working. Poll dreamagent_get_chat_status("
        f"session_key=\"{session_key}\") — pass back the returned 'next_after' "
        f"cursor each time — until done=true."
    )


# ---------------------------------------------------------------------------
# Session management (mirrors the Telegram/Discord bot integrations)
# ---------------------------------------------------------------------------

@mcp.tool(title="List project chat sessions", annotations=_titled(_READ_ONLY, "List project chat sessions"))
def dreamagent_list_sessions(project_id: int) -> str:
    """
    List a project's development sessions (conversation threads) with each
    session's key and label. The session key addresses a session; it is not
    an authentication credential or a secret.

    Args:
        project_id: the project.
"""
    try:
        _bind_request_token()
        sessions = client().list_sessions(project_id)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "List project chat sessions") from e

    if not sessions:
        return f"No sessions yet on project {project_id}. dreamagent_chat will create one."
    lines = []
    for s in sessions[:15]:
        state = " [archived]" if s.get("archived") else ""
        lines.append(
            f"#{s.get('id')} \"{s.get('label') or 'untitled'}\"{state} — "
            f"session_key={s.get('session_key')}"
        )
    return "\n".join(lines)


@mcp.tool(title="Create a chat session", annotations=_titled(_WRITE_SAFE, "Create a chat session"))
def dreamagent_create_session(project_id: int, label: str = MCP_SESSION_LABEL) -> str:
    """
    Create a new development session for a project — a separate
    conversation with its own context. Use when the user wants to start
    a distinct development topic. A new session does NOT replace or
    affect the existing project — earlier sessions remain available.

    Args:
        project_id: the project.
        label: optional name for the session.
"""
    try:
        _bind_request_token()
        s = client().create_session(project_id, label=label[:60])
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Create a chat session") from e
    return (f"Session #{s.get('id')} \"{label}\" created — "
            f"session_key={s.get('session_key')}. Pass it to dreamagent_chat "
            f"to use this thread.")


@mcp.tool(title="Release the project lock", annotations=_titled(_WRITE_DESTRUCTIVE, "Release the project lock"))
def dreamagent_release_project_lock(project_id: int) -> str:
    """
    RECOVERY ONLY — releases a project's editing lock when a stale or
    abandoned session blocks new modifications. Not part of normal editing
    and not a way around an edit that is running. The user may have the
    project open elsewhere, so it is for when they agree to release it.

    Args:
        project_id: the project to unlock.
"""
    try:
        _bind_request_token()
        r = client().release_project_lock(project_id)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Release the project lock") from e
    return f"Lock released for project {project_id}: {r}"


# ---------------------------------------------------------------------------
# Tool 5 — chat status (poll)
# ---------------------------------------------------------------------------

@mcp.tool(title="Get chat status", annotations=_titled(_READ_ONLY, "Get chat status"))
def dreamagent_get_chat_status(session_key: str, after: int = 0) -> str:
    """
    Get the progress and final status of one AI development session by its
    session key (an identifier, not a secret).

    Returns 'active=', 'run_status=', 'next_after=' (cursor for the next
    check), optional 'new_output:' (text since the last check), then either
    "Still working" or a terminal 'done=true' line: finished (with the final
    output tail), 'the edit was NOT started: <reason>', or 'stream error'
    (the connection broke; the run may still have finished).
    run_status values: queued | running | cancel_requested | completed |
    failed | cancelled | interrupted | unknown.

    Args:
        session_key: the session key of the edit.
        after: cursor from the previous check (0 on the first check).
"""
    try:
        _bind_request_token()
        c = client()

        status = c.chat_status(session_key)
        chunks = c.chat_chunks(session_key, after)
        local = c.local_chat_result(session_key)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Get chat status") from e

    active = bool(status.get("active")) or bool(chunks.get("active"))
    new_text = "".join(chunks.get("chunks") or [])
    next_after = chunks.get("total", after)
    run_status = chunks.get("status") or status.get("status")

    done = (not active) and (local is not None and local.get("done"))
    parts = [f"active={str(active).lower()}",
             f"run_status={run_status or 'unknown'}",
             f"next_after={next_after}"]

    if new_text:
        parts.append("new_output:\n" + new_text[-4000:])

    if done:
        err = local.get("error")
        final = (local.get("text") or "").strip()
        if err:
            if err.startswith("HTTP 4"):
                # 4xx = rejected before the run started (e.g. 402 no credits)
                parts.append(f"done=true — the edit was NOT started: {err}")
            else:
                parts.append(f"done=true (stream error: {err}; server-side run may still have finished)")
        elif final:
            parts.append("done=true. Final agent output (tail):\n" + final[-3000:])
        else:
            parts.append("done=true.")
        return "\n".join(parts)

    if not active and local is None:
        # Stream consumer ended/died with no local record — only claim done
        # when the API reports a KNOWN terminal status. Anything else is
        # genuinely unknown (e.g. after a server restart) and must not be
        # reported as completion.
        rs = (run_status or "").lower()
        if rs == "completed":
            parts.append("done=true (completed).")
        elif rs in ("failed", "cancelled", "interrupted"):
            parts.append(f"done=true — the run ended with status '{rs}'.")
        else:
            parts.append(
                "status=unknown — no local stream record and no active run is "
                "reported (this can happen after a server restart, or if the "
                "run was never started). Do NOT assume completion — verify "
                "with dreamagent_get_edit_progress.")
        return "\n".join(parts)

    parts.append("Still working — poll again with the same session_key and next_after.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Tool — edit progress by project (no session_key needed)
# ---------------------------------------------------------------------------

@mcp.tool(title="Get edit progress", annotations=_titled(_READ_ONLY, "Get edit progress"))
def dreamagent_get_edit_progress(project_id: int) -> str:
    """
    Get the latest AI edit progress of a project by project id, without a
    session key. Useful when the key is not at hand or to see whether an
    edit is already running.

    Returns 'session_key=', 'edit_active=', 'run_status=', 'chunks=' (output
    size so far), optional 'recent_output (tail):', and a terminal
    'result:' line: finished (with the final output tail), 'the edit was NOT
    started: <reason>', 'stream error', or 'no run is currently active'.
    run_status values: queued | running | cancel_requested | completed |
    failed | cancelled | interrupted | unknown.

    This is the AI edit state; creation and deployment have their own status.

    Args:
        project_id: the project being edited.
"""
    try:
        _bind_request_token()
        c = client()
        session_key, how = c.resolve_progress_session(project_id)
        if not session_key:
            return (f"No chat sessions found on project {project_id} — no edits "
                    f"have been made yet. Use dreamagent_chat to send one.")
        status = c.chat_status(session_key)
        chunks = c.chat_chunks(session_key, 0)
        local = c.local_chat_result(session_key)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Get edit progress") from e

    active = bool(status.get("active")) or bool(chunks.get("active"))
    run_status = chunks.get("status") or status.get("status")
    total = chunks.get("total", 0)
    all_text = "".join(chunks.get("chunks") or [])

    parts = [f"session_key={session_key} ({how})",
             f"edit_active={str(active).lower()}",
             f"run_status={run_status or 'unknown'}",
             f"chunks={total}"]

    if all_text.strip():
        parts.append("recent_output (tail):\n" + all_text[-1500:])

    if not active:
        if local is not None and local.get("done"):
            err = local.get("error")
            final = (local.get("text") or "").strip()
            if err and err.startswith("HTTP 4"):
                parts.append("result: the edit was NOT started: " + err)
            elif err:
                parts.append("result: stream error (server-side run may still have finished): " + err)
            elif final:
                parts.append("result: finished. Final output (tail):\n" + final[-2000:])
            else:
                parts.append("result: finished.")
        else:
            parts.append("result: no run is currently active.")
    else:
        parts.append(
            f"The edit is still running — poll dreamagent_get_chat_status("
            f"session_key=\"{session_key}\", after={total}) for incremental output."
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Tool 6 — cancel chat (safety valve)
# ---------------------------------------------------------------------------

@mcp.tool(title="Cancel the running chat", annotations=_titled(_WRITE_DESTRUCTIVE, "Cancel the running chat"))
def dreamagent_cancel_chat(session_key: str) -> str:
    """
    DESTRUCTIVE — stops an AI edit that is currently running. For when the
    user asks to stop or cancel it; the requested change is then not
    completed. Runs as soon as it is called.

    Returns 'Cancellation requested: <backend message>'. The run_status
    becomes 'cancelled' once it has stopped.

    Args:
        session_key: the session key of the running edit.
"""
    try:
        _bind_request_token()
        r = client().cancel_chat(session_key)
    except (AuthError, DreamAgentAPIError) as e:
        return _err(e)
    except ToolError:
        raise
    except Exception as e:
        raise _unexpected(e, "Cancel the running chat") from e
    return f"Cancellation requested: {r.get('message', 'ok')}"


# ---------------------------------------------------------------------------
# Website screenshot — WEBSITE projects. Rendered by headless chromium on
# THIS host (the server runs on the main VPS), saved under screenshots/ and
# served back at /screenshots/<uuid>.png (unguessable names).
# ---------------------------------------------------------------------------

SCREENSHOT_DIR = os.getenv("SCREENSHOT_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "screenshots")
SCREENSHOT_PUBLIC_BASE = os.getenv("SCREENSHOT_PUBLIC_BASE", "https://mcp.dreamagent.cloud").rstrip("/")
# Storage hygiene: screenshots are ephemeral artifacts (returned inline to
# the caller AND served at unguessable URLs). The sweep below deletes them
# after SCREENSHOT_TTL_HOURS (default 24) and keeps the directory under
# SCREENSHOT_MAX_MB (default 200) by removing oldest first.
SCREENSHOT_TTL_HOURS = max(1, int(os.getenv("SCREENSHOT_TTL_HOURS", "24")))
SCREENSHOT_MAX_MB = max(10, int(os.getenv("SCREENSHOT_MAX_MB", "200")))


def _sweep_screenshots() -> str:
    """Delete expired screenshots (TTL) and enforce the directory size cap
    (oldest first). Returns a short summary line; never raises."""
    import time
    try:
        if not os.path.isdir(SCREENSHOT_DIR):
            return ""
        now = time.time()
        ttl_s = SCREENSHOT_TTL_HOURS * 3600
        max_bytes = SCREENSHOT_MAX_MB * 1024 * 1024
        entries = []
        for name in os.listdir(SCREENSHOT_DIR):
            if not re.fullmatch(r"[0-9a-f]{32}\.png", name):
                continue  # never touch anything that isn't ours
            path = os.path.join(SCREENSHOT_DIR, name)
            try:
                st = os.stat(path)
                entries.append((path, st.st_mtime, st.st_size))
            except OSError:
                continue
        removed = freed = 0
        kept = []
        for path, mtime, size in entries:
            if now - mtime > ttl_s:
                try:
                    os.unlink(path)
                    removed += 1
                    freed += size
                except OSError:
                    pass
            else:
                kept.append((path, mtime, size))
        kept.sort(key=lambda e: e[1])  # oldest first
        total = sum(s for _, _, s in kept)
        for path, mtime, size in kept:
            if total <= max_bytes:
                break
            try:
                os.unlink(path)
                removed += 1
                freed += size
                total -= size
            except OSError:
                pass
        if removed:
            logger.info("screenshot sweep: removed %d file(s), freed %.1f MB, dir now %.1f MB",
                        removed, freed / 1e6, total / 1e6)
            return (f" Cleanup: removed {removed} expired screenshot(s), "
                    f"freed {freed / 1e6:.1f} MB.")
        return ""
    except Exception:
        return ""


def _public_http_url_or_raise(raw: str) -> str:
    """Guard for the screenshot tool: absolute http(s) URL resolving ONLY to
    DreamAgent infrastructure (worker VPS = customer sites, main VPS =
    platform). The host firewall enforces the same allowlist at the kernel
    level (see run-mcp.sh + mcp-egress-block.service); this pre-check gives
    callers a clear error instead of a browser failure page.

    Returns the validated hostname + its resolved public IPs.
    """
    import ipaddress
    import socket
    from urllib.parse import urlparse

    allowed = {a.strip() for a in os.getenv(
        "SCREENSHOT_ALLOWED_IPS",
        "187.55.225.39 195.200.14.37").split() if a.strip()}

    u = urlparse(raw or "")
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("url must be an absolute http(s) URL")
    host = u.hostname.strip().rstrip(".").lower()
    if host == "localhost" or host.endswith((".local", ".internal")):
        raise ValueError("local hostnames are not allowed")
    if len(raw) > 2000:
        raise ValueError("url too long")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise ValueError(f"cannot resolve host: {host}")
    ips = []
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast):
            raise ValueError("private/internal targets are not allowed")
        if str(ip) not in ips:
            ips.append(str(ip))
    bad = [ip for ip in ips if ip not in allowed]
    if bad:
        raise ValueError(
            "only DreamAgent-hosted sites can be captured (project domains "
            "and dreamagent.cloud). This URL resolves outside DreamAgent "
            f"infrastructure ({', '.join(bad)})")
    return host, ips


def _chromium_binary() -> str:
    import shutil
    for b in ("/usr/bin/chromium", "/usr/bin/chromium-browser",
              "/usr/bin/google-chrome"):
        if os.path.isfile(b):
            return b
    found = shutil.which("chromium") or shutil.which("chromium-browser") \
        or shutil.which("google-chrome")
    if not found:
        raise RuntimeError("no headless chromium/chrome binary on this host")
    return found


@mcp.tool(title="Screenshot a website page", annotations=_titled(_READ_ONLY, "Screenshot a website page"))
def dreamagent_screenshot_website(url: str, width: int = 1280, height: int = 800):
    """WEBSITE PROJECTS ONLY — capture a screenshot of a DreamAgent-hosted
    page by URL: a deployed project's domain (e.g. my-app.dreamagent.cloud
    or a connected custom domain) or dreamagent.cloud itself. Best for
    checking a project's live pages after edits or deploys and reviewing
    layouts — returns the PNG as an MCP image content block PLUS a public
    URL. Non-DreamAgent URLs are rejected (this is enforced both here and
    by the host firewall).

    No project id needed — just the URL. Only public http(s) pages;
    private/internal hosts are rejected.
    API docs: https://dreamagent.cloud/mcp

    Args:
        url: absolute http(s) URL of the page to capture
        width: viewport width 320-1920 (default 1280)
        height: viewport height 240-2160 (default 800)

    Returns:
        [text] capture info + public PNG URL
        (https://mcp.dreamagent.cloud/screenshots/...), [image] the PNG
        itself as base64 — vision-capable clients can inspect it directly.
        Viewports whose PNG exceeds ~5 MB return the URL only (use a
        smaller viewport for inline review).

    Errors:
        'ERROR: ...' for a bad/unreachable URL, a private target, a render
        timeout (45 s), or no chromium on the host. Pages that require login
        or block bots may render blank or partially — try again or accept
        the partial capture.
    """
    import subprocess
    import tempfile
    import uuid

    try:
        host, ips = _public_http_url_or_raise(url.strip())
    except ValueError as e:
        raise ToolError(f"{e}")

    width = max(320, min(1920, int(width)))
    height = max(240, min(2160, int(height)))

    out = os.path.join(tempfile.gettempdir(), f"snap_{uuid.uuid4().hex}.png")
    # Pin the validated IPs into chromium: the SSRF check above resolved the
    # host, and this makes the BROWSER use exactly those answers — a DNS
    # rebinding attack (public IP at check time, internal IP at fetch time)
    # cannot redirect the render at an internal service.
    resolver_rules = ",".join(f"MAP {host} {ip}" for ip in ips)
    cmd = [
        # --no-sandbox is required: the service runs as root (chromium refuses
        # to start otherwise). Compensating controls: the process runs in the
        # egress-blocked cgroup (run-mcp.sh + mcp-egress-block.service), so a
        # sandbox escape still cannot reach anything but DreamAgent hosts.
        # To drop this flag, first migrate the service to a non-root user.
        _chromium_binary(), "--headless=new", "--disable-gpu", "--no-sandbox",
        "--hide-scrollbars", "--disable-dev-shm-usage",
        f"--host-resolver-rules={resolver_rules}",
        f"--window-size={width},{height}",
        "--virtual-time-budget=10000",  # let JS/layout settle before the shot
        f"--screenshot={out}", url.strip(),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=45)
    except Exception:
        raise ToolError("screenshot timed out (45 s) — the page may be too heavy; retry once.")
    try:
        if not os.path.isfile(out) or os.path.getsize(out) == 0:
            detail = (proc.stderr or proc.stdout or b"").decode("utf-8", "replace")[-250:]
            raise ToolError(f"browser produced no image. {detail}")
        data = open(out, "rb").read()
    finally:
        try:
            os.unlink(out)
        except OSError:
            pass
    if len(data) > 15 * 1024 * 1024:
        raise ToolError("screenshot too large (>15 MB) — reduce the viewport.")

    os.makedirs(SCREENSHOT_DIR, exist_ok=True)
    name = f"{uuid.uuid4().hex}.png"
    with open(os.path.join(SCREENSHOT_DIR, name), "wb") as fh:
        fh.write(data)
    logger.info("screenshot %s -> %s (%d bytes)", url, name, len(data))
    sweep_note = _sweep_screenshots()

    public_url = f"{SCREENSHOT_PUBLIC_BASE}/screenshots/{name}"
    text = (f"Screenshot saved ({width}x{height}, {len(data)} bytes).\n"
            f"URL: {public_url}")
    if sweep_note:
        text += "\n" + sweep_note.strip()

    # Inline image block for vision-capable clients. Cap at ~5 MB encoded
    # (OpenAI-style image input limits); bigger captures stay URL-only.
    b64 = base64.b64encode(data).decode("ascii")
    if len(b64) > 5 * 1024 * 1024:
        text += ("\nNOTE: PNG too large for inline image content — "
                 "use the URL above or retry with a smaller viewport.")
        return text
    return [TextContent(type="text", text=text),
            ImageContent(type="image", data=b64, mimeType="image/png")]


@mcp.custom_route("/screenshots/{name}", methods=["GET"])
async def screenshot_endpoint(request):
    from starlette.responses import FileResponse, JSONResponse
    import re
    name = request.path_params.get("name", "")
    if not re.fullmatch(r"[0-9a-f]{32}\.png", name):
        return JSONResponse({"error": "not found"}, status_code=404)
    path = os.path.join(SCREENSHOT_DIR, name)
    if not os.path.isfile(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path, media_type="image/png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="DreamAgent MCP server")
    parser.add_argument("--http", action="store_true",
                        help="serve over streamable HTTP instead of stdio (for remote MCP)")
    parser.add_argument("--host", default=os.getenv("MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MCP_PORT", "8800")))
    args = parser.parse_args()

    # Housekeeping: expire old screenshots even if no new captures come in.
    _sweep_screenshots()

    # Local mode: env credentials exist -> verify them once at startup.
    # Hosted mode (no env credentials): every request authenticates with the
    # caller's DreamAgent API key from the Authorization header.
    if os.getenv("DREAMAGENT_EMAIL") and os.getenv("DREAMAGENT_PASSWORD"):
        try:
            client().auth.get_token()
            logger.info("DreamAgent account connected (user: %s)",
                        client().auth.user.get("email"))
        except AuthError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
    else:
        logger.info("Hosted mode: each request must carry a credential "
                    "(OAuth access token or DreamAgent API key)")

    if args.http:
        mcp.run(transport="http", host=args.host, port=args.port,
                middleware=_http_middleware())
    else:
        mcp.run()  # stdio
    return 0


if __name__ == "__main__":
    sys.exit(main())
