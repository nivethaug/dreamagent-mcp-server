<div align="center">

# DreamAgent MCP

**Turn natural-language requests into deployed applications.**

Connect ChatGPT, Claude, or any MCP client to [DreamAgent](https://dreamagent.cloud) —
build websites, Telegram bots, Discord bots and schedulers from a conversation,
watch them go live, then keep iterating.

`streamable-http` · OAuth 2.1 + PKCE · 24 tools · Python / [FastMCP](https://gofastmcp.com)

</div>

---

## What DreamAgent does

[DreamAgent](https://dreamagent.cloud) is an AI app-builder platform: you describe
what you want, its agent writes the code, runs the tests, rebuilds, redeploys to
production and commits to git — automatically. This MCP server exposes that
power to your AI chat, so:

> **You:** "Create a Telegram bot called WeatherBot — token `123:ABC` — it replies
> with the weather when I send a city name."
>
> **ChatGPT:** creates it → polls → *"WeatherBot is live."*
>
> **You:** "Add a /forecast command for 5-day forecasts."
>
> **ChatGPT:** sends the edit → the agent codes, tests, redeploys → done.

## Tools

| Tool | What it does |
|---|---|
| `dreamagent_list_projects` | List your projects (id, type, status, domain) |
| `dreamagent_create_project` | Create a website / Telegram bot / Discord bot / agent project |
| `dreamagent_get_project_status` | Poll a build until `ready` / `failed` |
| `dreamagent_chat` | Send a build/edit/debug instruction to the project's AI agent |
| `dreamagent_get_chat_status` | Poll an edit run (incremental output) |
| `dreamagent_get_edit_progress` | Edit progress by project — no session key needed |
| `dreamagent_list_sessions` | List conversation threads per project |
| `dreamagent_create_session` | Start a fresh topic thread |
| `dreamagent_cancel_chat` | Cancel a running edit |
| `dreamagent_release_project_lock` | Last-resort unlock (confirm first) |
| `dreamagent_list_files` | List the project file tree |
| `dreamagent_read_file` | Read one project source file |
| `dreamagent_edit_file` | Targeted find → replace edits to an existing file (preferred for edits) |
| `dreamagent_write_file` | Create / overwrite a file (confirm-gated, new files & full rewrites) |
| `dreamagent_get_file_diff` | Pending changes vs last commit |
| `dreamagent_delete_file` | Delete a file (confirm-gated) |
| `dreamagent_commit_push` | Commit + push all pending changes as one version (or retry a failed commit) |
| `dreamagent_list_commits` | Version history (hash, message, status) — restorable in the dashboard |
| `dreamagent_build_publish` | Rebuild and publish the project (confirm-gated) |
| `dreamagent_design_mode` | Upload a design image → agent redesigns the UI to match it |
| `dreamagent_screenshot_website` | Screenshots DreamAgent-hosted sites only (allowlisted to DreamAgent IPs, DNS-pinned, egress firewalled) — returns the image + URL |
| `dreamagent_list_superpowers` | The project's add-on tool catalog (processing utilities; media-generation add-ons are not exposed via MCP) |
| `dreamagent_list_project_env` | Project env var names (values masked, secrets hidden) |
| `dreamagent_list_global_integrations` | Which providers the account owner connected |

Long operations are **submit-then-poll** — create → poll status, edit → poll
progress. Every file change is committed and pushed automatically, so each
edit lands in session history and version history (restorable). The agent
handles code, tests, rebuild, redeploy and git commits by itself; prompts
only describe the *change*.

## Connect — ChatGPT

**With the official app (recommended):** find *DreamAgent* in the ChatGPT app
directory → **Connect** → sign in with your DreamAgent account (email or
Google).

**As a custom connector:**

1. In DreamAgent → **Settings → Connect to ChatGPT, Claude & other apps** →
   **Create Key** → copy the full URL (it contains your key)
2. ChatGPT → **Settings → Apps & Connectors → Advanced** → **Add custom connector**
3. Paste the URL as the **MCP Server URL**, choose **OAuth** (or *No
   authentication* — the key rides in the URL), save
4. Ask: *"Show my DreamAgent projects"*

## Connect — Claude Code

```
/plugin marketplace add nivethaug/dreamagent-mcp-server
/plugin install dreamagent@dreamagent
```

Sign in with your DreamAgent account when prompted.

## Connect — Claude

Claude → **Settings → Connectors → Add custom connector**:

- **Name:** `DreamAgent`
- **Remote MCP server URL:** `https://mcp.dreamagent.cloud/mcp`
- **OAuth:** leave empty — Claude auto-discovers it

Click **Connect**, sign in with DreamAgent, done.

## Connect — any MCP client

```json
{
  "mcpServers": {
    "dreamagent": {
      "type": "streamable_http",
      "url": "https://mcp.dreamagent.cloud/mcp"
    }
  }
}
```

Auth is OAuth 2.1 (authorization-code + PKCE, RFC 7591 dynamic registration):
the client asks you to sign in with DreamAgent the first time it connects, and
keeps the connection alive with short-lived tokens after that. API clients may
instead send a DreamAgent API key as `Authorization: Bearer da_...`.

## Example prompts

- *"Show my DreamAgent projects"*
- *"Create a Discord bot called PriceBot — token `<from Discord dev portal>` —
  it shows crypto prices with /price and /top commands"*
- *"Is my website finished building?"*
- *"My crypto bot stopped replying — what's wrong?"* (edits start with the
  agent reading the project logs)
- *"Add a dark-mode toggle to my documentation site"*
- *"Roll back yesterday's dashboard change"* *(via chat)*
- *"How many AI credits do I have left?"*

## How it works

```
ChatGPT / Claude / Glama
   │  MCP (streamable HTTP) + OAuth 2.1
   ▼
mcp.dreamagent.cloud ── this server (FastMCP)
   │  per-request Bearer = OAuth access token (or a DreamAgent API key)
   ▼
api.dreamagent.cloud ── DreamAgent platform
   └── agent writes code → tests → rebuild → deploy → git commit
```

Every request runs as the connected user — DreamAgent's ownership checks,
plan limits and AI-credit billing apply exactly as in the dashboard.

## Security & privacy

- **Short-lived tokens.** Signing in creates a named connection key in your
  DreamAgent account (e.g. *Claude via MCP, 2026-11-28*). That key never leaves
  the server: the client only ever holds a **1-hour access token** and a
  **refresh token that rotates on every use** (valid for 30 days of inactivity,
  180 days at most). A refresh token that was already used again outside a
  30-second grace window ends the whole connection.
- **Your account, your control.** Every request runs as you, with your plan
  and credits. Revoke the connection key any time in DreamAgent → *Settings*:
  that client is signed out within a minute and has to sign in again; your
  other connections keep working.
- **OAuth done right.** Authorization-code + **PKCE (S256) mandatory**,
  single-use 120-second codes, redirect-URI allowlists (loopback per RFC 8252),
  login rate-limiting, client secrets hashed and validated when presented.
  Every unauthenticated request to `/mcp` gets `401` with
  `WWW-Authenticate: Bearer resource_metadata=…` — the standard signal that
  makes an MCP client start the sign-in. Client registrations and connections
  persist across restarts.
- **No secrets in chat.** Bot tokens for Telegram/Discord travel over HTTPS
  to DreamAgent and are stored server-side as project env vars — the same as
  the dashboard's create dialog. The MCP server never logs credentials.
- **What the server keeps:** client registrations (`oauth_clients.json`),
  connections (`oauth_grants.json` — connection keys encrypted, no
  refresh-token material) and the signing secret (`oauth_secret.key`). All
  three are readable by the service account only (0600). Access tokens are
  signed for exactly this server (`aud` = `https://mcp.dreamagent.cloud/mcp`)
  and refused elsewhere.

Privacy: [dreamagent.cloud/privacy](https://dreamagent.cloud/privacy) ·
Terms: [dreamagent.cloud/terms](https://dreamagent.cloud/terms)

## Screenshots

<!-- TODO: add demo GIF (chat creating a bot) + screenshot of connector setup -->

```
Coming soon — a GIF of "Create a Telegram bot" end-to-end from ChatGPT.
```

## Self-hosting / development

The hosted endpoint (`mcp.dreamagent.cloud`) is the easiest way to connect.
To run your own:

```bash
git clone https://github.com/nivethaug/dreamagent-mcp-server
cd dreamagent-mcp-server
pip install -r requirements.txt
cp .env.example .env          # optional: your account for local stdio mode
python server.py              # stdio
python server.py --http --port 8800   # remote MCP (put behind HTTPS)
```

**Hardening on the production host:** the service runs under pm2 via
`run-mcp.sh`, which joins the dedicated cgroup `dreamagent-mcp-egress`.
Host firewall rules (`/usr/local/sbin/mcp-egress-rules.sh`, applied by the
`mcp-egress-block.service` systemd unit) block NEW connections from that
cgroup to all internal ranges (loopback/RFC1918/link-local/CGNAT/multicast,
v4+v6) while allowing DNS and public traffic — so screenshots can never
reach internal services, even through redirects or subresources.

**System dependency — Chromium:** the `dreamagent_screenshot_website`
tool renders pages with a system Chromium/Chrome binary (checked in order:
`/usr/bin/chromium`, `/usr/bin/chromium-browser`, `/usr/bin/google-chrome`,
then `PATH`). `pip` does not install it — on Debian/Ubuntu:

```bash
apt-get install -y chromium          # or chromium-browser / google-chrome
```

Without it, every other tool works; the screenshot tool returns a clear
"no headless chromium binary" error.

Authentication — every `/mcp` request over HTTP must carry one of:

1. `Authorization: Bearer <OAuth access token>` — what MCP clients get from
   the sign-in flow (verified here, exchanged for the connection's API key)
2. `Authorization: Bearer da_...` — a DreamAgent API key (API clients)
3. `?key=da_...` URL parameter — only for connector settings that cannot send
   headers; not advertised in the OAuth metadata
4. nothing, when `DREAMAGENT_EMAIL` / `DREAMAGENT_PASSWORD` are set (a
   personal self-host uses that one account)

Anything else gets `401` + `WWW-Authenticate` (`mcp_auth.py`), which is what
starts the client's sign-in.

Layout: `server.py` (tools) · `mcp_auth.py` (transport auth for `/mcp`) ·
`oauth.py` (OAuth 2.1 provider: `/register`, `/authorize`, `/token`,
`/.well-known/*`, tokens and connections) · `dreamagent_client.py` (API
client) · `auth.py` (login mode) · `plugin/` (Codex plugin package) ·
`tests/` (offline: a real server on localhost, a faked DreamAgent API).

State lives next to the code: `oauth_clients.json` (registrations),
`oauth_grants.json` (connections), `oauth_secret.key` (signing secret) — never
commit them. Extend trusted gateway callbacks via `TRUSTED_OAUTH_REDIRECTS`;
token lifetimes via `OAUTH_ACCESS_TOKEN_TTL`, `OAUTH_REFRESH_TOKEN_TTL`,
`OAUTH_GRANT_MAX_LIFETIME`.

Tests:

```bash
pip install pytest
python -m pytest -q tests
```

## Links

- **DreamAgent** — [dreamagent.cloud](https://dreamagent.cloud)
- Documentation — [dreamagent.cloud/documentation](https://dreamagent.cloud/documentation)
- Help & Support — [dreamagent.cloud/help](https://dreamagent.cloud/help)
- Support — support@dreamagent.cloud

## License

MIT
