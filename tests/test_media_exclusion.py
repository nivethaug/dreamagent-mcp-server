"""Media-generation add-ons must not appear on the MCP surface (owner
decision 2026-11-30: no direct MCP tool call for media generation - those
add-ons run inside the user's project only)."""
from conftest import _mods

from test_build_publish_tool import connect  # noqa: F401  (fixture helper)


def _fake_catalog(monkeypatch, fakes):
    server, oauth, dc, _ = _mods()

    class FakeClient:
        def list_superpowers(self):
            fakes.catalog_calls = getattr(fakes, "catalog_calls", 0) + 1
            return [
                {"key": "ffmpeg", "name": "FFmpeg", "enabled": True, "category": "free",
                 "available": True, "description": "cut/merge/convert media files"},
                {"key": "whisper", "name": "Whisper", "enabled": True, "category": "free",
                 "available": True, "description": "transcribe audio"},
                {"key": "song", "name": "Song Generation", "enabled": True, "category": "paid",
                 "available": True, "description": "generate a song", "credit_cost_beta": 5},
                {"key": "ai-video", "name": "AI Video Generation", "enabled": False, "category": "paid",
                 "available": True, "description": "generate video", "credit_cost_beta": 10},
                {"key": "image-gen", "name": "Image Generator", "enabled": True, "category": "paid",
                 "available": True, "description": "generate images", "credit_cost_beta": 3},
                {"key": "voiceover", "name": "TTS Voiceover", "enabled": False, "category": "paid",
                 "available": True, "description": "text to speech", "credit_cost_beta": 4},
                {"key": "voice-clone", "name": "Voice Clone", "enabled": True, "category": "paid",
                 "available": True, "description": "clone a voice", "credit_cost_beta": 8},
                {"key": "lip-sync", "name": "Lip Sync", "enabled": False, "category": "paid",
                 "available": True, "description": "lip sync", "credit_cost_beta": 6},
                {"key": "video-gen", "name": "Music Video Maker", "enabled": True, "category": "paid",
                 "available": True, "description": "make a music video", "credit_cost_beta": 9},
                {"key": "pdf", "name": "PDF Tools", "enabled": True, "category": "free",
                 "available": True, "description": "merge/split PDFs"},
            ]

    monkeypatch.setattr(server, "client", lambda: FakeClient())


def test_media_generation_is_not_listed(live, fakes, monkeypatch):
    import json
    import httpx
    _fake_catalog(monkeypatch, fakes)
    client, auth = connect(live)
    ACCEPT = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    r = client.http.post("/mcp", headers={**ACCEPT, **auth}, json={
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "t", "version": "1"}}})
    sid = r.headers["mcp-session-id"]
    client.http.post("/mcp", headers={**ACCEPT, **auth, "Mcp-Session-Id": sid},
                     json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    r = client.http.post("/mcp", headers={**ACCEPT, **auth, "Mcp-Session-Id": sid}, json={
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "dreamagent_list_superpowers", "arguments": {}}})
    message = json.loads(next(l for l in r.text.splitlines() if l.startswith("data:"))[5:].strip())
    text = "".join(p.get("text", "") for p in message["result"]["content"])
    low = text.lower()
    for gone in ("song", "video gen", "ai video", "image gen", "voiceover", "voice clone",
                 "lip sync", "music video", "tts"):
        assert gone not in low, gone
    assert "ffmpeg" not in low
    for stays in ("whisper", "pdf tools"):
        assert stays in low, stays
    assert fakes.catalog_calls == 1


def test_the_filter_is_declared_at_module_level():
    server, _, _, _ = _mods()
    keys = server._MEDIA_GENERATION_KEYS
    assert {"song", "video-gen", "ai-video", "voiceover", "voice-clone",
            "image-gen", "lip-sync",
            "ffmpeg", "remotion", "sharp", "video-utils"} <= keys
