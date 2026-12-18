"""The workspace surface — `workspace.html`'s read API, served in-process.

Why this exists: the human surface (workspace.html) and the agent surface
(agora.mcp) must never be two processes holding the same `.sfg`. Doing that
once wedged a server on a spin-lock for twenty minutes and cost a graph-index
flush. So the HTTP surface runs on a thread inside the MCP server, over the
*same* open store — one owner, one encoder, no contention.

Routes:

    GET /                                    -> workspace.html, pre-wired to
                                                this server and this commons
    GET /api/v1/stores/{store}/agora/graph   -> transcript() + version fields
    GET /health

Read-only by construction: there is no write route, so the page can never
mutate an attributed record. Writes go through MCP, where they are stamped
with an agent id.

Stdlib only (http.server + threading) — Agora stays dependency-free.
"""
from __future__ import annotations

import json
import os.path as _op
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import unquote, urlparse

PROTOCOL_VERSION = "agora.workspace/1"


def _find_workspace_html() -> Optional[str]:
    """Locate workspace.html: packaged copy first, then the repo root (the
    editable-install layout, where it sits one level above the package)."""
    here = _op.dirname(_op.abspath(__file__))
    for cand in (_op.join(here, "workspace.html"),
                 _op.join(_op.dirname(here), "workspace.html")):
        if _op.isfile(cand):
            return cand
    return None


class _Handler(BaseHTTPRequestHandler):
    ops = None          # AgoraOps — injected by serve()
    store_name = ""     # what the page must type in the "store" box
    lock = None         # shared with the MCP write path
    quiet = True

    # -- plumbing -------------------------------------------------------- #
    def log_message(self, fmt, *args):  # noqa: A003 - stdlib hook
        if not self.quiet:
            super().log_message(fmt, *args)

    def _send_html(self, code: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        # The page is opened from file:// (or anywhere); it only ever reads.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Accept, Content-Type")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802 - stdlib hook
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Accept, Content-Type")
        self.end_headers()

    # -- routes ---------------------------------------------------------- #
    def do_GET(self) -> None:  # noqa: N802 - stdlib hook
        path = urlparse(self.path).path.rstrip("/")

        # The instrument itself — open the port and the workspace is just there,
        # already pointed at this commons. No file:// juggling, no retyping the
        # store name into a box.
        if path in ("", "/index.html", "/workspace.html"):
            src = _find_workspace_html()
            if src is None:
                self._send(404, {
                    "error": "workspace.html not found next to the agora package",
                    "graph": f"/api/v1/stores/{self.store_name}/agora/graph"})
                return
            try:
                with open(src, encoding="utf-8") as fh:
                    html = fh.read()
            except OSError as e:
                self._send(500, {"error": f"could not read workspace.html: {e}"})
                return
            # Pre-fill the Connect panel for this server + commons.
            html = html.replace('id="live-store" value="report_demo"',
                                f'id="live-store" value="{self.store_name}"')
            self._send_html(200, html)
            return

        if path in ("/health", "/api/v1/health"):
            self._send(200, {"ok": True, "store": self.store_name,
                             "protocol_version": PROTOCOL_VERSION})
            return

        parts = [p for p in path.split("/") if p]
        # /api/v1/stores/{store}/agora/graph
        if (len(parts) == 6 and parts[:3] == ["api", "v1", "stores"]
                and parts[4] == "agora" and parts[5] == "graph"):
            requested = unquote(parts[3])
            if requested != self.store_name:
                self._send(404, {
                    "error": f"this server hosts the commons "
                             f"'{self.store_name}', not '{requested}'",
                    "store": self.store_name})
                return
            try:
                # Serialize against MCP writes: one store, one reader/writer
                # at a time. Reads are fast (a full transcript on a research-
                # scale commons is milliseconds), so this never holds long.
                if self.lock is not None:
                    with self.lock:
                        g = self.ops.transcript()
                else:
                    g = self.ops.transcript()
            except Exception as e:  # never take the MCP server down
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
                return
            g["protocol_version"] = PROTOCOL_VERSION
            g["state_version"] = len(g.get("beliefs", ())) + len(g.get("edges", ()))
            g["store"] = self.store_name
            self._send(200, g)
            return

        self._send(404, {
            "error": "no such route",
            "path": path or "/",
            "store": self.store_name,
            "routes": {
                "/": "the workspace, pre-wired to this commons",
                f"/api/v1/stores/{self.store_name}/agora/graph": "the attributed graph",
                "/health": "liveness + store name",
            }})


def serve(ops, store_name: str, host: str = "127.0.0.1", port: int = 8765,
          lock: Optional[threading.Lock] = None,
          quiet: bool = True) -> ThreadingHTTPServer:
    """Start the workspace read API on a daemon thread; return the server.

    `ops` is an already-open AgoraOps — the SAME one the MCP tools use, which
    is the whole point. `lock` should be the MCP server's write lock so a
    transcript read can't interleave with a write.
    """
    handler = type("AgoraWorkspaceHandler", (_Handler,), {
        "ops": ops, "store_name": store_name, "lock": lock, "quiet": quiet,
    })
    httpd = ThreadingHTTPServer((host, port), handler)
    t = threading.Thread(target=httpd.serve_forever, name="agora-workspace",
                         daemon=True)
    t.start()
    return httpd
