# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""`af knowledge serve`: Tables of Knowledge over HTTP, as an MCP server and as plain JSON.

    af knowledge serve --dir knowledge --port 8787 [--host 0.0.0.0] [--token SECRET]

Serves every <dir>/<name>/table.json:
    POST /mcp               MCP (Streamable HTTP, JSON responses): list_tables, get_lessons, search, submit_table
    GET  /tables            [{name, title, platform, hardware, runs, context}]
    GET  /tables/<name>     the table itself (what `af knowledge pull` imports)
Contributions (`submit_table`, `af knowledge share`) are written to <dir>/_submissions/ for review;
nothing is published until a curator moves it into <dir>. With --token, every request needs
`Authorization: Bearer <token>`. Standard library only.
"""
from __future__ import annotations

import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
ORDER = {"high": 0, "medium": 1, "low": 2, None: 3}


class Library:
    def __init__(self, root: Path):
        self.root = root

    def tables(self) -> dict:
        out = {}
        for f in sorted(self.root.glob("*/table.json")):
            if not f.parent.name.startswith("_"):
                try:
                    out[f.parent.name] = json.loads(f.read_text())
                except ValueError:
                    continue
        return out

    def summary(self) -> list:
        return [{"name": n, "title": t.get("title"), "platform": t["source"].get("platform"),
                 "hardware": t["source"].get("hardware"), "runs": t["source"].get("runs"),
                 "metric": t["source"].get("metric"), "context": t.get("context")}
                for n, t in self.tables().items()]

    def lessons(self, name: str, min_confidence: str = "medium") -> str:
        t = self.tables().get(name)
        if not t:
            return f"no table {name!r}; list_tables shows what there is"
        cut = ORDER.get(min_confidence, 1)
        out = [f"# {t.get('title', name)}", f"Learned from: {t.get('context') or 'not stated'}",
               "Lessons are evidence from that workload: test them on yours.", ""]
        out += [f"- lesson: {x['text']}" for x in t.get("lessons", [])]
        for kind in ("settings", "code"):
            out += [f"- {kind[:-1] if kind == 'settings' else 'code'} {e['subject']} "
                    f"[{e['confidence']}, {e.get('n', 0)} isolated]: {e['finding']}"
                    for e in t.get(kind, []) if ORDER.get(e.get("confidence"), 3) <= cut]
        return "\n".join(out)

    def search(self, query: str) -> str:
        q, hits = query.lower(), []
        for name, t in self.tables().items():
            for x in t.get("lessons", []):
                if q in x["text"].lower():
                    hits.append(f"[{name}] lesson: {x['text']}")
            for kind in ("settings", "code"):
                for e in t.get(kind, []):
                    if q in e["subject"].lower() or q in e["finding"].lower():
                        hits.append(f"[{name}] {e['subject']} [{e['confidence']}]: {e['finding']}")
        return "\n".join(hits[:60]) or f"nothing matches {query!r}"

    def submit(self, name: str, table: dict, by: str) -> str:
        if not NAME.match(name or ""):
            return "refused: name must be lower-case letters, digits, . _ -"
        if table.get("format", "").split("/")[0] != "autonomousfrontier-table-of-knowledge":
            return "refused: not a Table of Knowledge (af knowledge distill makes one)"
        folder = self.root / "_submissions" / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
        folder.mkdir(parents=True)
        (folder / "table.json").write_text(json.dumps(table, indent=1) + "\n")
        (folder / "from.txt").write_text(f"{by}\n")
        return f"received {name} for review ({len(table.get('settings', []))} settings, " \
               f"{len(table.get('code', []))} code areas, {len(table.get('lessons', []))} lessons)"


TOOLS = {
    "list_tables": ("Tables of Knowledge on this server: platform, hardware, how many runs, and the workload "
                    "each was learned on.", {}, []),
    "get_lessons": ("The lessons of one table (plus settings and code findings at or above a confidence).",
                    {"table": {"type": "string"},
                     "min_confidence": {"type": "string", "enum": ["high", "medium", "low"]}}, ["table"]),
    "search": ("Lessons and findings mentioning a word, across every table (e.g. 'warmdown', 'MATRIX_LR').",
               {"query": {"type": "string"}}, ["query"]),
    "submit_table": ("Contribute a Table of Knowledge (from af knowledge distill) for review.",
                     {"name": {"type": "string"}, "table": {"type": "object"}}, ["name", "table"]),
}


def make_handler(lib: Library, token: str | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "autonomousfrontier-knowledge"

        def log_message(self, *a):
            pass

        def _send(self, code: int, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            if token and self.headers.get("Authorization") != f"Bearer {token}":
                self._send(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self):
            if not self._authorized():
                return
            if self.path in ("/tables", "/tables/"):
                return self._send(200, lib.summary())
            m = re.match(r"^/tables/([a-z0-9._-]+)$", self.path)
            if m and m.group(1) in lib.tables():
                return self._send(200, lib.tables()[m.group(1)])
            if self.path == "/mcp":
                return self._send(405, {"error": "use POST for MCP"})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorized():
                return
            if self.path != "/mcp":
                return self._send(404, {"error": "not found"})
            try:
                msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            except ValueError:
                return self._send(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            if "id" not in msg:  # a notification
                self.send_response(202)
                self.end_headers()
                return
            try:
                result = self.rpc(msg)
                self._send(200, {"jsonrpc": "2.0", "id": msg["id"], "result": result})
            except LookupError as e:
                self._send(200, {"jsonrpc": "2.0", "id": msg["id"],
                                 "error": {"code": -32601, "message": f"method not found: {e}"}})

        def rpc(self, msg: dict):
            method, p = msg.get("method"), msg.get("params") or {}
            if method == "initialize":
                from . import __version__
                return {"protocolVersion": p.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
                        "serverInfo": {"name": "autonomousfrontier-knowledge", "version": __version__},
                        "instructions": "Lessons from earlier training campaigns. Each table states the workload it "
                                        "came from; treat its lessons as hypotheses for yours."}
            if method == "tools/list":
                return {"tools": [{"name": n, "description": d,
                                   "inputSchema": {"type": "object", "properties": props, "required": req}}
                                  for n, (d, props, req) in TOOLS.items()]}
            if method == "tools/call":
                name, a = p.get("name"), p.get("arguments") or {}
                if name == "list_tables":
                    text = json.dumps(lib.summary(), indent=1)
                elif name == "get_lessons":
                    text = lib.lessons(a.get("table", ""), a.get("min_confidence", "medium"))
                elif name == "search":
                    text = lib.search(a.get("query", ""))
                elif name == "submit_table":
                    text = lib.submit(a.get("name", ""), a.get("table") or {}, self.client_address[0])
                else:
                    return {"content": [{"type": "text", "text": f"unknown tool {name!r}"}], "isError": True}
                return {"content": [{"type": "text", "text": text}], "isError": False}
            if method == "ping":
                return {}
            raise LookupError(method)

    return Handler


def serve(root: Path, host: str, port: int, token: str | None) -> ThreadingHTTPServer:
    root.mkdir(parents=True, exist_ok=True)
    return ThreadingHTTPServer((host, port), make_handler(Library(root), token))
