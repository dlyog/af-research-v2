# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""AutonomousFrontier Control Center: web UI and JSON API, served by Waitress.

    af ui start        (http://127.0.0.1:8770; serves the workspace af was started in)

The same API serves the browser, the `af` CLI and automated research agents:

    GET  /api/health
    GET  /api/nodes                         every execution node in af.json: agent, state, latest sample
    GET  /api/nodes/<node>                  one node
    GET  /api/nodes/<node>/metrics          live sample from the node's agent
    GET  /api/nodes/<node>/history?seconds=600
    GET  /api/nodes/<node>/capabilities     what this node reports
    GET  /api/nodes/<node>/agent            agent status
    POST /api/nodes/<node>/agent/check      can an agent be installed here?
    POST /api/nodes/<node>/agent/install    copy the agent to the node and start it
    POST /api/nodes/<node>/agent/start | stop | uninstall
    POST /api/nodes/<node>/agent/apply      bring the agent to the state in af.json ("agent": present|absent)
    GET  /api/nodes/<node>/cleanup?data=1   what a full clean-up would delete (deletes nothing)
    POST /api/nodes/<node>/cleanup          {"confirm": "<node name>", "data": true|false}

    GET  /api/profiles                      training profiles with run counts and best scores
    GET  /api/runs?profile=&node=&status=&q= runs, newest first, with change against the parent
    GET  /api/runs/<run>                    one run: settings vs parent, metrics, code changes, notes, log
    GET  /api/runs/<run>/source             the exact train.py the run used
    GET  /api/settings?profile=               setting names
    GET  /api/tried/<setting>?profile=        every value of a setting tried, with its score
    GET  /api/schema                        tables and columns
    POST /api/sql                           {"query": "SELECT ..."}: read-only

Runs are started from the `af` command, usually by a coding agent launched from `af shell`;
this service only observes them (and takes human feedback).
"""
from __future__ import annotations

import re
import json
from contextlib import closing
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from autonomousfrontier import agents
from autonomousfrontier.cli import Project

# The workspace this service serves (set by `af ui start`), and how it calls the af command.
ROOT = Path(os.environ.get("AF_WORKSPACE") or Path.cwd()).resolve()
AF = [sys.executable, "-m", "autonomousfrontier"]

STATIC = Path(__file__).resolve().parent / "static"
POLL_SECONDS = 3
app = Flask(__name__, static_folder=None)
_cache: dict = {}            # node name -> latest known state, refreshed by the poller
_cache_lock = threading.Lock()


class NodeError(Exception):
    pass


def project() -> Project:
    try:
        return Project(ROOT)
    except SystemExit as e:
        raise NodeError(str(e.code))


def node_of(name: str):
    p = project()
    if name not in p.nodes():
        raise NodeError(f"no execution node {name!r} in af.json")
    try:
        return p.node(name)
    except SystemExit as e:
        raise NodeError(str(e.code))


def describe(name: str, spec: dict) -> dict:
    return {"name": name, "type": spec.get("type"), "subtype": spec.get("subtype"),
            "ssh": spec.get("ssh"), "path": spec.get("path")}


def refresh(name: str) -> dict:
    """Ask one node's agent for its state and latest sample."""
    entry = {"checked": time.time()}
    try:
        node = node_of(name)
        st = agents.status(node)
        entry["agent"] = st["agent"]
        entry["agent_info"] = {k: v for k, v in st.items() if k not in ("agent", "node")}
        if st["agent"] == "running":
            m = agents.call(node, "/metrics")
            entry["metrics"] = m
            entry["state"] = m.get("state", "IDLE")
        else:
            entry["state"] = "OFFLINE" if st["agent"] == "offline" else "NO AGENT"
    except (NodeError, OSError, RuntimeError, ValueError) as e:
        entry.update(agent="unknown", state="UNKNOWN", error=str(e))
    with _cache_lock:
        _cache[name] = entry
    return entry


def poller() -> None:
    last_sync = 0.0
    while True:
        if time.time() - last_sync > 30:  # record runs that finished, as `af sync` does
            last_sync = time.time()
            subprocess.run([*AF, "sync"], cwd=ROOT, capture_output=True, timeout=120)
        try:
            names = list(project().nodes())
        except NodeError:
            names = []
        threads = [threading.Thread(target=refresh, args=(n,), daemon=True) for n in names]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20)
        time.sleep(POLL_SECONDS)


def error(message: str, code: int = 400):
    return jsonify({"error": message}), code


@app.errorhandler(NodeError)
def node_error(e):
    return error(str(e), 404)


@app.get("/api/health")
def health():
    p = project()
    return jsonify({"ok": True, "service": "autonomousfrontier", "workspace": str(ROOT),
                    "controller": p.cfg.get("controller", {}),
                    "nodes": list(p.nodes())})


@app.get("/api/nodes")
def nodes():
    p = project()
    with _cache_lock:
        cache = dict(_cache)
    return jsonify([{**describe(n, s), **cache.get(n, {"agent": "checking", "state": "CHECKING"})}
                    for n, s in p.nodes().items()])


@app.get("/api/nodes/<name>")
def node(name):
    p = project()
    if name not in p.nodes():
        raise NodeError(f"no execution node {name!r} in af.json")
    with _cache_lock:
        cached = _cache.get(name)
    return jsonify({**describe(name, p.nodes()[name]), **(cached or refresh(name))})


@app.get("/api/nodes/<name>/metrics")
def metrics(name):
    n = node_of(name)
    try:
        return jsonify({"node": name, **agents.call(n, "/metrics")})
    except OSError as e:
        return error(f"agent on {name} not reachable ({e}); see /api/nodes/{name}/agent", 503)


@app.get("/api/nodes/<name>/history")
def history(name):
    n = node_of(name)
    seconds = float(request.args.get("seconds", 600))
    try:
        return jsonify(agents.call(n, f"/history?seconds={seconds:g}", timeout=15))
    except OSError as e:
        return error(f"agent on {name} not reachable ({e})", 503)


@app.get("/api/nodes/<name>/capabilities")
def capabilities(name):
    n = node_of(name)
    try:
        return jsonify(agents.call(n, "/capabilities"))
    except OSError as e:
        return error(f"agent on {name} not reachable ({e})", 503)


@app.get("/api/nodes/<name>/agent")
def agent_status(name):
    return jsonify(agents.status(node_of(name)))


@app.post("/api/nodes/<name>/agent/<action>")
def agent_action(name, action):
    n = node_of(name)
    try:
        if action == "check":
            rows = agents.check(n)
            return jsonify({"node": name, "ready": all(r[0] != "FAIL" for r in rows),
                            "checks": [{"status": s, "item": i, "detail": d} for s, i, d in rows]})
        desired = project().nodes()[name].get("agent", "present")
        actions = {"install": lambda: agents.apply(n, "present"), "uninstall": lambda: agents.apply(n, "absent"),
                   "apply": lambda: agents.apply(n, desired), "start": lambda: agents.start(n),
                   "stop": lambda: agents.stop(n)}
        if action not in actions:
            return error(f"unknown action {action!r}: check, install, uninstall, apply, start or stop", 404)
        st = actions[action]()
    except RuntimeError as e:
        return error(str(e), 500)
    refresh(name)
    if action in ("install", "start") and st.get("agent") == "running":
        try:
            st["capabilities"] = agents.call(n, "/capabilities")
        except OSError:
            pass
    return jsonify(st)


def cache_dir(p) -> str | None:
    data = p.task.get("data", {})
    return None if data.get("source") == "local" else data.get("cache_dir", "~/.cache/autonomous-frontier/climbmix")


@app.get("/api/nodes/<name>/cleanup")
def cleanup_preview(name):
    n, p = node_of(name), project()
    try:
        return jsonify(agents.cleanup_plan(n, cache_dir(p) if request.args.get("data") else None))
    except RuntimeError as e:
        return error(str(e), 500)


@app.post("/api/nodes/<name>/cleanup")
def cleanup(name):
    n, p = node_of(name), project()
    body = request.get_json(silent=True) or {}
    if body.get("confirm") != name:
        return error(f"type the node name to confirm: {{\"confirm\": \"{name}\"}}", 400)
    try:
        result = agents.cleanup(n, cache_dir(p) if body.get("data") else None)
    except RuntimeError as e:
        return error(str(e), 500)
    refresh(name)
    return jsonify(result)


# -- experiments and SQL (read-only database access) -------------------------------------
def db():
    p = project()
    if not p.db_path.exists():
        raise NodeError("no database yet: run something first")
    con = sqlite3.connect(f"file:{p.db_path}?mode=ro", uri=True, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]


@app.get("/api/profiles")
def profiles():
    """Training profiles (through af profile list), and which one is current."""
    rc, out = af_cli("profile", "list", "--json")
    if rc:
        return error(out, 500)
    found = json.loads(out)
    current = next((x for x in found if x["current"]), None)
    return jsonify({"current": current["profile"] if current else None, "profiles": found})


@app.get("/api/runs")
def runs():
    clauses, args = [], []
    for field in ("profile", "node", "status"):
        if request.args.get(field):
            clauses.append(f"r.{field} = ?")
            args.append(request.args[field])
    if request.args.get("q"):
        clauses.append("(r.name LIKE ? OR r.why LIKE ?)")
        args += [f"%{request.args['q']}%"] * 2
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    with closing(db()) as con:
        result = rows(con.execute(f"""
            SELECT r.name, r.profile, r.node, r.node_type, r.node_subtype, r.status, r.metric, r.metric_name,
                   r.parent, d.delta, r.why, r.author, r.started_at, r.finished_at, r.seconds,
                   (SELECT value FROM metrics WHERE run = r.name AND key = 'num_steps') AS steps,
                   (SELECT value FROM metrics WHERE run = r.name AND key = 'total_tokens_M') AS tokens_M
            FROM runs r LEFT JOIN run_deltas d ON d.name = r.name {where}
            ORDER BY r.started_at DESC LIMIT ?""", (*args, int(request.args.get("limit", 500)))))
    return jsonify(result)


@app.get("/api/runs/<name>")
def run_detail(name):
    with closing(db()) as con:
        run = con.execute("SELECT r.*, d.delta, d.parent_metric FROM runs r LEFT JOIN run_deltas d "
                          "ON d.name = r.name WHERE r.name = ?", (name,)).fetchone()
        if run is None:
            return error(f"no run named {name!r}", 404)
        detail = dict(run)
        detail["settings"] = rows(con.execute(
            "SELECT p.key, p.value, pp.value AS parent_value, (pp.value IS NOT NULL AND pp.value <> p.value) "
            "AS changed FROM params p LEFT JOIN params pp ON pp.run = ? AND pp.key = p.key "
            "WHERE p.run = ? ORDER BY changed DESC, p.key", (run["parent"], name)))
        detail["metrics"] = rows(con.execute("SELECT key, value FROM metrics WHERE run = ? ORDER BY key", (name,)))
        detail["code_changes"] = rows(con.execute("SELECT block, kind, diff FROM code_changes WHERE run = ?", (name,)))
        detail["notes"] = rows(con.execute("SELECT at, author, text FROM notes WHERE run = ? ORDER BY at", (name,)))
        detail["children"] = [r[0] for r in con.execute("SELECT name FROM runs WHERE parent = ? ORDER BY started_at",
                                                        (name,))]
    return jsonify(detail)


@app.get("/api/runs/<name>/source")
def run_source(name):
    with closing(db()) as con:
        row = con.execute("SELECT s.text FROM runs r JOIN sources s ON s.sha = r.source_sha WHERE r.name = ?",
                          (name,)).fetchone()
    return (row[0], 200, {"Content-Type": "text/plain; charset=utf-8"}) if row else error("no source", 404)


@app.get("/api/settings")
def settings():
    task = request.args.get("profile") or project().profile
    with closing(db()) as con:
        names = [r[0] for r in con.execute(
            "SELECT p.key FROM params p JOIN runs r ON r.name = p.run WHERE r.profile = ? "
            "GROUP BY p.key ORDER BY COUNT(DISTINCT p.value) DESC, p.key", (task,))]
    return jsonify(names)


@app.get("/api/tried/<key>")
def tried(key):
    p = project()
    task = request.args.get("profile") or p.profile
    with closing(db()) as con:
        result = rows(con.execute(
            "SELECT r.name, p.value, p.num, r.metric, r.node_subtype, r.started_at FROM params p "
            "JOIN runs r ON r.name = p.run WHERE p.key = ? AND r.profile = ? AND r.status = 'done' "
            "AND r.metric IS NOT NULL ORDER BY p.num, p.value", (key, task)))
    return jsonify({"setting": key, "profile": task, "metric": p.metric, "runs": result})


@app.get("/api/schema")
def schema():
    with closing(db()) as con:
        objects = rows(con.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') "
                                   "AND name NOT LIKE 'sqlite_%' ORDER BY type, name"))
        for o in objects:
            o["columns"] = [r["name"] for r in rows(con.execute(f"PRAGMA table_info({o['name']})"))]
    return jsonify(objects)


@app.post("/api/sql")
def sql():
    query = (request.get_json(silent=True) or {}).get("query", "").strip()
    if not query:
        return error("empty query")
    started = time.time()
    try:
        with closing(db()) as con:
            con.execute("PRAGMA query_only = ON")
            cur = con.execute(query)
            columns = [c[0] for c in cur.description or []]
            data = [list(r) for r in cur.fetchmany(1001)]
    except sqlite3.Error as e:
        return error(f"SQL error: {e}")
    return jsonify({"columns": columns, "rows": data[:1000], "truncated": len(data) > 1000,
                    "ms": round((time.time() - started) * 1000, 1)})


def af_cli(*args: str, cwd: Path = ROOT) -> tuple[int, str]:
    """Run af; the Control Center never changes data any other way. Its own reads are not logged
    as memory reads, so the trace shows what the research harness asked, not the page refreshing."""
    env = dict(os.environ, AF_NO_MEMORY_LOG="1", AF_WHO="ui")
    r = subprocess.run([*AF, *args], cwd=cwd, capture_output=True, text=True, timeout=120, env=env)
    return r.returncode, (r.stdout if r.returncode == 0 else (r.stderr or r.stdout)).strip()


def af_json(*args: str, cwd: Path = ROOT):
    rc, out = af_cli(*args, cwd=cwd)
    return jsonify(json.loads(out)) if rc == 0 else error(out, 500)


@app.get("/api/feedback")
def feedback_list():
    return af_json("feedback", "list", "--json", cwd=ROOT)


@app.post("/api/feedback")
def feedback_add():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()
    if not text:
        return error("write the feedback first")
    rc, out = af_cli("feedback", "add", *(["--node", body["node"]] if body.get("node") else []), "--", text,
                     cwd=ROOT)
    return jsonify({"message": out}) if rc == 0 else error(out)


@app.post("/api/feedback/<int:fid>/<state>")
def feedback_toggle(fid, state):
    if state not in ("on", "off"):
        return error("use on or off", 404)
    rc, out = af_cli("feedback", state, str(fid), cwd=ROOT)
    return jsonify({"message": out}) if rc == 0 else error(out)


# -- knowledge: what runs taught us, per platform (through af knowledge) ------------------
@app.get("/api/knowledge/<view>")
def knowledge(view):
    if view not in ("summary", "settings", "setting", "code", "notes", "table"):
        return error("unknown view", 404)
    if view == "table":   # distilled Tables of Knowledge (imported, pulled or made here)
        args = ["knowledge", "table", "--json", "-n", "1000"]
        if request.args.get("platform"):
            args += ["--platform", request.args["platform"]]
        if request.args.get("all"):
            args.append("--all")
        return af_json(*args)
    args = ["knowledge", view, "--json", "-n", str(min(int(request.args.get("n", 50)), 500))]
    if view == "setting":
        key = request.args.get("key", "")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            return error("give a setting name, e.g. ?key=MATRIX_LR")
        args.insert(2, key)
    if request.args.get("platform"):
        args += ["--platform", request.args["platform"]]
    profile = request.args.get("profile", "")
    if profile == "all":
        args.append("--all-profiles")
    elif profile:
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", profile):
            return error("not a profile name")
        args += ["--profile", profile]
    if view == "code" and request.args.get("helped"):
        args.append("--helped")
    return af_json(*args)


# -- start and stop runs from the Control Center (af start / af stop) ---------------------
@app.get("/api/trace")
def trace():
    return af_json("trace", "--json", "-n", str(min(int(request.args.get("n", 200)), 1000)))


PAGES = {"/": "index.html", "/experiments": "experiments.html", "/memory": "memory.html", "/sql": "memory.html",
         "/knowledge": "knowledge.html"}


@app.get("/experiments")
@app.get("/memory")
@app.get("/knowledge")
@app.get("/sql")
def page():
    return send_from_directory(STATIC, PAGES[request.path])


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.get("/start")
@app.get("/help")
@app.get("/cli")
def docs_page():
    """The guide and the command reference (ui/static/docs), inside the Control Center."""
    return send_from_directory(STATIC, "frame.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(STATIC, name)


def main() -> None:
    from waitress import serve
    port = int(os.environ.get("AF_UI_PORT", "8770"))
    threading.Thread(target=poller, daemon=True).start()
    print(f"AutonomousFrontier UI on http://127.0.0.1:{port}", flush=True)
    try:
        serve(app, host="127.0.0.1", port=port, threads=8, ident="autonomousfrontier")
    finally:
        agents.close_tunnels()


if __name__ == "__main__":
    main()
