// Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const EXAMPLES = {
  "Best runs": "SELECT profile, name, node_subtype, metric_name, metric, why\nFROM runs\nWHERE status = 'done' AND profile = 'aws-baseline'\nORDER BY metric\nLIMIT 20;",
  "Knowledge: settings that helped": "SELECT profile, platform, key, COUNT(*) AS changes, SUM(delta < 0) AS helped,\n       ROUND(MIN(delta), 6) AS best_effect, ROUND(AVG(delta), 6) AS mean_effect\nFROM knowledge_settings\nGROUP BY profile, platform, key\nORDER BY helped DESC\nLIMIT 30;",
  "Knowledge: one setting": "SELECT profile, platform, old_value, new_value, COUNT(*) AS times, ROUND(AVG(delta), 6) AS mean_effect\nFROM knowledge_settings\nWHERE key = 'WARMDOWN_RATIO'\nGROUP BY profile, platform, old_value, new_value\nORDER BY mean_effect;",
  "Knowledge: code that helped": "SELECT profile, platform, run, block, kind, ROUND(delta, 6) AS effect, substr(what, 1, 160) AS what\nFROM knowledge_code\nWHERE delta < 0\nORDER BY delta\nLIMIT 40;",
  "Kernel and numeric checks": "SELECT at, author, text\nFROM notes\nWHERE text LIKE '[%'\nORDER BY at DESC\nLIMIT 50;",
  "Memory reads": "SELECT at, who, command, rows, ms\nFROM memory_log\nORDER BY at DESC\nLIMIT 100;",
  "Values tried for a setting": "SELECT p.value, COUNT(*) AS runs, MIN(r.metric) AS best, AVG(r.metric) AS mean\nFROM params p JOIN runs r ON r.name = p.run AND r.status = 'done'\nWHERE p.key = 'MATRIX_LR' AND r.profile = 'aws-baseline'\nGROUP BY p.value\nORDER BY p.num;",
  "Changes that helped": "SELECT name, parent, delta, why\nFROM run_deltas\nWHERE delta < 0\nORDER BY delta;",
  "Code blocks changed": "SELECT c.block, COUNT(*) AS runs, MIN(d.delta) AS best_change\nFROM code_changes c JOIN run_deltas d ON d.name = c.run\nGROUP BY c.block\nORDER BY runs DESC;",
  "Settings changed per run": "SELECT run, key, old_value, new_value\nFROM param_changes\nORDER BY run DESC\nLIMIT 50;",
  "Speed by hardware": "SELECT r.node_subtype, COUNT(*) AS runs, MAX(m.value) AS best_tokens_M\nFROM runs r JOIN metrics m ON m.run = r.name AND m.key = 'total_tokens_M'\nGROUP BY r.node_subtype;",
  "Failed runs": "SELECT name, node, exit_code, substr(log_tail, -300) AS end_of_log\nFROM runs\nWHERE status IN ('failed', 'lost')\nORDER BY started_at DESC;",
};

async function loadFeedback() {
  const r = await fetch("/api/feedback");
  const rows = r.ok ? await r.json() : [];
  $("#fb-list").innerHTML = rows.length ? `<tr><th>active</th><th>#</th><th>given</th><th>node</th><th>by</th><th>feedback</th></tr>` +
    rows.map((f) => `<tr class="${f.active ? "" : "muted"}">
      <td><input type="checkbox" data-fb="${f.id}" ${f.active ? "checked" : ""} aria-label="active"></td>
      <td>${f.id}</td><td class="num">${esc(f.at.slice(0, 16))}</td><td>${esc(f.node || "all nodes")}</td>
      <td>${esc(f.author || "")}</td><td>${esc(f.text)}</td></tr>`).join("")
    : `<tr><td class="muted">No feedback yet.</td></tr>`;
}

async function addFeedback() {
  const body = { text: $("#fb-text").value, node: $("#fb-node").value };
  const r = await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const b = await r.json();
  $("#fb-status").innerHTML = r.ok ? esc(b.message) : `<span class="bad">${esc(b.error)}</span>`;
  if (r.ok) { $("#fb-text").value = ""; loadFeedback(); }
}

async function runQuery() {
  $("#status").textContent = "running…";
  const r = await fetch("/api/sql", { method: "POST", headers: { "Content-Type": "application/json" },
                                      body: JSON.stringify({ query: $("#query").value }) });
  const b = await r.json();
  if (!r.ok) { $("#status").innerHTML = `<span class="bad">${esc(b.error)}</span>`; $("#result").innerHTML = ""; return; }
  $("#status").textContent = `${b.rows.length}${b.truncated ? "+" : ""} rows · ${b.ms} ms`;
  $("#result").innerHTML = `<tr>${b.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>` +
    b.rows.map((row) => `<tr>${row.map((v) => `<td class="${typeof v === "number" ? "num" : ""}">${esc(v ?? "NULL")}</td>`).join("")}</tr>`).join("");
}

(async () => {
  fetch("/api/nodes").then((r) => r.json()).then((nodes) => {
    $("#fb-node").innerHTML += (nodes.nodes || nodes).map((n) => `<option value="${esc(n.name)}">${esc(n.name)}</option>`).join("");
  }).catch(() => {});
  loadFeedback();
  $("#examples").innerHTML = Object.keys(EXAMPLES).map((k) => `<button class="pill small light" data-ex="${esc(k)}">${esc(k)}</button>`).join("");
  const r = await fetch("/api/schema");
  const objects = r.ok ? await r.json() : [];
  $("#schema").innerHTML = `<div class="card-title">Tables</div>` + objects.map((o) =>
    `<details ${o.name === "runs" ? "open" : ""}><summary><code>${esc(o.name)}</code> <span class="muted">${o.type}</span></summary>
     <ul>${o.columns.map((c) => `<li data-col="${esc(c)}">${esc(c)}</li>`).join("")}</ul></details>`).join("");
  runQuery();
})();
document.addEventListener("click", (e) => {
  const ex = e.target.closest("[data-ex]");
  if (ex) { $("#query").value = EXAMPLES[ex.dataset.ex]; runQuery(); }
  const col = e.target.closest("[data-col]");
  if (col) { const q = $("#query"); const at = q.selectionStart; q.value = q.value.slice(0, at) + col.dataset.col + q.value.slice(q.selectionEnd); q.focus(); }
});
$("#run").onclick = runQuery;
$("#fb-add").onclick = addFeedback;
document.addEventListener("change", async (e) => {
  const box = e.target.closest("[data-fb]");
  if (!box) return;
  const r = await fetch(`/api/feedback/${box.dataset.fb}/${box.checked ? "on" : "off"}`, { method: "POST" });
  const b = await r.json();
  $("#fb-status").innerHTML = r.ok ? esc(b.message) : `<span class="bad">${esc(b.error)}</span>`;
  loadFeedback();
});
$("#query").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); runQuery(); } });
