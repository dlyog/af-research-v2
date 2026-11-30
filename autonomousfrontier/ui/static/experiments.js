// Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const num = (v, d = 4) => (v === null || v === undefined) ? "–" : Number(v).toFixed(d);
let info = {}, selected = null, triedChart = null;

async function api(path) {
  const r = await fetch(path);
  const b = r.headers.get("content-type")?.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error(b.error || r.statusText);
  return b;
}

function delta(v) {
  if (v === null || v === undefined) return "";
  const better = info.goal === "max" ? v > 0 : v < 0;
  return `<span class="${better ? "good" : "bad"}">${v > 0 ? "+" : ""}${Number(v).toFixed(4)}</span>`;
}

async function loadTasks() {
  info = await api("/api/profiles");
  info.metric = (info.profiles.find((x) => x.current) || {}).metric;
  $("#f-task").innerHTML = info.profiles.map((t) => `<option value="${esc(t.profile)}" ${t.current ? "selected" : ""}>
     ${esc(t.profile)}${t.current ? " (current)" : ""} · ${t.runs} runs</option>`).join("");
}

async function loadRuns() {
  const params = new URLSearchParams({ profile: $("#f-task").value, node: $("#f-node").value,
                                       status: $("#f-status").value, q: $("#f-q").value });
  const runs = await api(`/api/runs?${params}`);
  const nodes = [...new Set(runs.map((r) => r.node))];
  if ($("#f-node").options.length === 1) $("#f-node").innerHTML += nodes.map((n) => `<option>${esc(n)}</option>`).join("");
  $("#count").textContent = `${runs.length} runs`;
  info.metric = (info.profiles.find((x) => x.profile === $("#f-task").value) || {}).metric;
  const best = runs.filter((r) => r.status === "done" && r.metric !== null && r.metric_name === info.metric)
                   .sort((a, b) => info.goal === "max" ? b.metric - a.metric : a.metric - b.metric)[0];
  $("#runs").innerHTML = `<tr><th>run</th><th>node</th><th>status</th><th>score</th><th>vs parent</th><th>steps</th><th>message</th><th>started</th></tr>` +
    runs.map((r) => `<tr data-run="${esc(r.name)}" class="${r.name === selected ? "sel" : ""}">
      <td><b>${esc(r.name)}</b>${best && r.name === best.name ? ' <span class="tag">best</span>' : ""}</td>
      <td>${esc(r.node_subtype || r.node)}</td><td><span class="status ${esc(r.status)}">${esc(r.status)}</span></td>
      <td class="num">${num(r.metric)}</td><td class="num">${delta(r.delta)}</td>
      <td class="num">${r.steps ?? "–"}</td><td class="msg">${esc(r.why || "")}</td>
      <td class="muted">${esc((r.started_at || "").slice(5, 16))}</td></tr>`).join("");
}

function diffHTML(diff) {
  return `<pre class="diff">${(diff || "").split("\n").map((l) => {
    const cls = l.startsWith("+") && !l.startsWith("+++") ? "add" : l.startsWith("-") && !l.startsWith("---") ? "del" : l.startsWith("@@") ? "hunk" : "";
    return `<span class="${cls}">${esc(l)}</span>`; }).join("\n")}</pre>`;
}

async function showRun(name) {
  selected = name;
  document.querySelectorAll("#runs tr").forEach((tr) => tr.classList.toggle("sel", tr.dataset.run === name));
  const r = await api(`/api/runs/${encodeURIComponent(name)}`);
  const changed = r.settings.filter((s) => s.changed);
  const metrics = r.metrics.filter((m) => !["causality_passed", "over_budget", "compiled", "nki_relu2"].includes(m.key));
  $("#detail").innerHTML = `
    <div class="card-head"><div><div class="card-title">${esc(r.name)}</div>
      <div class="card-sub">${esc(r.node)} · ${esc(r.node_type)}/${esc(r.node_subtype || "")} · ${esc(r.profile)}</div></div>
      <span class="status ${esc(r.status)} push">${esc(r.status)}</span>
</div>
    ${r.status === "failed" && (r.log_tail || "").startsWith("CAUSE:") ? `<div class="failure"><b>Why it failed:</b> ${esc(r.log_tail.split("\n")[0].slice(7))}
      ${r.log_tail.split("\n")[1].startsWith("HINT:") ? `<div>${esc(r.log_tail.split("\n")[1].slice(6))}</div>` : ""}</div>` : ""}
    <div class="tiles three">
      <div class="tile"><div class="k">${esc(r.metric_name || "score")}</div><div class="v">${num(r.metric)}</div><div class="s">${r.parent ? "parent " + esc(r.parent) + " " + num(r.parent_metric) : "no parent"}</div></div>
      <div class="tile"><div class="k">vs parent</div><div class="v">${delta(r.delta) || "–"}</div><div class="s">${info.goal === "max" ? "higher is better" : "lower is better"}</div></div>
      <div class="tile"><div class="k">wall time</div><div class="v">${r.seconds ? Math.round(r.seconds) + " s" : "–"}</div><div class="s">${esc((r.started_at || "").slice(0, 16))} UTC</div></div>
    </div>
    ${r.why ? `<p class="why">“${esc(r.why)}”</p>` : ""}
    <h3>Settings changed against the parent</h3>
    ${changed.length ? `<table class="data">${changed.map((s) => `<tr><td><b>${esc(s.key)}</b></td><td class="muted">${esc(s.parent_value)}</td><td>&rarr;</td><td><b>${esc(s.value)}</b></td></tr>`).join("")}</table>`
                     : `<div class="note">${r.parent ? "None." : "This run has no parent."}</div>`}
    <h3>Code changed against the parent</h3>
    ${r.code_changes.length ? r.code_changes.map((c) => `<details><summary><code>${esc(c.block)}</code> ${esc(c.kind)}</summary>${diffHTML(c.diff)}</details>`).join("")
                            : '<div class="note">None.</div>'}
    <p><a class="link" href="/api/runs/${encodeURIComponent(r.name)}/source" target="_blank">Full train.py of this run</a></p>
    <h3>Metrics</h3>
    <table class="data compact">${metrics.map((m) => `<tr><td>${esc(m.key)}</td><td class="num">${esc(m.value)}</td></tr>`).join("")}</table>
    ${r.notes.length ? `<h3>Notes</h3>${r.notes.map((n) => `<p class="why">${esc(n.text)} <span class="muted">${esc(n.author)}, ${esc(n.at)}</span></p>`).join("")}` : ""}
    ${r.children.length ? `<h3>Runs built on this one</h3><p>${r.children.map((c) => `<a class="link" data-goto="${esc(c)}">${esc(c)}</a>`).join(", ")}</p>` : ""}
    <h3>Settings</h3>
    <details><summary>all ${r.settings.length} settings</summary><table class="data compact">${r.settings.map((s) => `<tr><td>${esc(s.key)}</td><td class="num">${esc(s.value)}</td></tr>`).join("")}</table></details>
    <h3>End of the log</h3><pre class="log">${esc(r.log_tail || "")}</pre>`;
}

async function loadSettings() {
  const names = await api(`/api/settings?profile=${encodeURIComponent($("#f-task").value)}`);
  const keep = $("#setting").value;
  $("#setting").innerHTML = names.map((n) => `<option ${n === keep ? "selected" : ""}>${esc(n)}</option>`).join("");
  if (names.length) loadTried();
}

async function loadTried() {
  const key = $("#setting").value;
  if (!key) return;
  const t = await api(`/api/tried/${encodeURIComponent(key)}?profile=${encodeURIComponent($("#f-task").value)}`);
  const numeric = t.runs.every((r) => r.num !== null);
  const points = t.runs.map((r, i) => ({ x: numeric ? r.num : i, y: r.metric, run: r.name, value: r.value }));
  if (triedChart) triedChart.destroy();
  triedChart = new Chart($("#tried-chart"), {
    type: "scatter",
    data: { datasets: [{ label: `${t.metric} by ${key}`, data: points, backgroundColor: "#f08a2c", pointRadius: 5 }] },
    options: { animation: false, maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.raw.run}: ${key}=${c.raw.value}, ${t.metric} ${c.raw.y.toFixed(4)}` } } },
      scales: { x: { title: { display: true, text: key }, ticks: numeric ? {} : { callback: (v) => (t.runs[v] || {}).value } },
                y: { title: { display: true, text: t.metric } } } },
  });
  $("#tried-table").innerHTML = `<tr><th>${esc(key)}</th><th>run</th><th>node</th><th>${esc(t.metric)}</th></tr>` +
    t.runs.map((r) => `<tr data-run="${esc(r.name)}"><td><b>${esc(r.value)}</b></td><td>${esc(r.name)}</td><td>${esc(r.node_subtype)}</td><td class="num">${num(r.metric)}</td></tr>`).join("");
}

document.addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-run]");
  const go = e.target.closest("[data-goto]");
  if (go) showRun(go.dataset.goto);
  else if (tr) { showRun(tr.dataset.run); if (tr.closest("#tried-table")) window.scrollTo({ top: 0, behavior: "smooth" }); }
});
let timer;
$("#f-q").oninput = () => { clearTimeout(timer); timer = setTimeout(loadRuns, 250); };
["#f-node", "#f-status"].forEach((s) => $(s).onchange = loadRuns);
$("#f-task").onchange = () => { loadRuns(); loadSettings(); };
$("#setting").onchange = loadTried;
(async () => {
  await loadTasks();
  await loadRuns();
  await loadSettings();
  const first = document.querySelector("#runs tr[data-run]");
  if (first) showRun(first.dataset.run);
})();
