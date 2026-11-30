// Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0
// Knowledge per platform, and how memory is being used.
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const eff = (v) => v === null || v === undefined ? "–" : `<span class="${v < 0 ? "good" : v > 0 ? "bad" : ""}">${v > 0 ? "+" : ""}${Number(v).toFixed(6)}</span>`;
const NAMES = { "": "All platforms", neuron: "AWS Trainium (neuron)", cuda: "NVIDIA (cuda)", mps: "Apple silicon (mps)", cpu: "CPU" };
let platform = "", profile = "", traceRows = [];
try { platform = localStorage.getItem("af-knowledge-platform") || ""; profile = localStorage.getItem("af-knowledge-profile") || ""; } catch (e) { /* default */ }

const api = (path) => fetch(path).then(async (r) => { const b = await r.json(); if (!r.ok) throw new Error(b.error); return b; });
const q = (extra = "") => `?platform=${encodeURIComponent(platform)}&profile=${encodeURIComponent(profile)}${extra}`;

async function loadProfiles() {
  const info = await api("/api/profiles");
  if (!profile) profile = info.current || "all";
  $("#profile").innerHTML = info.profiles.map((x) => `<option value="${esc(x.profile)}" ${x.profile === profile ? "selected" : ""}>
    ${esc(x.profile)}${x.current ? " (current)" : ""} · ${x.runs} runs</option>`).join("") +
    `<option value="all" ${profile === "all" ? "selected" : ""}>all profiles (platform lessons)</option>`;
}

function rowsTable(el, cols, rows, empty) {
  el.innerHTML = rows.length ? `<tr>${cols.map(([, h]) => `<th>${h}</th>`).join("")}</tr>` +
    rows.map((r) => `<tr ${r._attrs || ""}>${cols.map(([k, , f]) => `<td class="${f === eff || typeof r[k] === "number" ? "num" : ""}">${f ? f(r[k], r) : esc(r[k])}</td>`).join("")}</tr>`).join("")
    : `<tr><td class="muted">${empty}</td></tr>`;
}

async function loadSummary() {
  const all = (await api("/api/knowledge/summary?platform=")).filter((x) => profile === "all" || x.profile === profile);
  $("#platforms").innerHTML = ["", ...new Set(all.map((x) => x.platform))].map((pl) =>
    `<button class="pill small ${pl === platform ? "dark" : "light"}" data-platform="${esc(pl)}">${esc(NAMES[pl] || pl)}</button>`).join("");
  const sel = platform ? all.filter((x) => x.platform === platform) : all;
  const sum = (k) => sel.reduce((n, x) => n + (x[k] || 0), 0);
  const tiles = [["Runs", sum("runs"), "finished, imported and new"], ["Settings explored", sum("settings"), "changed at least once"],
    ["Code changes", sum("code_changes"), "blocks against the parent"], ["Notes and checks", sum("notes"), "attached to runs"],
    ["Since", (sel.map((x) => x.since).sort()[0] || "–").slice(0, 10), "first run"],
    ["Latest", (sel.map((x) => x.latest).sort().pop() || "–").slice(0, 16), "newest run"]];
  $("#tiles").innerHTML = tiles.map(([k, v, s]) => `<div class="tile"><div class="k">${k}</div><div class="v">${esc(v)}</div><div class="s">${s}</div></div>`).join("");
}

async function loadSettings() {
  const rows = await api(`/api/knowledge/settings${q("&n=200")}`).catch(() => []);
  rows.forEach((r) => { r._attrs = `data-key="${esc(r.key)}" class="clickable"`; });
  rowsTable($("#settings"), [["key", "setting"], ...(profile === "all" ? [["profile", "profile"]] : []),
    ...(platform ? [] : [["platform", "platform"]]), ["changes", "changes"],
    ["helped", "helped"], ["hurt", "hurt"], ["best_effect", "best", eff], ["mean_effect", "mean", eff]], rows, "No setting changes yet.");
}

async function showSetting(key) {
  const rows = await api(`/api/knowledge/setting${q(`&key=${encodeURIComponent(key)}`)}`).catch(() => []);
  $("#setting-detail").innerHTML = `<div class="card-title"><code>${esc(key)}</code></div>
    <p class="muted">Each change of value against the parent run, and its effect.</p>
    <table class="data compact">${rows.length ? `<tr><th>from</th><th>to</th><th>times</th><th>best</th><th>mean</th></tr>` +
      rows.map((r) => `<tr><td>${esc(r.from)}</td><td>${esc(r.to)}</td><td class="num">${r.times}</td><td class="num">${eff(r.best_effect)}</td>
        <td class="num">${eff(r.mean_effect)}</td></tr><tr><td colspan="5" class="muted small">${esc(r.profile)} · ${esc(r.platform)} · ${esc(r.runs)}</td></tr>`).join("")
      : `<tr><td class="muted">No changes recorded.</td></tr>`}</table>`;
}

async function loadCode() {
  const rows = await api(`/api/knowledge/code${q(`&n=100${$("#helped").checked ? "&helped=1" : ""}`)}`).catch(() => []);
  rowsTable($("#code"), [["run", "run"], ["block", "block"], ["kind", "kind"], ["effect", "effect", eff], ["what", "what changed"]],
    rows, "No code changes yet.");
}

async function loadNotes() {
  const rows = await api(`/api/knowledge/notes${q("&n=100")}`).catch(() => []);
  rowsTable($("#notes"), [["at", "when", (v) => esc(String(v || "").slice(0, 16).replace("T", " "))], ["run", "run"], ["note", "note"]],
    rows, "No notes yet.");
}

async function loadTrace() {
  traceRows = await api("/api/trace?n=300").catch(() => []);
  const f = $("#trace-filter").value;
  const rows = traceRows.filter((e) => !f || (f === "run" ? ["start", "result"].includes(e.kind) : e.kind === f)).slice().reverse();
  rowsTable($("#trace"), [["at", "UTC", (v) => esc(String(v || "").slice(5, 19))], ["kind", "kind", (v) => `<span class="tag">${esc(v)}</span>`],
    ["who", "who"], ["what", "what", (v) => `<code>${esc(v)}</code>`], ["detail", "detail"]], rows,
    "Nothing yet. Reads of memory (af q, af sql, af knowledge, af feedback), feedback and runs appear here.");
}

// -- distilled knowledge: the Tables of Knowledge in memory ---------------------------------------
let tkPlatform = "";
async function loadTables() {
  const rows = await api(`/api/knowledge/table?platform=${encodeURIComponent(tkPlatform)}${$("#tk-all").checked ? "&all=1" : ""}`)
    .catch(() => []);
  const sources = [...new Set(rows.map((r) => r.source))];
  const box = $("#tables");
  if (!sources.length) {
    box.innerHTML = `<div class="card pad"><div class="card-title">Distilled knowledge</div><p class="muted">No Table of Knowledge
      in memory yet. Import one (<code>af knowledge import neuron-trn2</code>), pull one from a knowledge server
      (<code>af knowledge pull NAME --url ...</code>), or make one from your runs (<code>af knowledge distill NAME</code>).</p></div>`;
    return;
  }
  const conf = (c) => c ? `<span class="tag">${esc(c)}</span>` : "";
  box.innerHTML = sources.map((src) => {
    const rs = rows.filter((r) => r.source === src);
    const ctx = rs.find((r) => r.kind === "context");
    const lessons = rs.filter((r) => r.kind === "lesson");
    const recipe = rs.filter((r) => r.kind === "recipe");
    const path = rs.filter((r) => r.kind === "path");
    const find = rs.filter((r) => r.kind === "setting" || r.kind === "code");
    return `<div class="card flush" style="margin-bottom:22px">
      <div class="card-head pad"><div><div class="card-title">Distilled knowledge · ${esc(src)}</div>
        <div class="card-sub">${ctx ? "Learned from: " + esc(ctx.finding) + " Lessons are evidence from that workload: test them on yours." : ""}</div></div>
        <span class="count" style="white-space:nowrap">${lessons.length} lessons · ${find.length} findings</span></div>
      ${recipe.length ? `<div class="pad"><h3 style="margin:0 0 6px">Recipe: the best known configuration (start here)</h3><ul class="lessons">${
        recipe.map((r) => `<li>${r.subject === "summary" ? "" : `<b>${esc(r.subject)}:</b> `}${esc(r.finding)}</li>`).join("")}</ul></div>` : ""}
      ${path.length ? `<div class="pad"><h3 style="margin:0 0 6px">Path: measured steps from the baseline to the best</h3>
        <table class="data compact"><tr><th>change</th><th>effect</th></tr>${path.map((r) =>
        `<tr><td class="msg">${esc(r.finding)}</td><td class="num">${eff(r.median_effect)}</td></tr>`).join("")}</table></div>` : ""}
      ${lessons.length ? `<div class="pad"><h3 style="margin:0 0 6px">Lessons</h3><ul class="lessons">${lessons.map((l) =>
        `<li>${esc(l.finding)} ${l.status && l.status !== "reviewed" ? `<span class="tag">${esc(l.status)}</span>` : ""}</li>`).join("")}</ul></div>` : ""}
      <div class="table-wrap"><table class="data compact"><tr><th>kind</th><th>subject</th><th>isolated changes</th><th>confidence</th><th>finding</th></tr>
        ${find.map((r) => `<tr><td>${esc(r.kind)}</td><td><b>${esc(r.subject)}</b></td><td class="num">${r.n ?? ""}</td>
          <td>${conf(r.confidence)}</td><td class="msg">${esc(r.finding)}</td></tr>`).join("")}</table></div></div>`;
  }).join("");
  const plats = await api("/api/knowledge/table?all=1").catch(() => []);
  $("#tk-platforms").innerHTML = ["", ...new Set(plats.map((r) => r.platform).filter(Boolean))].map((pl) =>
    `<button class="pill small ${pl === tkPlatform ? "dark" : "light"}" data-tk="${esc(pl)}">${esc(NAMES[pl] || pl)}</button>`).join("");
}

function loadAll() {
  try { localStorage.setItem("af-knowledge-platform", platform); localStorage.setItem("af-knowledge-profile", profile); } catch (e) { /* this view only */ }
  loadTables(); loadSummary(); loadSettings(); loadCode(); loadNotes(); loadTrace();
}

document.addEventListener("click", (e) => {
  const tk = e.target.closest("[data-tk]");
  if (tk) { tkPlatform = tk.dataset.tk; loadTables(); return; }
  const p = e.target.closest("[data-platform]");
  if (p) { platform = p.dataset.platform; loadAll(); return; }
  const k = e.target.closest("[data-key]");
  if (k) {
    document.querySelectorAll("#settings tr.sel").forEach((x) => x.classList.remove("sel"));
    k.classList.add("sel"); showSetting(k.dataset.key);
  }
});
$("#helped").onchange = loadCode;
$("#tk-all").onchange = loadTables;
$("#profile").onchange = () => { profile = $("#profile").value; platform = ""; loadAll(); };
$("#trace-filter").onchange = loadTrace;
loadProfiles().then(loadAll);
setInterval(() => { if (!document.hidden) loadTrace(); }, 15000);
