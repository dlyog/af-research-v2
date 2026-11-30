// Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0
// Machines dashboard: polls /api/nodes, draws a card per execution node, and drives the agent actions.
const charts = {};
const histories = {};   // node -> {rows, fetched}: the chart redraws from this at once, refetched every 15 s
const HW = { cuda: "NVIDIA", neuron: "AWS Trainium", mps: "Apple silicon", cpu: "CPU" };
const ICON = { cuda: "GPU", neuron: "TRN", mps: "M", cpu: "CPU" };

const $ = (sel) => document.querySelector(sel);
const fmt = (v, digits = 0, unit = "") => (v === null || v === undefined || isNaN(v)) ? "–" : `${Number(v).toFixed(digits)}${unit}`;
const avg = (obj) => { const v = Object.values(obj || {}).filter((x) => x !== null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, options) {
  const r = await fetch(path, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || r.statusText);
  return body;
}

function elapsed(s) {
  if (!s && s !== 0) return "–";
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${sec}s` : `${sec}s`;
}

function stateClass(state) { return (state || "UNKNOWN").replace(" ", "-"); }

function cardHTML(n) {
  const m = n.metrics || {};
  const a = m.accel || {}, h = m.host || {};
  const hw = `${HW[n.type] || n.type}${n.subtype ? " " + n.subtype.toUpperCase() : ""} · ${n.ssh || "this machine"}`;
  let body = "";
  if (n.agent === "running") {
    const run = (m.runs || [])[0];
    if (run) {
      body += `<div class="training">
        <div><div class="k">${run.campaign ? "campaign run" : "run"}</div><div class="v">${esc(run.campaign ? run.campaign + " / " + run.run : run.run)}</div></div>
        <div><div class="k">step</div><div class="v">${run.step ?? "–"}</div></div>
        <div><div class="k">loss</div><div class="v">${fmt(run.loss, 4)}</div></div>
        <div><div class="k">tokens/s</div><div class="v">${run.tokens_per_s ? run.tokens_per_s.toLocaleString() : (run.phase || "–")}</div></div>
        <div><div class="k">elapsed</div><div class="v">${elapsed(run.elapsed_s)}</div></div></div>`;
    }
    const cores = Object.keys(a.util || {}).length;
    body += `<div class="tiles">
      <div class="tile"><div class="k">Accelerator</div><div class="v">${fmt(avg(a.util), 0, "%")}</div><div class="s">${cores ? cores + (n.type === "neuron" ? " cores" : " GPU") : "utilization"}</div></div>
      <div class="tile"><div class="k">Accelerator memory</div><div class="v">${fmt(a.mem_used_gb, 1, " GB")}</div><div class="s">${a.mem_total_gb ? "of " + fmt(a.mem_total_gb, 0, " GB") : "in use"}</div></div>
      <div class="tile"><div class="k">Host CPU</div><div class="v">${fmt(h.cpu_pct, 0, "%")}</div><div class="s">all cores</div></div>
      <div class="tile"><div class="k">Host memory</div><div class="v">${fmt(h.mem_used_gb, 0, " GB")}</div><div class="s">of ${fmt(h.mem_total_gb, 0, " GB")}</div></div>
    </div>`;
    const extra = [a.power_w != null && `power ${fmt(a.power_w, 0, " W")}`, a.temp_c != null && `temperature ${fmt(a.temp_c, 0, " °C")}`,
                   (a.procs || []).length && `${a.procs.length} process(es) on the accelerator`].filter(Boolean);
    if (extra.length) body += `<div class="note">${extra.join(" · ")}</div>`;
    body += `<div class="chart"><canvas id="chart-${n.name}"></canvas></div>`;
  } else if (n.state === "NO AGENT") {
    body += `<div class="note">No agent on this node yet. Check the node, then install the agent to see its metrics.</div>`;
  } else if (n.state === "OFFLINE") {
    body += `<div class="note">The node is not reachable. If it is a cloud VM that was replaced, update its <code>ssh</code> address in af.json.</div>`;
  } else if (n.error) {
    body += `<div class="note">${esc(n.error)}</div>`;
  } else {
    body += `<div class="note">Checking…</div>`;
  }
  const btn = (action, label, cls = "light") => `<button class="pill small ${cls}" data-node="${n.name}" data-action="${action}">${label}</button>`;
  const actions = [btn("check", "Check")];
  if (n.agent === "not installed") actions.push(btn("install", "Install agent", "dark"));
  if (n.agent === "stopped") actions.push(btn("start", "Start agent", "dark"), btn("install", "Reinstall"));
  if (n.agent === "running") actions.push(btn("capabilities", "Metrics captured"), btn("stop", "Stop agent"));
  if (["running", "stopped"].includes(n.agent)) actions.push(btn("uninstall", "Uninstall agent"));
  if (n.state !== "OFFLINE") actions.push(btn("cleanup", "Clean up node", "light danger"));
  return `<div class="card-head">
      <div class="icon ${n.type}">${ICON[n.type] || "?"}</div>
      <div><div class="card-title">${esc(n.name)}</div><div class="card-sub">${esc(hw)}</div></div>
      <div class="badge ${stateClass(n.state)}"><span class="dot"></span>${esc(n.state)}</div>
    </div>${body}<div class="card-actions">${actions.join("")}</div>`;
}

async function drawChart(name) {
  const h = histories[name];
  if (!h || Date.now() - h.fetched > 15000) {
    try { histories[name] = { rows: await api(`/api/nodes/${name}/history?seconds=600`), fetched: Date.now() }; }
    catch { if (!h) return; }
  }
  const canvas = document.getElementById(`chart-${name}`);
  if (!canvas || !window.Chart) return;
  const rows = histories[name].rows.filter((r, i, all) => all.length < 300 || i % 2 === 0);
  const labels = rows.map((r) => new Date(r.t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
  const accel = rows.map((r) => avg((r.accel || {}).util));
  const cpu = rows.map((r) => (r.host || {}).cpu_pct ?? null);
  if (charts[name]) charts[name].destroy();
  charts[name] = new Chart(canvas, {
    type: "line",
    data: { labels, datasets: [
      { label: "Accelerator %", data: accel, borderColor: "#f08a2c", backgroundColor: "rgba(240,138,44,0.10)", fill: true, pointRadius: 0, borderWidth: 2, tension: 0.25 },
      { label: "Host CPU %", data: cpu, borderColor: "#6b70d9", pointRadius: 0, borderWidth: 1.5, tension: 0.25 } ] },
    options: { animation: false, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 11 } } } },
      scales: { y: { min: 0, max: 100, ticks: { font: { size: 10 } }, grid: {} },
                x: { ticks: { maxTicksLimit: 6, font: { size: 10 } }, grid: { display: false } } } },
  });
}

async function refresh() {
  if (document.querySelector("button[data-action]:disabled")) return;  // an action is running
  if (!$("#modal").hidden) return;                                      // a pop-up is open
  let nodes;
  try { nodes = await api("/api/nodes"); } catch (e) { $("#summary-title").textContent = "Service unreachable"; return; }
  const grid = $("#nodes");
  for (const n of nodes) {
    let card = document.getElementById(`card-${n.name}`);
    if (!card) { card = document.createElement("div"); card.className = "card"; card.id = `card-${n.name}`; grid.appendChild(card); }
    if (charts[n.name]) { charts[n.name].destroy(); delete charts[n.name]; }
    card.innerHTML = cardHTML(n);
    if (n.agent === "running") drawChart(n.name);
  }
  const count = (s) => nodes.filter((n) => n.state === s).length;
  const training = count("TRAINING"), idle = count("IDLE");
  $("#summary-title").textContent = training ? `${training} training` : (idle ? "All idle" : "No agents yet");
  $("#summary-foot").textContent = `${nodes.length} nodes · ${training} training · ${idle} idle · ${nodes.length - training - idle} other`;
}

function modal(title, html) {
  $("#modal-title").textContent = title;
  $("#modal-body").innerHTML = html;
  $("#modal").hidden = false;
}

function capsHTML(caps) {
  return `<p>Metrics this agent reports (<code>/api/nodes/&lt;node&gt;/metrics</code>):</p>
    <ul class="caps">${(caps.metrics || []).map((m) => `<li>${esc(m)}</li>`).join("")}</ul>`;
}

async function cleanupFlow(node) {
  const plan = await api(`/api/nodes/${node}/cleanup?data=1`);
  if (!plan.items.length) { modal(`${node}: nothing to clean up`, "<p>No af files on this node.</p>"); return; }
  const rows = plan.items.map((i, k) => `<tr><td><input type="checkbox" id="ci${k}" ${k === 0 ? "checked disabled" : ""}></td>
      <td><code>${esc(i.path)}</code><br><span class="card-sub">${esc(i.what)}</span></td><td>${i.mb.toLocaleString()} MB</td></tr>`).join("");
  modal(`${node}: clean up`, `<p>This stops and removes the agent and deletes:</p><table class="checks">${rows}</table>
    ${(plan.warnings || []).map((w) => `<p class="st warn">WARNING: ${esc(w)}</p>`).join("")}
    <p>Run history stays in the database on this computer. Type <b>${esc(node)}</b> to confirm:</p>
    <input id="confirm-name" class="field" autocomplete="off">
    <div class="card-actions"><button class="pill dark" id="do-cleanup" disabled>Delete</button></div>`);
  const input = $("#confirm-name"), go = $("#do-cleanup");
  input.oninput = () => { go.disabled = input.value.trim() !== node; };
  go.onclick = async () => {
    go.disabled = true; go.textContent = "Deleting…";
    try {
      const r = await api(`/api/nodes/${node}/cleanup`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm: node, data: !!(document.getElementById("ci1") || {}).checked }) });
      modal(`${node}: cleaned up`, `<p>Deleted ${r.items.map((i) => `<code>${esc(i.path)}</code>`).join(", ")}
        (${r.items.reduce((a, i) => a + i.mb, 0).toLocaleString()} MB).</p>`);
    } catch (e) { modal(`${node}: clean-up failed`, `<p>${esc(e.message)}</p>`); }
    refresh();
  };
}

function changesHTML(changes) {
  if (!changes || !changes.length) return "";
  return `<table class="checks">${changes.map(([item, state, detail]) =>
    `<tr><td class="st ${state === "changed" ? "warn" : "ok"}">${state.toUpperCase()}</td><td>${esc(item)}</td><td>${esc(detail)}</td></tr>`).join("")}</table>`;
}

async function act(node, action, button) {
  if (action === "cleanup") { try { await cleanupFlow(node); } catch (e) { modal(`${node}: clean-up`, `<p>${esc(e.message)}</p>`); } return; }
  if (action === "stop" && !confirm(`Stop the agent on ${node}?`)) return;
  if (action === "uninstall" && !confirm(`Uninstall the agent on ${node}? Runs, models and data stay.`)) return;
  button.disabled = true;
  const label = button.textContent;
  button.textContent = { check: "Checking…", install: "Installing…", start: "Starting…", stop: "Stopping…", uninstall: "Removing…" }[action] || label;
  try {
    if (action === "capabilities") {
      modal(`${node}: metrics captured`, capsHTML(await api(`/api/nodes/${node}/capabilities`)));
    } else if (action === "check") {
      const r = await api(`/api/nodes/${node}/agent/check`, { method: "POST" });
      modal(`${node}: ${r.ready ? "ready for an agent" : "not ready"}`,
        `<table class="checks">${r.checks.map((c) => `<tr><td class="st ${c.status}">${c.status.toUpperCase()}</td><td>${esc(c.item)}</td><td>${esc(c.detail)}</td></tr>`).join("")}</table>`);
    } else {
      const r = await api(`/api/nodes/${node}/agent/${action}`, { method: "POST" });
      const title = r.agent === "running" ? `${node}: agent running` : `${node}: agent ${r.agent}`;
      modal(title, (r.agent === "running" ? `<p>${esc(r.kind)} agent ${esc(r.version)} on ${esc(r.host)}, keeping its files in <code>${esc(r.root)}/.af-agent</code>.</p>` : "")
        + changesHTML(r.changes) + (r.capabilities ? capsHTML(r.capabilities) : ""));
    }
  } catch (e) {
    modal(`${node}: ${action} failed`, `<p>${esc(e.message)}</p>`);
  } finally {
    button.disabled = false; button.textContent = label;
    refresh();
  }
}

document.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-action]");
  if (b) act(b.dataset.node, b.dataset.action, b);
});
$("#modal-close").onclick = () => { $("#modal").hidden = true; };
$("#modal").onclick = (e) => { if (e.target.id === "modal") $("#modal").hidden = true; };
$("#refresh").onclick = refresh;
refresh();
setInterval(refresh, 3000);
