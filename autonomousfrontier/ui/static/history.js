// Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const EXAMPLES = {
  'Chip counts': 'SELECT chip,record_kind,COUNT(*) AS rows,COUNT(val_bpb) AS measured_scores\nFROM experiments GROUP BY chip,record_kind;',
  'Best measured Neuron': "SELECT exp_id,run,family,val_bpb,training_secs\nFROM measured_experiments ORDER BY val_bpb LIMIT 30;",
  'Compare all three chips': 'SELECT * FROM chip_comparison ORDER BY neuron_val_bpb LIMIT 30;',
  'DGX proposals': "SELECT exp_id,run,source_exp_id,source_val_bpb,val_bpb,generalization,porting_notes\nFROM experiments WHERE chip='dgx' LIMIT 20;",
  'MLX proposals': "SELECT exp_id,run,source_exp_id,generalization,porting_notes,validation_needed\nFROM experiments WHERE chip='mlx' LIMIT 20;",
  'Original code annotations': 'SELECT run,block,notes,explanation FROM code_blocks LIMIT 30;',
  'Parent comparisons': "SELECT e.run,p.run AS parent,e.val_bpb,p.val_bpb AS parent_bpb,e.val_bpb-p.val_bpb AS delta,l.method\nFROM neuron_source_experiments e JOIN lineage l ON l.exp_id=e.exp_id\nJOIN neuron_source_experiments p ON p.exp_id=l.parent_exp_id ORDER BY delta LIMIT 30;",
  'Diagnostics': 'SELECT run,candidate,kind,metric,value,verdict,details_json FROM diagnostics LIMIT 30;',
  'Short runs': 'SELECT * FROM short_runs LIMIT 30;',
  'Code coverage': 'SELECT source_status,COUNT(*) AS rows FROM experiment_sources GROUP BY source_status;',
  'Code text': "SELECT path,sha256,code FROM source_code WHERE path='experiments/oa454_gate_bias_on66/train.py';",
  'Settings to retune': "SELECT run,chip,retune_settings_json FROM transfer_hypotheses LIMIT 30;",
};
let page = 0, browseTotal = 0, resultData = null;
async function api(url, options) {
  const response = await fetch(url, options), value = await response.json();
  if (!response.ok) throw new Error(value.error || response.statusText);
  return value;
}
function report(error) { $('#error').textContent = error.message || String(error); }
function selectTab(id) {
  document.querySelectorAll('.tab-content').forEach(el => { el.hidden = el.id !== id; });
  document.querySelectorAll('[data-tab]').forEach(el => el.classList.toggle('active', el.dataset.tab === id));
}
function table(columns, rows) {
  return `<thead><tr>${columns.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>` +
    rows.map(row => `<tr>${row.map(v => `<td>${esc(v === null ? 'NULL' : typeof v === 'object' ? JSON.stringify(v) : v)}</td>`).join('')}</tr>`).join('') + '</tbody>';
}
function objectTable(value) {
  return `<div class="table-wrap"><table class="data">${table(['Field','Value'], Object.entries(value))}</table></div>`;
}
async function browse() {
  const q = new URLSearchParams({chip:$('#chip').value,kind:$('#kind').value,q:$('#search').value,page});
  const value = await api('/api/experiments?'+q); browseTotal = value.total;
  $('#browse-count').textContent = `${value.total} matching records · page ${page+1} · ${value.rows.length} shown`;
  $('#previous').disabled = page === 0; $('#next').disabled = (page+1)*100 >= browseTotal;
  $('#experiments').innerHTML = '<thead><tr><th>Run</th><th>Chip</th><th>Evidence</th><th>Target BPB</th><th>Source Neuron BPB</th><th>Family</th></tr></thead><tbody>' +
    value.rows.map(r => `<tr><td><button class="row-link" data-exp="${r.exp_id}">${esc(r.run)}</button><br><small class="muted">#${r.exp_id} · source #${r.source_exp_id}</small></td><td>${esc(r.chip)}</td><td><span class="tag ${r.record_kind}">${esc(r.record_kind)}</span></td><td class="num">${r.val_bpb === null ? 'Unmeasured' : r.val_bpb.toFixed(6)}</td><td class="num">${r.source_val_bpb.toFixed(6)}</td><td>${esc(r.family)}</td></tr>`).join('') + '</tbody>';
}
async function detail(id) {
  const b = await api('/api/experiments/'+id), r = b.record;
  $('#detail').hidden = false;
  $('#detail').innerHTML = `<h2>${esc(r.run)} · ${esc(r.chip)} <span class="tag ${r.record_kind}">${esc(r.record_kind)}</span></h2>
    <p>${esc(r.generalization)}</p><p>${esc(r.porting_notes)}</p><p>${esc(r.validation_needed)}</p>
    <h3>Original source code</h3><p><strong>${esc(b.source.source_status)}</strong> — ${esc(b.source.detail)}</p>` +
    b.files.map(f => `<button class="pill light small" data-source="${esc(f.path)}">${esc(f.path.split('/').pop())}</button>`).join(' ') +
    `<details><summary>Full enriched row · inherited source configuration</summary>${objectTable(r)}</details>
     <details><summary>Original Neuron row · all original fields</summary>${objectTable(b.original)}</details>
     <details><summary>Candidate settings · starting hypotheses</summary><pre class="json">${esc(JSON.stringify(JSON.parse(r.candidate_settings_json),null,2))}</pre></details>
     <details><summary>Hardware settings requiring retuning</summary><pre class="json">${esc(JSON.stringify(JSON.parse(r.retune_settings_json),null,2))}</pre></details>
     <details><summary>Linked evidence and documentation</summary><pre class="json">${esc(JSON.stringify(JSON.parse(r.evidence_json),null,2))}</pre></details>` +
    Object.entries(b.related).map(([name, rows]) => `<details><summary>${esc(name)} · ${rows.length} records</summary>${rows.length ? rows.map(objectTable).join('') : '<p>No linked records.</p>'}</details>`).join('');
  $('#detail').scrollIntoView({behavior:'smooth',block:'start'});
}
async function runQuery() {
  $('#status').textContent = 'Running…'; $('#error').textContent = '';
  try {
    const value = await api('/api/sql',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:$('#query').value})});
    resultData = value; $('#result').innerHTML = table(value.columns,value.rows);
    $('#status').textContent = `${value.rows.length}${value.truncated ? '+' : ''} rows · ${value.ms} ms${value.truncated ? ' · result capped; narrow the query' : ''}`;
  } catch (error) { resultData = null; $('#result').innerHTML = ''; $('#status').textContent = ''; report(error); }
}
async function files() {
  const b = await api('/api/files?'+new URLSearchParams({q:$('#file-search').value}));
  $('#file-count').textContent = `${b.total} matches · ${b.rows.length} shown`;
  $('#files').innerHTML = '<thead><tr><th>Archived source</th><th>Bytes</th><th>SHA-256</th></tr></thead><tbody>' +
    b.rows.map(r => `<tr><td><button class="row-link" data-source="${esc(r.path)}">${esc(r.path)}</button></td><td>${r.bytes}</td><td><code>${esc(r.sha256.slice(0,16))}</code></td></tr>`).join('')+'</tbody>';
}
async function source(path) {
  selectTab('code'); $('#source-panel').hidden = false; $('#source-title').textContent = path; $('#source-text').textContent = 'Loading…';
  const url = '/api/source?'+new URLSearchParams({path}), response = await fetch(url);
  if (!response.ok) throw new Error('Unable to read archived source');
  $('#source-text').textContent = await response.text(); $('#source-download').href = url;
  $('#source-download').download = path.split('/').pop(); $('#source-panel').scrollIntoView({behavior:'smooth',block:'start'});
}
document.addEventListener('click', e => {
  const tab = e.target.closest('[data-tab]'); if (tab) selectTab(tab.dataset.tab);
  const exp = e.target.closest('[data-exp]'); if (exp) detail(exp.dataset.exp).catch(report);
  const file = e.target.closest('[data-source]'); if (file) source(file.dataset.source).catch(report);
  const example = e.target.closest('[data-ex]'); if (example) { $('#query').value = EXAMPLES[example.dataset.ex]; runQuery(); }
  const schema = e.target.closest('[data-table]'); if (schema) { $('#query').value = `SELECT * FROM "${schema.dataset.table}" LIMIT 100;`; runQuery(); }
});
$('#filter').onclick = () => { page=0; browse().catch(report); }; $('#previous').onclick = () => { page--; browse().catch(report); };
$('#next').onclick = () => { page++; browse().catch(report); }; $('#run').onclick = runQuery; $('#file-filter').onclick = () => files().catch(report);
$('#search').onkeydown = e => { if (e.key === 'Enter') $('#filter').click(); }; $('#file-search').onkeydown = e => { if (e.key === 'Enter') $('#file-filter').click(); };
$('#query').onkeydown = e => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); runQuery(); } };
$('#csv').onclick = () => {
  if (!resultData) return;
  const lines = [resultData.columns,...resultData.rows].map(r => r.map(v => `"${String(v ?? '').replace(/"/g,'""')}"`).join(',')).join('\r\n');
  const url = URL.createObjectURL(new Blob([lines],{type:'text/csv;charset=utf-8'})), link = document.createElement('a');
  link.href=url; link.download='chip-history-query.csv'; link.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$('#theme').onclick = () => { const dark = document.documentElement.dataset.theme !== 'dark'; document.documentElement.dataset.theme = dark?'dark':'light'; $('#theme').textContent=dark?'Light mode':'Dark mode'; };
(async () => {
  const b = await api('/api/summary');
  $('#summary').innerHTML = b.counts.map(c => `<div class="tile"><div class="k">${esc(c.chip)} · ${esc(c.record_kind)}</div><div class="v">${c.rows} records</div><div class="s">${c.scored} measured scores</div></div>`).join('') +
    `<div class="tile"><div class="k">Code archive</div><div class="v">${b.provenance.code.files} files</div><div class="s">${b.provenance.code.distinct_blobs} distinct sources</div></div>`;
  $('#schema').innerHTML = '<div class="card-title">Tables and views</div>' + b.objects.map(o => `<details><summary>${esc(o.name)} <span class="muted">${o.rows}</span></summary><button data-table="${esc(o.name)}">Browse ${esc(o.type)}</button><ul>${o.columns.map(c=>`<li><code>${esc(c.name)}</code> ${esc(c.type)}</li>`).join('')}</ul></details>`).join('');
  $('#examples').innerHTML = Object.keys(EXAMPLES).map(k=>`<button class="pill light small" data-ex="${esc(k)}">${esc(k)}</button>`).join(' ');
  $('#provenance').innerHTML = `<p><code>${esc(b.database)}</code></p><pre class="json">${esc(JSON.stringify(b.provenance,null,2))}</pre>`;
  $('#docs').innerHTML = Object.entries(b.provenance.documentation).map(([k,v])=>`<p><a href="${esc(v)}" target="_blank" rel="noopener noreferrer">${esc(k)}</a></p>`).join('');
  await Promise.all([browse(),files(),runQuery()]);
})().catch(report);
