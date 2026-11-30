// Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0
// The Control Center top bar, shared by every page, with text size and dark mode.
// The setting is kept in this browser under the same key as the Help pages, so all pages agree.
const DISPLAY_KEY = "af-help-display";
function displayPrefs() {
  const prefs = { size: 15, theme: "light" };
  try { Object.assign(prefs, JSON.parse(localStorage.getItem(DISPLAY_KEY) || "{}")); } catch (e) { /* defaults */ }
  return prefs;
}
function applyDisplay(prefs) {
  document.documentElement.setAttribute("data-theme", prefs.theme);
  document.documentElement.style.setProperty("--zoom", prefs.size / 15);
  const t = document.getElementById("display-theme");
  if (t) { t.innerHTML = prefs.theme === "dark" ? "&#9728;" : "&#9790;"; t.title = prefs.theme === "dark" ? "Light mode" : "Dark mode"; }
  if (window.Chart) {  // chart text and gridlines follow the theme
    const dark = prefs.theme === "dark";
    Chart.defaults.color = dark ? "#a0a3ab" : "#6b6e76";
    Chart.defaults.borderColor = dark ? "#2c2e34" : "#f1f1f3";
    Object.values(Chart.instances || {}).forEach((c) => {
      Object.values(c.options.scales || {}).forEach((sc) => {
        if (sc.grid) sc.grid.color = Chart.defaults.borderColor;
        if (sc.ticks) sc.ticks.color = Chart.defaults.color;
      });
      c.update("none");
    });
  }
  window.dispatchEvent(new Event("af-display"));
}
applyDisplay(displayPrefs());
(function () {
  const links = [["/", "Dashboard"], ["/experiments", "Experiments"], ["/memory", "Memory"], ["/knowledge", "Knowledge"],
                 ["/start", "Getting started"], ["/help", "Help"], ["/cli", "CLI reference"]];
  const header = document.getElementById("topbar");
  const here = location.pathname;
  const extra = header.dataset.actions || "";
  header.className = "topbar";
  header.innerHTML = `<a class="wordmark" href="/">Control Center</a>
    <nav>${links.map(([href, label]) => `<a href="${href}"${href === here ? ' class="active"' : ""}>${label}</a>`).join("")}</nav>
    <div class="actions">
      <span class="display" role="toolbar" aria-label="Display">
        <button type="button" data-display="down" title="Smaller text" aria-label="Smaller text">A&minus;</button>
        <button type="button" data-display="up" title="Larger text" aria-label="Larger text">A+</button>
        <button type="button" data-display="theme" id="display-theme" aria-label="Toggle dark mode"></button>
      </span>${extra}</div>`;
  header.addEventListener("click", (e) => {
    const b = e.target.closest("[data-display]");
    if (!b) return;
    const prefs = displayPrefs();
    if (b.dataset.display === "down") prefs.size = Math.max(12, prefs.size - 1);
    if (b.dataset.display === "up") prefs.size = Math.min(22, prefs.size + 1);
    if (b.dataset.display === "theme") prefs.theme = prefs.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem(DISPLAY_KEY, JSON.stringify(prefs)); } catch (err) { /* this page only */ }
    applyDisplay(prefs);
    const frame = document.getElementById("doc");   // Help / CLI reference inside the page
    if (frame && frame.contentWindow) frame.contentWindow.postMessage({ afDisplay: prefs }, location.origin);
  });
  applyDisplay(displayPrefs());
  window.addEventListener("storage", (e) => { if (e.key === DISPLAY_KEY) applyDisplay(displayPrefs()); });
})();
