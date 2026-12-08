/* F1 Pit Wall Intelligence — dashboard client.
 * Every number shown is fetched from the FastAPI backend, which runs the
 * original LightGBM / XGBoost packages and the notebook's Genetic Algorithm.
 */
"use strict";

const COLORS = { SOFT: "#ff3b3b", MEDIUM: "#ffd12e", HARD: "#eceff3" };
const SCEN_COLORS = ["#b36bff", "#2ec5ff", "#22d47b", "#ffb020", "#ff6fae", "#9aa4b2"];
const WX = [
  { key: "air_temp", col: "Weather_AirTemp", label: "Air temp", unit: "°C", step: 0.1 },
  { key: "track_temp", col: "Weather_TrackTemp", label: "Track temp", unit: "°C", step: 0.1 },
  { key: "humidity", col: "Weather_Humidity", label: "Humidity", unit: "%", step: 0.5 },
  { key: "pressure", col: "Weather_Pressure", label: "Pressure", unit: "hPa", step: 0.1 },
  { key: "wind_speed", col: "Weather_WindSpeed", label: "Wind", unit: "m/s", step: 0.1 },
];

const S = {
  version: null,
  meta: null, race: null, gp: "Saudi_Arabian_Grand_Prix", year: 2023,
  compounds: ["SOFT", "MEDIUM", "HARD"], weather: {}, opt: null, deg: null,
  scenarios: [], charts: {},
};

const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, html = "") => { const e = document.createElement(tag); Object.assign(e, attrs); if (html) e.innerHTML = html; return e; };

// ------------------------------------------------------------------ formatting
const fmtRace = (s) => { if (s == null || !isFinite(s)) return "—"; const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s - h * 3600 - m * 60; return `${h}:${String(m).padStart(2, "0")}:${r.toFixed(3).padStart(6, "0")}`; };
const fmtLap = (s) => { if (s == null || !isFinite(s)) return "—"; const m = Math.floor(s / 60); return `${m}:${(s - m * 60).toFixed(3).padStart(6, "0")}`; };
const fmtGap = (s, d = 3) => (s == null || !isFinite(s)) ? "—" : (s >= 0 ? "+" : "−") + Math.abs(s).toFixed(d);
const circ = (gp) => S.meta.circuits.find((c) => c.grand_prix === gp);
const raceLaps = () => Number($("in-laps").value) || circ(S.gp).race_laps;
const MAX_AGE = () => S.meta.ga.max_tyre_age;

// ------------------------------------------------------------------ api
async function api(path, body) {
  // Every model call uses the final stack (LightGBM + X1).
  if (S.version && path !== "/api/meta") {
    if (body) {
      body = { model_version: S.version, ...body };
      if (path === "/api/degradation" && !body.weather && S.weather.track_temp != null) body.weather = { ...S.weather };
    } else if (!path.includes("model_version=")) path += (path.includes("?") ? "&" : "?") + "model_version=" + S.version;
  }
  const opts = body ?{ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    let d = data.detail;
    if (Array.isArray(d)) d = d.map((x) => `${(x.loc || []).slice(1).join(".")}: ${x.msg}`).join("; ");
    throw new Error(d || `HTTP ${r.status}`);
  }
  return data;
}

function raceInputs() {
  const team = selectedTeam();
  return {
    grand_prix: S.gp, year: S.year, race_laps: raceLaps(), weather: { ...S.weather },
    pit_stop_penalty: Number($("in-penalty").value), position_start: Number($("in-pos").value),
    deg_multiplier: Number($("in-deg").value), compounds: S.compounds, team: team || null,
    driver: selectedDriver(), team_specific: teamSpecific(),
  };
}
function selectedDriver() { return $("in-driver").value || null; }
// Team-specific strategy: a driver is selected and the switch is on (pace, grid, tyre pace loss and pit loss from data)
function teamSpecific() { return !!selectedDriver() && $("in-teamspec").checked; }
function selectedTeam() { const d = selectedDriver(); if (!d || !S.race) return null; const r = S.race.drivers.find((x) => x.driver === d); return r ? r.team : null; }

// ------------------------------------------------------------------ ui helpers
function setStatus(kind, text) { const s = $("hdr-status"); s.className = "v status " + kind; s.innerHTML = `<i></i>${text}`; }
function loader(on, text) { $("loader").classList.toggle("on", on); if (text) $("loader-text").textContent = text; }
function log(line) { $("run-log").textContent = line; }
function alerts(list) {
  const box = $("alerts"); box.innerHTML = "";
  list.forEach(([kind, msg]) => box.appendChild(el("div", { className: "alert " + kind }, msg)));
}

const titleCase = (c) => c[0] + c.slice(1).toLowerCase();

function strategyBar(target, strategy, total, opts = {}) {
  target.innerHTML = "";
  let start = 1;
  strategy.forEach((s, i) => {
    const end = start + s.laps - 1;
    const seg = el("div", { className: "seg " + s.compound });
    seg.dataset.tip = `<b>Stint ${i + 1} · ${titleCase(s.compound)}</b><br>Laps ${start}–${end} (${s.laps} laps)` +
      (i < strategy.length - 1 ? `<br>Pit stop at the end of lap ${end}` : "<br>Runs to the flag");
    seg.style.flex = `${s.laps} 0 0`;
    seg.textContent = opts.noText ? "" : (opts.short ? `${s.compound[0]}${s.laps}` : `${s.compound} · ${s.laps}`);
    target.appendChild(seg);
    start = end + 1;
  });
}
function chips(strategy) { return strategy.map((s) => `<span class="chip ${s.compound}">${s.compound[0]}</span> ${s.laps}`).join(" → "); }

// Hover tooltip for anything with data-tip (strategy-bar segments).
function initTooltips() {
  const tip = $("tip");
  const place = (e) => {
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.min(window.innerWidth - w - 8, e.clientX + pad) + "px";
    tip.style.top = (e.clientY - h - pad < 8 ? e.clientY + pad : e.clientY - h - pad) + "px";
  };
  document.addEventListener("mouseover", (e) => {
    const t = e.target.closest("[data-tip]");
    if (!t) return;
    tip.innerHTML = t.dataset.tip; tip.classList.add("on"); place(e);
  });
  document.addEventListener("mousemove", (e) => { if (tip.classList.contains("on")) place(e); });
  document.addEventListener("mouseout", (e) => { if (e.target.closest("[data-tip]") && !e.relatedTarget?.closest?.("[data-tip]")) tip.classList.remove("on"); });
}

Chart.defaults.font.family = "Inter, system-ui, sans-serif";
Chart.defaults.font.size = 12;
Chart.defaults.plugins.legend.labels.boxWidth = 12;
Chart.defaults.animation.duration = 350;
Chart.defaults.plugins.tooltip.borderWidth = 1;
Chart.defaults.plugins.tooltip.padding = 9;

// ------------------------------------------------------------------ light / dark theme for charts (toggle: theme.js)
// Charts are drawn with the dark palette; in light mode the few dark-specific colours are swapped (data colours unchanged).
const LIGHT_SWAP = { "#eceff3": "#9aa3ae", "#f2f4f7": "#1b1f24", "#e8ecf1": "#1b1f24", "#1c2026": "#e6e9ed",
  "#22262d": "#dde1e7", "#aab2be": "#4a5260" };   // last two: Chart.js copies the default grid / tick colours into each chart
const DARK_SWAP = Object.fromEntries(Object.entries(LIGHT_SWAP).map(([a, b]) => [b, a]));
const isLight = () => !!(window.THEME && window.THEME.isLight());
const INK = () => (isLight() ? "#1b1f24" : "#f2f4f7");
function swapColours(obj, map, depth = 0) {
  if (!obj || depth > 6) return;
  for (const k of Object.keys(obj)) {
    const v = obj[k];
    if (typeof v === "string") { const r = map[v.toLowerCase()]; if (r) obj[k] = r; }
    else if (Array.isArray(v)) v.forEach((x, i) => { if (typeof x === "string") { const r = map[x.toLowerCase()]; if (r) v[i] = r; } else if (x && typeof x === "object" && k !== "data") swapColours(x, map, depth + 1); });
    else if (v && typeof v === "object" && [Object.prototype, null].includes(Object.getPrototypeOf(v))) swapColours(v, map, depth + 1);   // Chart.js scale options use Object.create(null)
  }
}
function applyChartDefaults() {
  const L = isLight();
  Chart.defaults.color = L ? "#4a5260" : "#aab2be";
  Chart.defaults.borderColor = L ? "#dde1e7" : "#22262d";
  Chart.defaults.plugins.tooltip.backgroundColor = L ? "#ffffff" : "#050607";
  Chart.defaults.plugins.tooltip.borderColor = L ? "#c5cbd3" : "#2f343d";
  Chart.defaults.plugins.tooltip.titleColor = L ? "#14171c" : "#ffffff";
  Chart.defaults.plugins.tooltip.bodyColor = L ? "#14171c" : "#ffffff";
  COLORS.HARD = L ? "#9aa3ae" : "#eceff3";
}
applyChartDefaults();
window.addEventListener("themechange", () => {
  applyChartDefaults();
  const map = isLight() ? LIGHT_SWAP : DARK_SWAP;
  Object.values(S.charts).forEach((c) => { if (!c || !c.config) return; c.config.data.datasets.forEach((d) => swapColours(d, map)); swapColours(c.config.options, map); c.update("none"); });
  if (typeof renderTimeline === "function" && SIM?.data) { try { renderTimeline(); goLap(SIM.lap, { silent: true }); } catch (_) { /* not ready */ } }
  if (typeof renderTyreLife === "function") try { renderTyreLife(); } catch (_) { /* not ready */ }
});
// Vertical crosshair at the hovered (or replay-selected) lap on line charts.
Chart.register({
  id: "crosshair",
  afterDatasetsDraw(c) {
    if (c.config.type !== "line") return;
    const act = c.tooltip?.getActiveElements?.() || [];
    if (!act.length) return;
    const x = act[0].element.x, { top, bottom } = c.chartArea, g = c.ctx;
    g.save(); g.strokeStyle = isLight() ? "rgba(20,23,28,.35)" : "rgba(230,233,239,.4)"; g.lineWidth = 1; g.setLineDash([3, 3]);
    g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke(); g.restore();
  },
});
function chart(id, config) {
  if (S.charts[id]) S.charts[id].destroy();
  config.options = Object.assign({ responsive: true, maintainAspectRatio: false, interaction: { mode: "index", intersect: false } }, config.options || {});
  if (isLight()) { (config.data?.datasets || []).forEach((d) => swapColours(d, LIGHT_SWAP)); swapColours(config.options, LIGHT_SWAP); }
  S.charts[id] = new Chart($(id), config);
  return S.charts[id];
}
const axis = (title, extra = {}) => Object.assign({ title: { display: !!title, text: title }, grid: { color: "#1c2026" } }, extra);

// ------------------------------------------------------------------ model set
const curSet = () => S.meta.sets[S.version];
function setVersion(v) {
  S.version = v;
  const M = curSet();
  WX.forEach((w) => {
    const [lo, hi] = M.xgboost.weather_range[w.col];
    const row = $("wxrow-" + w.key);
    if (row) { row.querySelector("em").textContent = `${lo}–${hi}`; const i = $("wx-" + w.key); if (i.value !== "") i.oninput(); }
  });
  $("weather-hint").textContent = M.lightgbm.uses_weather
    ? "Weather feeds the XGBoost lap-time model; track temperature also feeds the v2 LightGBM degradation model."
    : "Weather feeds the XGBoost lap-time model. The submitted LightGBM degradation model has no weather inputs.";
  $("version-hint").textContent = "";
  $("hdr-models").textContent = "LightGBM + X1 + GA";
}

// ------------------------------------------------------------------ init
async function init() {
  try {
    S.meta = await api("/api/meta");
    S.version = "x1";   // final model decision: X1 everywhere; original XGBoost only for comparison
  } catch (e) { setStatus("err", "Backend offline"); alerts([["err", "Cannot reach the backend: " + e.message]]); return; }
  buildControls();
  await selectCircuit(S.gp);
  setStatus("ok", "Models loaded");
  runAll();
}

function buildControls() {
  const picker = $("circuit-picker");
  S.meta.circuits.forEach((c) => {
    const b = el("button", { className: "circuit-btn", type: "button" }, `<span>${c.name}<small>${c.full}</small></span><span class="laps">${c.race_laps} L</span>`);
    b.dataset.gp = c.grand_prix;
    b.onclick = () => selectCircuit(c.grand_prix).then(runAll);
    picker.appendChild(b);
  });
  const ys = $("in-year");
  S.meta.years.forEach((y) => ys.appendChild(el("option", { value: y, textContent: y })));
  ys.value = S.year;
  ys.onchange = () => { S.year = Number(ys.value); selectCircuit(S.gp).then(runAll); };

  const ct = $("compound-toggles");
  S.meta.compounds.forEach((c) => {
    const b = el("button", { className: `ctog on ${c}`, type: "button", textContent: c });
    b.onclick = () => {
      const on = S.compounds.includes(c);
      if (on && S.compounds.length <= 2) { alerts([["err", "At least two compounds are required (the GA strategy rules need two different compounds)."]]); return; }
      S.compounds = on ? S.compounds.filter((x) => x !== c) : S.meta.compounds.filter((x) => x === c || S.compounds.includes(x));
      b.classList.toggle("on", !on);
    };
    ct.appendChild(b);
  });

  const wx = $("weather-inputs");
  WX.forEach((w) => {
    const row = el("div", { className: "wx-row", id: "wxrow-" + w.key }, `<div class="lab"><span>${w.label} (${w.unit})</span><em></em></div>`);
    const inp = el("input", { type: "number", step: w.step, id: "wx-" + w.key });
    inp.oninput = () => {
      const [lo, hi] = curSet().xgboost.weather_range[w.col];
      S.weather[w.key] = Number(inp.value);
      row.classList.toggle("out", S.weather[w.key] < lo || S.weather[w.key] > hi);
    };
    row.appendChild(inp); wx.appendChild(row);
  });

  setVersion("x1");
  $("btn-reset-weather").onclick = () => { setWeather(S.race.weather); };

  [["in-penalty", "lbl-penalty", (v) => `${v} s`], ["in-deg", "lbl-deg", (v) => `×${Number(v).toFixed(2)}`], ["in-pos", "lbl-pos", (v) => v], ["in-progress", "lbl-progress", (v) => `${Math.round(v * 100)}%`]]
    .forEach(([i, l, f]) => { const inp = $(i); const upd = () => { $(l).textContent = f(inp.value); }; inp.addEventListener("input", upd); upd(); });
  $("in-progress").addEventListener("change", runTyres);
  $("in-fresh").addEventListener("change", runTyres);
  $("in-driver").onchange = () => { updateHeader(); runAll(); };
  $("in-teamspec").onchange = () => { updateHeader(); runAll(); };
  ["in-lap", "in-compound", "in-age"].forEach((i) => $(i).addEventListener("change", () => schedulePace(0)));

  document.querySelectorAll("#tabs button").forEach((b) => b.onclick = () => showTab(b.dataset.tab));
  window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));
  if (location.hash) showTab(location.hash.slice(1));
  // single-lap prediction card (Race Pace)
  $("lp-run").onclick = runLapPrediction;
  ["lp-compound", "lp-age", "lp-lap"].forEach((i) => $(i).addEventListener("change", runLapPrediction));
  $("btn-run").onclick = runAll;
  $("sim-add").onclick = () => { addScenario(`Scenario ${String.fromCharCode(65 + S.scenarios.length)}`, [{ compound: "MEDIUM", laps: Math.floor(raceLaps() / 2) }, { compound: "HARD", laps: raceLaps() - Math.floor(raceLaps() / 2) }]); };
  $("sim-run").onclick = runSimulator;
  initTooltips();
  initSimulation();
}

async function selectCircuit(gp) {
  S.gp = gp;
  document.querySelectorAll(".circuit-btn").forEach((b) => b.classList.toggle("active", b.dataset.gp === gp));
  $("in-laps").value = circ(gp).race_laps;
  S.race = await api(`/api/race?grand_prix=${gp}&year=${S.year}`);
  const prev = $("in-driver").value;
  const sel = $("in-driver");
  sel.innerHTML = '<option value="">Team-neutral (GA default)</option>';
  S.race.drivers.forEach((d) => sel.appendChild(el("option", { value: d.driver, textContent: `${d.driver} · ${d.team}` })));
  if (S.race.drivers.some((d) => d.driver === prev)) sel.value = prev;
  setWeather(S.race.weather);
  $("in-lap").max = circ(gp).race_laps;
  updateHeader();
  renderTrack();
}

function setWeather(w) {
  WX.forEach((x) => { const i = $("wx-" + x.key); i.value = Number(w[x.key]).toFixed(x.key === "humidity" ? 1 : 2); i.oninput(); });
}

function updateHeader() {
  const c = circ(S.gp);
  $("hdr-circuit").textContent = c.full;
  $("hdr-year").textContent = S.year;
  const d = selectedDriver();
  $("hdr-driver").textContent = d ? `${d} · ${selectedTeam()}` : "Team-neutral";
  $("driver-hint").textContent = !d ? "The GA in the notebook is team-neutral (median qualifying gap)."
    : teamSpecific() ? `Strategy uses ${d}'s and ${selectedTeam()}'s historical data: pace, grid, tyre pace loss and pit-stop loss (below).`
    : `Using ${selectedTeam()}'s qualifying gap to pole (${fmtGap(S.race.team_qgaps[selectedTeam()])} s) as the XGBoost TeamQGap input.`;
}

// ------------------------------------------------------------------ run
async function runAll() {
  const btn = $("btn-run");
  btn.disabled = true; setStatus("busy", "Running"); loader(true, "LightGBM · XGBoost · Genetic Algorithm…");
  const t0 = performance.now();
  const warn = [];
  try {
    const base = raceInputs();
    log("Running tyre and pace models…");
    await Promise.all([runTyres(), runPace(warn)]);
    log("Running the Genetic Algorithm (30 × 50)…");
    loader(true, `Genetic Algorithm · population ${$("in-pop").value} × ${$("in-gen").value} generations…`);
    S.opt = await api("/api/strategy/optimise", {
      ...base, seed: Number($("in-seed").value), population_size: Number($("in-pop").value),
      generations: Number($("in-gen").value), crossover_rate: Number($("in-cx").value), mutation_rate: Number($("in-mut").value),
    });
    warn.push(...S.opt.warnings);
    renderOverview(); renderStrategy(); renderAssumptions();
    runLapPrediction();
    log("Evaluating pit windows for the race simulation…");
    await prepareRace();
    await seedScenarios(); await runSimulator();
    await runWeatherSensitivity();
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    log(`Done in ${secs}s · GA ${S.opt.elapsed_seconds.toFixed(1)}s · ${S.opt.history.length - 1} generations`);
    setStatus("ok", "Analysis ready");
    showAlerts(warn);
  } catch (e) {
    setStatus("err", "Error"); alerts([["err", e.message]]); log("Error: " + e.message);
  } finally { btn.disabled = false; loader(false); }
}

function showAlerts(warn) {
  const list = [];
  // Weather outside the training range is shown on the Track & Weather tab, not as a banner.
  [...new Set(warn)].filter((w) => !/outside its training range/.test(w)).forEach((w) => {
    if (/tyre ages exceed/.test(w)) w = `Race Pace: some requested tyre ages are older than any seen in XGBoost training (max ${Object.entries(curSet().xgboost.max_age).map(([c, a]) => `${c[0]}${a}`).join("/")}); those laps are extrapolations.`;
    list.push(["", w]);
  });
  if (S.gp === "Abu_Dhabi_Grand_Prix") list.push(["info", "Yas Marina is the unseen test circuit: both XGBoost versions were trained on Jeddah and Silverstone only."]);
  if (S.opt && S.opt.context.deg_multiplier !== 1) list.push(["info", `Degradation scenario ×${S.opt.context.deg_multiplier}: the LightGBM within-stint increment is scaled (notebook §13 used ×1.5 and ×2 because Objective 1 under-predicted degradation on its holdout).`]);
  alerts(list);
}

// ------------------------------------------------------------------ overview
function showTab(name) {
  if (!document.getElementById("tab-" + name)) return;
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + name));
  if (location.hash.slice(1) !== name) history.replaceState(null, "", "#" + name);
  Object.values(S.charts).forEach((c) => c.resize());
  if (name === "pace" && S.paceStale) schedulePace(0);
}

function warnList(target, items) {
  target.innerHTML = items.length ? items.map(([k, m]) => `<div class="alert ${k}">${m}</div>`).join("") : "";
}

async function runLapPrediction() {
  const sched = circ(S.gp).race_laps;
  const lap = Math.max(1, Math.min(Number($("lp-lap").value) || 1, sched));
  $("lp-lap").max = sched;
  const body = { grand_prix: S.gp, year: S.year, compound: $("lp-compound").value, tyre_age: Math.max(1, Number($("lp-age").value) || 1),
                 lap_number: lap, team: selectedTeam(), weather: { ...S.weather } };
  try {
    const r = await api("/api/pace/lap", body);
    $("lp-time").textContent = `${r.lap_time.toFixed(3)} s`;
    $("lp-sub").textContent = `${fmtLap(r.lap_time)} · +${r.gap_to_pole.toFixed(3)} s to pole · ${r.compound} age ${r.tyre_age} on lap ${r.lap_number}${r.fresh_tyre ? "" : " (used set)"}`;
    const w = r.weather_checks.filter((x) => !x.within).map((x) => ["", `<b>${x.variable.replace("_", " ")}</b> ${x.value.toFixed(2)} is outside the X1 training range (${x.min}–${x.max}). The value is used as entered; the prediction is an extrapolation.`]);
    if (!r.tyre_age_check.within) w.push(["", `Tyre age ${r.tyre_age} is older than any ${r.compound} tyre in the training data (max ${r.tyre_age_check.max_seen_in_training}). The prediction is an extrapolation.`]);
    warnList($("lp-warn"), w);
  } catch (e) { $("lp-time").textContent = "—"; $("lp-sub").textContent = ""; warnList($("lp-warn"), [["err", e.message]]); }
}

function renderAssumptions() {
  const a = S.opt.assumptions, box = $("ga-assumptions");
  if (!a) { box.innerHTML = ""; return; }
  const kv = (k, v) => `<div class="as-row"><span>${k}</span><span>${v}</span></div>`;
  const w = a.weather;
  box.innerHTML = `
    <div class="as-col"><h5>Models</h5>
      ${kv("Tyre degradation", a.models.tyre_degradation)}${kv("Lap time", a.models.lap_time)}${kv("Optimiser", a.models.optimiser)}
      <h5>Fitness function</h5>
      ${kv("Lap time", a.lap_time_formula)}${kv("Race time", a.race_time_formula)}${kv("Double counting", a.double_counting)}</div>
    <div class="as-col"><h5>Inputs used in this run</h5>
      ${kv("Race distance", a.race_laps + " laps")}${kv("Pit-stop loss", a.pit_stop_loss_s + " s per stop")}
      ${kv("Degradation multiplier", "×" + a.degradation_multiplier)}${kv("Pole reference", fmtLap(a.pole_time))}
      ${kv("FP long-run degradation", a.fp_long_run_deg.toFixed(4) + " s/lap")}${kv("LightGBM grid position", a.lightgbm_position_start)}
      ${kv("LightGBM race progress", a.lightgbm_race_progress)}${kv("Team qualifying gap", a.team_qgap.toFixed(3) + " s — " + a.team_qgap_source)}
      ${kv("Weather", `${w.air_temp.toFixed(1)}°C air · ${w.track_temp.toFixed(1)}°C track · ${w.humidity.toFixed(0)}% · ${w.pressure.toFixed(1)} hPa · ${w.wind_speed.toFixed(1)} m/s`)}</div>
    <div class="as-col"><h5>Strategy constraints</h5>
      ${kv("Stints", a.constraints.stints)}${kv("Minimum stint", a.constraints.min_stint_laps + " laps")}
      ${kv("Max tyre age", Object.entries(a.constraints.max_tyre_age).map(([c, v]) => c[0] + v).join(" / "))}
      ${kv("Compounds", a.constraints.distinct_compounds + " of " + a.constraints.allowed_compounds.join(", "))}
      <h5>GA settings</h5>
      ${kv("Population × generations", a.ga_config.population_size + " × " + a.ga_config.generations)}
      ${kv("Crossover / mutation", a.ga_config.crossover_rate + " / " + a.ga_config.mutation_rate)}
      ${kv("Tournament / elitism", a.ga_config.tournament_size + " / " + a.ga_config.elite_count)}
</div>`;
}

function renderOverview() {
  const o = S.opt, c = o.context;
  $("ov-scenario").textContent = `${circ(S.gp).full} · ${S.year}`;
  $("ov-scenario-sub").textContent = `${c.race_laps} laps · pit loss ${c.pit_stop_penalty} s · ${selectedDriver() ? selectedDriver() + " (" + selectedTeam() + ")" : "team-neutral"} · degradation ×${c.deg_multiplier}`;
  $("ov-scenario-tag").textContent = `GA seed ${o.seed} · ${o.config.population_size}×${o.config.generations}`;
  $("ov-pole").textContent = fmtLap(c.pole_time);
  $("ov-fp").textContent = c.fp_long_run_deg.toFixed(4);

  const t = $("ov-alts");
  t.innerHTML = "<tr><th>#</th><th>Strategy</th><th class='num'>Race time</th><th class='num'>Gap</th><th></th></tr>";
  o.alternatives.slice(0, 6).forEach((a, i) => {
    const tr = el("tr", { className: i === 0 ? "best" : "" },
      `<td>${i + 1}</td><td>${chips(a.strategy)}</td><td class="num">${fmtRace(a.estimated_race_time)}</td><td class="num ${i ? "" : "purple"}">${i ? fmtGap(a.gap_to_best) : "Best"}</td><td></td>`);
    tr.lastChild.appendChild(simulateButton(i ? `GA option ${i + 1}` : "GA recommended", a.strategy));
    t.appendChild(tr);
  });
  if (o.baseline) t.appendChild(el("tr", {}, `<td>—</td><td>${chips(o.baseline.strategy)} <span class="tag">fixed baseline</span></td><td class="num">${fmtRace(o.baseline.estimated_race_time)}</td><td class="num">${fmtGap(o.baseline.gap_to_best)}</td><td></td>`));
}

// "Simulate": copy a strategy into the Strategy Simulator and score it there.
function simulateButton(name, strategy) {
  const b = el("button", { className: "btn small", type: "button", textContent: "Simulate" });
  b.title = "Open this strategy in the Strategy Simulator";
  b.onclick = async () => {
    const key = JSON.stringify(strategy.map((s) => [s.compound, s.laps]));
    if (!S.scenarios.some((sc) => JSON.stringify(sc.strategy.map((s) => [s.compound, s.laps])) === key)) addScenario(name, strategy);
    showTab("sim");
    await runSimulator();
  };
  return b;
}

// ------------------------------------------------------------------ tyres
async function runTyres() {
  const comps = S.meta.compounds;
  const base = { grand_prix: S.gp, year: S.year, position_start: Number($("in-pos").value), fresh_tyre: $("in-fresh").checked };
  const progress = Number($("in-progress").value);
  const cur = $("in-compound").value;
  const progs = [0.1, 0.3, 0.5, 0.7, 0.9];
  const [deg, ...byProg] = await Promise.all([
    api("/api/degradation", { ...base, compounds: comps, race_progress: progress, max_tyre_life: 45 }),
    ...progs.map((p) => api("/api/degradation", { ...base, compounds: [cur], race_progress: p, max_tyre_life: 45 })),
  ]);
  S.deg = deg;
  const ages = deg.curves.SOFT.tyre_life;
  const mult = Number($("in-deg").value);
  chart("ch-deg", {
    type: "line",
    data: { labels: ages, datasets: comps.map((c) => ({ label: c, data: deg.curves[c].deg_delta.map((v, i) => (ages[i] <= MAX_AGE()[c] ? v : null)), borderColor: COLORS[c], backgroundColor: COLORS[c], pointRadius: 0, borderWidth: 2.5, spanGaps: false }))
      .concat(comps.map((c) => ({ label: `${c} beyond GA limit`, data: deg.curves[c].deg_delta.map((v, i) => (ages[i] >= MAX_AGE()[c] ? v : null)), borderColor: COLORS[c], borderDash: [3, 4], pointRadius: 0, borderWidth: 1 }))) },
    options: { scales: { x: axis("Tyre life (laps)"), y: axis("Predicted DegDelta (s)") }, plugins: { legend: { labels: { filter: (i) => !i.text.includes("beyond") } } } },
  });
  const t = $("deg-table");
  t.innerHTML = "<tr><th>Compound</th><th class='num'>Age 1</th><th class='num'>Age 10</th><th class='num'>Age 20</th><th class='num'>Max age</th></tr>";
  comps.forEach((c) => { const d = deg.curves[c].deg_delta; t.appendChild(el("tr", {}, `<td><span class="chip ${c}">${c[0]}</span> ${c}</td><td class="num">${d[0].toFixed(3)}</td><td class="num">${d[9].toFixed(3)}</td><td class="num">${d[19].toFixed(3)}</td><td class="num">${MAX_AGE()[c]}</td>`)); });
  t.appendChild(el("tr", {}, `<td colspan="5" class="hint">FP_LongRunDeg ${deg.fp_long_run_deg.toFixed(4)} · grid pos ${deg.position_start} · progress ${Math.round(progress * 100)}%</td>`));

  const marks = [10, 20, 30];
  chart("ch-deg-bars", {
    type: "bar",
    data: { labels: marks.map((m) => `${m} laps`), datasets: comps.map((c) => ({ label: c, backgroundColor: COLORS[c], data: marks.map((m) => (m <= MAX_AGE()[c] ? deg.curves[c].increment[m - 1] * mult : null)) })) },
    options: { scales: { y: axis("Seconds slower than lap 1 of stint") } },
  });
  const fp = S.meta.circuits;
  chart("ch-fp", {
    type: "bar",
    data: { labels: fp.map((c) => c.name), datasets: S.meta.years.map((y, i) => ({ label: String(y), data: fp.map((c) => c.fp_long_run_deg[y]), backgroundColor: ["#5d6673", "#8b95a3", "#e10600"][i] })) },
    options: { scales: { y: axis("FP_LongRunDeg (s/lap)") } },
  });
  chart("ch-deg-progress", {
    type: "line",
    data: { labels: ages, datasets: byProg.map((r, i) => ({ label: `${Math.round(progs[i] * 100)}% race`, data: r.curves[cur].deg_delta.map((v, j) => (ages[j] <= MAX_AGE()[cur] ? v : null)), borderColor: `rgba(${cur === "SOFT" ? "255,59,59" : cur === "MEDIUM" ? "255,209,46" : "236,239,243"},${0.25 + i * 0.18})`, pointRadius: 0, borderWidth: 2 })) },
    options: { scales: { x: axis("Tyre life"), y: axis("DegDelta (s)") } },
  });
  renderTyreLife();
}

// ------------------------------------------------------------------ pace
async function runPace(warn = []) {
  const lap = Math.max(1, Math.min(Number($("in-lap").value) || 1, circ(S.gp).race_laps));
  const age = Math.max(1, Number($("in-age").value) || 1);
  const n =Math.max(1, Math.min(circ(S.gp).race_laps - lap + 1, 25));
  const driver = selectedDriver();
  const [stint, avp] = await Promise.all([
    api("/api/pace/stint", { grand_prix: S.gp, year: S.year, compound: $("in-compound").value, start_lap: lap, n_laps: n, start_tyre_age: age, team: selectedTeam(), weather: { ...S.weather } }),
    api(`/api/pace/actual-vs-predicted?grand_prix=${S.gp}&year=${S.year}${driver ? "&driver=" + driver : ""}`),
  ]);
  warn.push(...stint.warnings);
  S.avp = avp; renderStints(avp); renderDriverQuick();
  chart("ch-stint", {
    type: "line",
    data: { labels: stint.lap_numbers, datasets: S.meta.compounds.map((c) => ({ label: c, data: stint.predictions[c], borderColor: COLORS[c], pointRadius: c === stint.selected ? 2 : 0, borderWidth: c === stint.selected ? 2.5 : 1.2 })) },
    options: { scales: { x: axis("Lap"), y: axis("Predicted lap time (s)") }, plugins: { tooltip: { callbacks: { afterTitle: (it) => `Tyre age ${stint.tyre_age[it[0].dataIndex]}` } } } },
  });
  $("pace-hint").textContent = `Pole ${fmtLap(stint.pole_time)} · TeamQGap ${stint.team_qgap.toFixed(3)} s (${stint.team_qgap_source}) · ${stint.fresh_tyre ? "fresh set" : "used set"}. XGBoost's own metadata reports weak tyre-age and compound sensitivity, so the lines sit close together.`;
  const pt = $("pace-table");
  pt.innerHTML = "<tr><th>Compound</th><th class='num'>First lap</th><th class='num'>Mean</th><th class='num'>Stint total</th></tr>";
  const totals = S.meta.compounds.map((c) => stint.predictions[c].reduce((a, b) => a + b, 0));
  const bestT = Math.min(...totals);
  S.meta.compounds.forEach((c, i) => { const p = stint.predictions[c]; pt.appendChild(el("tr", { className: c === stint.selected ? "sel" : "" }, `<td><span class="chip ${c}">${c[0]}</span> ${c}</td><td class="num">${fmtLap(p[0])}</td><td class="num">${fmtLap(totals[i] / p.length)}</td><td class="num">${totals[i] === bestT ? "<span class='purple'>best</span>" : fmtGap(totals[i] - bestT)}</td>`)); });

  // actual vs predicted
  $("avp-field").textContent = `field MAE ${avp.field.mae.toFixed(3)} s · ${avp.field.n} laps`;
  const at = $("avp-table");
  at.innerHTML = "<tr><th>Driver</th><th>Team</th><th class='num'>Laps</th><th class='num'>Actual med.</th><th class='num'>Pred. med.</th><th class='num'>MAE</th></tr>";
  avp.by_driver.forEach((d) => at.appendChild(el("tr", { className: d.Driver === driver ? "sel" : "" }, `<td>${d.Driver}</td><td>${d.Team}</td><td class="num">${d.n}</td><td class="num">${fmtLap(d.actual_median)}</td><td class="num">${fmtLap(d.predicted_median)}</td><td class="num">${d.mae.toFixed(3)}</td>`)));
  const scope = avp.is_training_data
    ? "This race is part of X1's training data (in-sample, so this error is optimistic). Select Abu Dhabi for an unseen-circuit comparison."
    : "Abu Dhabi was never used to train X1 — this is an unseen-circuit (out-of-sample) comparison.";
  if (avp.driver) {
    const L = avp.driver.laps;
    $("avp-title").textContent = `${avp.driver.driver} (${avp.driver.team})`;
    chart("ch-avp", {
      type: "line",
      data: { labels: L.map((l) => l.lap), datasets: [
        { label: "Actual", data: L.map((l) => l.actual), borderColor: "#e8ecf1", pointRadius: 2.5, pointBackgroundColor: L.map((l) => COLORS[l.compound]), borderWidth: 1, showLine: true },
        { label: "XGBoost predicted", data: L.map((l) => l.predicted), borderColor: "#2ec5ff", pointRadius: 0, borderWidth: 2 },
        { label: "Pace trend (5-lap average)", data: L.map((_, i) => { const w = L.slice(Math.max(0, i - 4), i + 1); return w.reduce((a, x) => a + x.actual, 0) / w.length; }), borderColor: "#ffc21a", borderDash: [6, 3], pointRadius: 0, borderWidth: 1.6 },
      ] },
      options: { scales: { x: axis("Lap"), y: axis("Lap time (s)") }, plugins: { tooltip: { callbacks: { afterBody: (it) => { const l = L[it[0].dataIndex]; return `${l.compound} age ${l.tyre_life} · error ${fmtGap(l.predicted - l.actual)}s`; } } } } },
    });
    $("avp-hint").innerHTML = `Driver MAE ${avp.driver.mae.toFixed(3)} s. Actual strategy: ${avp.driver.actual_strategy.map((s) => `${s.compound} ${s.laps}`).join(" → ")}.`;
  } else {
    $("avp-title").textContent = "field (pick a driver for a lap trace)";
    const d = avp.by_driver;
    chart("ch-avp", {
      type: "scatter",
      data: { datasets: [{ label: "Driver median lap", data: d.map((x) => ({ x: x.actual_median, y: x.predicted_median, d: x.Driver })), backgroundColor: "#2ec5ff", pointRadius: 5 },
        { label: "Perfect prediction", type: "line", data: [{ x: Math.min(...d.map((x) => x.actual_median)), y: Math.min(...d.map((x) => x.actual_median)) }, { x: Math.max(...d.map((x) => x.actual_median)), y: Math.max(...d.map((x) => x.actual_median)) }], borderColor: "#5d6673", borderDash: [4, 4], pointRadius: 0 }] },
      options: { interaction: { mode: "nearest", intersect: true }, scales: { x: axis("Actual median lap (s)", { type: "linear" }), y: axis("Predicted median lap (s)") }, plugins: { tooltip: { callbacks: { label: (c) => `${c.raw.d ?? ""} actual ${c.raw.x.toFixed(3)} · pred ${c.raw.y.toFixed(3)}` } } } },
    });
    $("avp-hint").textContent = "";
  }
}

// ------------------------------------------------------------------ strategy
function renderStrategy() {
  const o = S.opt, b = o.best;
  $("ga-meta").textContent = `pop ${o.config.population_size} · gen ${o.config.generations} · seed ${o.seed} · ${o.elapsed_seconds.toFixed(1)} s`;
  strategyBar($("ga-bar"), b.strategy);
  const t = $("ga-stints");
  t.innerHTML = "<tr><th>Stint</th><th>Tyre</th><th class='num'>Laps</th><th class='num'>XGB base</th><th class='num'>LGBM deg.</th><th class='num'>Stint time</th></tr>";
  b.stints.forEach((s) => t.appendChild(el("tr", {}, `<td>${s.Stint}</td><td><span class="chip ${s.Compound}">${s.Compound[0]}</span> L${s.StartLap}–${s.EndLap}</td><td class="num">${s.StintLength}</td><td class="num">${s.XGBoostAgeOneBaseline.toFixed(2)}</td><td class="num">+${s.LightGBMDegIncrement.toFixed(2)}</td><td class="num">${s.HybridStintTime.toFixed(2)}</td>`)));
  t.appendChild(el("tr", {}, `<td colspan="5">Pit loss ${b.pit_stops} × ${o.context.pit_stop_penalty}s</td><td class="num">+${b.total_pit_penalty.toFixed(2)}</td>`));
  t.appendChild(el("tr", { className: "best" }, `<td colspan="5"><b>Estimated race time</b> · GA improved ${o.improvement.toFixed(3)} s over the best initial candidate</td><td class="num"><b>${fmtRace(b.estimated_race_time)}</b></td>`));

  const H = o.history;
  chart("ch-conv", {
    type: "line",
    data: { labels: H.map((h) => h.generation), datasets: [
      { label: "Best", data: H.map((h) => h.best), borderColor: "#b36bff", pointRadius: 0, borderWidth: 2.5, stepped: true },
      { label: "Population mean", data: H.map((h) => h.mean), borderColor: "#5d6673", pointRadius: 0, borderWidth: 1.5 },
    ] },
    options: { scales: { x: axis("Generation"), y: axis("Estimated race time (s)") }, plugins: { tooltip: { callbacks: { afterBody: (it) => `Best: ${H[it[0].dataIndex].best_label}` } } } },
  });

  const box = $("ga-alts"); box.innerHTML = "";
  o.alternatives.forEach((a, i) => {
    const row = el("div", { className: "alt-row" });
    row.appendChild(el("span", { className: "rank", textContent: i + 1 }));
    const bar = el("div", { className: "strategy-bar" }); strategyBar(bar, a.strategy, null, { short: true }); row.appendChild(bar);
    row.appendChild(el("span", { className: "t", textContent: fmtRace(a.estimated_race_time) }));
    row.appendChild(el("span", { className: "g " + (i ? "" : "purple"), textContent: i ? fmtGap(a.gap_to_best) : "Best" }));
    row.appendChild(simulateButton(i ? `GA option ${i + 1}` : "GA recommended", a.strategy));
    box.appendChild(row);
  });
  box.appendChild(el("div", { className: "hint" }, `${o.population_unique} distinct strategies in the final population of ${o.config.population_size}. Pit laps of the best: ${b.pit_laps.join(", ")}.`));

  chart("ch-penalty", {
    type: "bar",
    data: { labels: o.penalty_sensitivity.map((p) => `${p.penalty}s`), datasets: [{ label: "Race time", data: o.penalty_sensitivity.map((p) => p.estimated_race_time), backgroundColor: o.penalty_sensitivity.map((p) => (p.penalty === o.context.pit_stop_penalty ? "#e10600" : "#323a45")) }] },
    options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => fmtRace(c.raw) } } },
      scales: { y: axis("", { min: Math.floor(Math.min(...o.penalty_sensitivity.map((p) => p.estimated_race_time)) - 15),
                              ticks: { callback: (v) => fmtRace(v).replace(/\.\d+$/, "") } }) } },
  });
  const base = b.stints.reduce((a, s) => a + s.XGBoostAgeOneBaseline, 0), dg = b.stints.reduce((a, s) => a + s.LightGBMDegIncrement, 0);
  chart("ch-breakdown", {
    type: "bar",
    data: { labels: ["Race time"], datasets: [
      { label: "XGBoost base", data: [base], backgroundColor: "#2ec5ff" },
      { label: "LightGBM degradation", data: [dg], backgroundColor: "#22d47b" },
      { label: "Pit loss", data: [b.total_pit_penalty], backgroundColor: "#e10600" },
    ] },
    options: { indexAxis: "y", scales: { x: { stacked: true, min: Math.floor(base * 0.98) }, y: { stacked: true } }, plugins: { tooltip: { mode: "nearest", callbacks: { label: (c) => `${c.dataset.label}: ${c.raw.toFixed(2)} s` } } } },
  });
}

// ------------------------------------------------------------------ simulator
function addScenario(name, strategy) {
  S.scenarios.push({ name, strategy: strategy.map((s) => ({ ...s })) });
  renderScenarios();
}
async function seedScenarios() {
  const o = S.opt;
  S.scenarios = [{ name: "GA recommended", strategy: o.best.strategy.map((s) => ({ ...s })) }];
  if (o.baseline) S.scenarios.push({ name: "Fixed baseline", strategy: o.baseline.strategy.map((s) => ({ ...s })) });
  const d = selectedDriver();
  if (d) {
    try {
      const avp = await api(`/api/pace/actual-vs-predicted?grand_prix=${S.gp}&year=${S.year}&driver=${d}`);
      const st = avp.driver.actual_strategy.filter((s) => S.meta.compounds.includes(s.compound)).map((s) => ({ compound: s.compound, laps: s.laps }));
      if (st.length >= 2) S.scenarios.push({ name: `${d} actual ${S.year}`, strategy: st });
    } catch (_) { /* driver has no clean laps */ }
  }
  // What-if: same pit timing, different starting compound.
  const first = o.best.strategy[0].compound;
  const alt = first === "SOFT" ? (S.compounds.includes("MEDIUM") ? "MEDIUM" : "HARD") : (S.compounds.includes("SOFT") ? "SOFT" : null);
  if (alt) {
    const swapped = o.best.strategy.map((s, i) => ({ compound: i === 0 ? alt : s.compound, laps: s.laps }));
    if (swapped[0].laps <= MAX_AGE()[alt]) S.scenarios.push({ name: `Start on ${alt[0]}${alt.slice(1).toLowerCase()}`, strategy: swapped });
  }
  renderScenarios();
}

function renderScenarios() {
  const box = $("sim-scenarios"); box.innerHTML = "";
  S.scenarios.forEach((sc, si) => {
    const card = el("div", { className: "scenario" });
    card.style.setProperty("--sc", SCEN_COLORS[si % SCEN_COLORS.length]);
    const h = el("div", { className: "scenario-h" });
    const nm = el("input", { value: sc.name }); nm.oninput = () => (sc.name = nm.value);
    const x = el("button", { className: "x", type: "button", textContent: "×", title: "Remove" }); x.onclick = () => { S.scenarios.splice(si, 1); renderScenarios(); };
    h.append(nm, x); card.appendChild(h);
    sc.strategy.forEach((st, i) => {
      const row = el("div", { className: "stint-row" });
      const sel = el("select"); S.meta.compounds.forEach((c) => sel.appendChild(el("option", { value: c, textContent: `${c} (max ${MAX_AGE()[c]})`, selected: c === st.compound })));
      sel.onchange = () => { st.compound = sel.value; renderScenarios(); };
      const n = el("input", { type: "number", min: 1, max: 60, value: st.laps }); n.onchange = () => { st.laps = Number(n.value); renderScenarios(); };
      const rm = el("button", { type: "button", textContent: "−", title: "Remove stint" }); rm.onclick = () => { sc.strategy.splice(i, 1); renderScenarios(); };
      row.append(sel, n, rm); card.appendChild(row);
    });
    const total = sc.strategy.reduce((a, s) => a + s.laps, 0);
    const f = el("div", { className: "scenario-f" });
    f.appendChild(el("span", { className: "total " + (total === raceLaps() ? "" : "bad") }, `${total}/${raceLaps()} laps · ${Math.max(0, sc.strategy.length - 1)} stop(s)`));
    const tools = el("div", { className: "tools" });
    const mk = (label, title, fn) => { const b = el("button", { type: "button", textContent: label, title }); b.onclick = () => { fn(); renderScenarios(); }; tools.appendChild(b); };
    mk("+stint", "Add stint", () => sc.strategy.length < 4 && sc.strategy.push({ compound: "HARD", laps: 10 }));
    mk("pit −1", "First stop one lap earlier", () => { if (sc.strategy.length > 1) { sc.strategy[0].laps--; sc.strategy[1].laps++; } });
    mk("pit +1", "First stop one lap later", () => { if (sc.strategy.length > 1) { sc.strategy[0].laps++; sc.strategy[1].laps--; } });
    mk("fit", "Adjust last stint to race distance", () => { const r = raceLaps() - sc.strategy.slice(0, -1).reduce((a, s) => a + s.laps, 0); if (sc.strategy.length) sc.strategy[sc.strategy.length - 1].laps = r; });
    f.appendChild(tools); card.appendChild(f);
    const bar = el("div", { className: "strategy-bar" }); strategyBar(bar, sc.strategy.filter((s) => s.laps > 0), null, { noText: true }); card.appendChild(bar);
    box.appendChild(card);
  });
}

async function runSimulator() {
  if (!S.scenarios.length) return;
  let res;
  try { res = await api("/api/strategy/evaluate", { ...raceInputs(), strategies: S.scenarios.map((s) => s.strategy) }); }
  catch (e) { alerts([["err", "Simulator: " + e.message]]); return; }
  const rows = res.results.map((r, i) => ({ ...r, name: S.scenarios[i].name, color: SCEN_COLORS[i % SCEN_COLORS.length] }));
  const valid = rows.filter((r) => r.valid);
  const best = valid.length ? Math.min(...valid.map((r) => r.estimated_race_time)) : null;
  const t = $("sim-results");
  t.innerHTML = "<tr><th>Scenario</th><th>Strategy</th><th class='num'>Stops</th><th class='num'>Pit laps</th><th class='num'>Racing time</th><th class='num'>Pit loss</th><th class='num'>Race time</th><th class='num'>Gap</th></tr>";
  rows.forEach((r) => {
    if (!r.valid) { t.appendChild(el("tr", {}, `<td style="color:${r.color}">● ${r.name}</td><td>${chips(r.strategy)}</td><td colspan="6" class="neg">Invalid: ${r.message}</td>`)); return; }
    const g = r.estimated_race_time - best;
    t.appendChild(el("tr", { className: g === 0 ? "best" : "" }, `<td style="color:${r.color}">● ${r.name}</td><td>${chips(r.strategy)}</td><td class="num">${r.pit_stops}</td><td class="num">${r.pit_laps.join(", ")}</td><td class="num">${fmtRace(r.predicted_racing_time)}</td><td class="num">${r.total_pit_penalty.toFixed(0)}s</td><td class="num">${fmtRace(r.estimated_race_time)}</td><td class="num ${g === 0 ? "purple" : ""}">${g === 0 ? "Fastest" : fmtGap(g)}</td>`));
  });
  const n = raceLaps(), labels = Array.from({ length: n }, (_, i) => i + 1);
  chart("ch-sim-laps", { type: "line", data: { labels, datasets: valid.map((r) => ({ label: r.name, data: r.laps.map((l) => l.Hybrid), borderColor: r.color, pointRadius: 0, borderWidth: 2 })) }, options: { scales: { x: axis("Lap"), y: axis("Predicted lap (s)") } } });
  const cum = valid.map((r) => { let c = 0; const pits = new Set(r.pit_laps); return r.laps.map((l) => (c += l.Hybrid + (pits.has(l.Lap) ? res.context.pit_stop_penalty : 0))); });
  const ref = labels.map((_, i) => Math.min(...cum.map((c) => c[i])));
  chart("ch-sim-gap", { type: "line", data: { labels, datasets: valid.map((r, k) => ({ label: r.name, data: cum[k].map((v, i) => v - ref[i]), borderColor: r.color, pointRadius: 0, borderWidth: 2, stepped: false })) }, options: { scales: { x: axis("Lap"), y: axis("Gap to leader (s)", { reverse: true }) } } });
}

// ------------------------------------------------------------------ track & weather
function renderTrack() {
  const c = circ(S.gp), r = S.race;
  $("trk-name").textContent = `${c.full} · ${c.country}`;
  $("trk-role").textContent = c.role;
  const facts = [["Race distance", `${c.race_laps} laps`], ["Lap length", `${c.length_km} km`], ["Race length", `${(c.race_laps * c.length_km).toFixed(1)} km`],
    ["Pole time " + S.year, fmtLap(r.pole_time)], ["FP long-run deg.", `${r.fp_long_run_deg.toFixed(4)} s/lap`], ["Drivers classified", r.drivers.length],
    ["Rain during race", `${(r.weather.rainfall_share * 100).toFixed(0)}% of laps`], ["Fixed baseline", c.fixed_baseline.map((s) => `${s.compound[0]}${s.laps}`).join("→")], ["Season", S.year]];
  $("trk-facts").innerHTML = facts.map(([k, v]) => `<div class="fact"><span class="k">${k}</span><span class="v">${v}</span></div>`).join("");
  renderRanges(r.weather_checks);
  const W = S.meta.circuits.find((x) => x.grand_prix === S.gp).weather;
  chart("ch-weather-hist", {
    type: "bar",
    data: { labels: ["Air °C", "Track °C", "Humidity %", "Wind m/s"], datasets: S.meta.years.map((y, i) => ({ label: String(y), data: [W[y].air_temp, W[y].track_temp, W[y].humidity, W[y].wind_speed], backgroundColor: ["#5d6673", "#8b95a3", "#e10600"][i] })) },
    options: { scales: { y: axis("") }, plugins: { tooltip: { callbacks: { footer: (it) => `Pressure ${W[S.meta.years[it[0].datasetIndex]].pressure.toFixed(1)} hPa` } } } },
  });
}
function renderRanges(checks) {
  const box = $("trk-ranges"); box.innerHTML = "";
  checks.forEach((w) => {
    const pad = (w.max - w.min) * 0.35, lo = Math.min(w.min - pad, w.value), hi = Math.max(w.max + pad, w.value);
    const pct = (v) => ((v - lo) / (hi - lo)) * 100;
    const d = el("div", { className: "range" + (w.within ? "" : " out") },
      `<div class="lab"><span>${w.variable.replace("_", " ")}</span><span>${w.value.toFixed(2)} ${w.within ? "" : "⚠ outside training"}</span></div>
       <div class="track"><div class="ok" style="left:${pct(w.min)}%;width:${pct(w.max) - pct(w.min)}%"></div><div class="mark" style="left:${pct(w.value)}%"></div></div>
       <div class="scale"><span>${lo.toFixed(1)}</span><span>train ${w.min} – ${w.max}</span><span>${hi.toFixed(1)}</span></div>`);
    box.appendChild(d);
  });
}
async function runWeatherSensitivity() {
  if (S.opt) renderRanges(S.opt.context.weather_checks);
  const n = Math.min(25, circ(S.gp).race_laps);
  const variants = [["Cooler (−5 °C air & track)", -5, "#2ec5ff"], ["Current inputs", 0, "#e10600"], ["Hotter (+5 °C air & track)", 5, "#ffb020"]];
  const res = await Promise.all(variants.map(([, d]) => api("/api/pace/stint", { grand_prix: S.gp, year: S.year, compound: "MEDIUM", start_lap: 1, n_laps: n, start_tyre_age: 1, team: selectedTeam(), weather: { ...S.weather, air_temp: S.weather.air_temp + d, track_temp: S.weather.track_temp + d } })));
  chart("ch-weather-sens", { type: "line", data: { labels: res[0].lap_numbers, datasets: res.map((r, i) => ({ label: variants[i][0], data: r.predictions.MEDIUM, borderColor: variants[i][2], pointRadius: 0, borderWidth: 2 })) }, options: { scales: { x: axis("Lap (Medium, fresh from lap 1)"), y: axis("Predicted lap (s)") } } });
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const m = res.map((r) => mean(r.predictions.MEDIUM));
  $("weather-sens-hint").textContent = "";
}

init();
