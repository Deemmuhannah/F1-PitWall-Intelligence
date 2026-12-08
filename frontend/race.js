/* F1 Pit Wall Intelligence — race simulation, strategy calls and notifications.
 *
 * What is real and what is simulated:
 *   - Every lap time and tyre pace-loss value comes from the backend models: /api/strategy/evaluate runs the same hybrid
 *     evaluator the GA uses (X1 lap time at tyre age 1 + LightGBM within-stint wear + pit loss).
 *   - The recommended strategy and pit laps come from the Genetic Algorithm (/api/strategy/optimise).
 *   - The pit window and the "benefit of boxing now" come from re-evaluating the GA plan with the stop moved ±5 laps.
 *   - The race itself is a SIMULATION: historical (2023–2025) inputs replayed lap by lap. No live race data.
 * Loaded before app.js; uses its globals (S, $, el, api, fmt*, chart, axis, COLORS, ...) at call time.
 */
"use strict";

const WEAR_WARN = 0.3, WEAR_CRIT = 0.6;     // display thresholds (s lost vs a new tyre); not model outputs
const WINDOW_TOL = 0.5;                     // pit window = pit laps within 0.5 s of the GA plan's race time
const SIM = { lap: 1, timer: null, anim: null, planKey: "ai", plans: {}, fired: new Set(), notifs: [], sound: true, ack: null, data: null, key: null };

// ================================================================== helpers
const tc = (c) => c[0] + c.slice(1).toLowerCase();
const label = (st) => st.map((s) => `${s.compound[0]}${s.laps}`).join(" → ");
const pitLaps = (st) => { let c = 0; return st.slice(0, -1).map((s) => (c += s.laps)); };
const wearLevel = (inc) => (inc >= WEAR_CRIT ? ["crit", "High"] : inc >= WEAR_WARN ? ["warn", "Elevated"] : ["ok", "Low"]);
const same = (a, b) => a && b && a.length === b.length && a.every((s, i) => s.compound === b[i].compound && s.laps === b[i].laps);
const clone = (st) => st.map((s) => ({ compound: s.compound, laps: s.laps }));
const tyreDot = (c) => `<span class="tyre-dot" style="--tc:${COLORS[c]}"></span>`;

async function evalMany(strats) {
  const chunks = [];
  for (let i = 0; i < strats.length; i += 8) chunks.push(strats.slice(i, i + 8));
  const res = await Promise.all(chunks.map((c) => api("/api/strategy/evaluate", { ...raceInputs(), strategies: c })));
  return res.flatMap((r) => r.results);
}
function locallyValid(st) {
  const n = raceLaps(), M = MAX_AGE();
  return st.every((s) => s.laps >= 5 && s.laps <= M[s.compound] && S.compounds.includes(s.compound))
    && st.reduce((a, s) => a + s.laps, 0) === n && new Set(st.map((s) => s.compound)).size >= 2;
}
// per-lap race state for one evaluated strategy
function lapTable(result, pitLoss) {
  const pits = new Set(result.pit_laps); let t = 0;
  return result.laps.map((l) => { t += l.Hybrid + (pits.has(l.Lap) ? pitLoss : 0); return { ...l, elapsed: t, pit: pits.has(l.Lap) }; });
}

// ================================================================== analysis after each GA run
async function prepareRace() {
  const o = S.opt, best = o.best.strategy, pitLoss = o.context.pit_stop_penalty;
  const key = `${S.gp}|${S.year}|${raceLaps()}`;
  const prevAI = SIM.data && SIM.key === key ? SIM.data.ai.label : null;

  // candidate "car's plan" strategies
  const plans = [{ key: "ai", name: "AI recommendation", strategy: best }];
  if (o.baseline) plans.push({ key: "baseline", name: "Fixed baseline", strategy: o.baseline.strategy });
  const d = selectedDriver();
  if (d && S.avp?.driver) {
    const st = S.avp.driver.actual_strategy.filter((s) => S.meta.compounds.includes(s.compound)).map((s) => ({ compound: s.compound, laps: s.laps }));
    if (st.length >= 2) plans.push({ key: "driver", name: `${d} actual ${S.year}`, strategy: st });
  }
  // pit-lap sweep: each stop moved −5..+5 laps
  const sweep = [];
  best.slice(0, -1).forEach((_, k) => {
    for (let dd = -5; dd <= 5; dd++) {
      if (!dd) continue;
      const st = clone(best); st[k].laps += dd; st[k + 1].laps -= dd;
      if (locallyValid(st)) sweep.push({ k, d: dd, pit: pitLaps(best)[k] + dd, strategy: st });
    }
  });
  // compound alternatives: change one stint's compound
  const swaps = [];
  best.forEach((s, i) => S.compounds.filter((c) => c !== s.compound).forEach((c) => {
    const st = clone(best); st[i].compound = c;
    if (locallyValid(st)) swaps.push({ i, strategy: st });
  }));
  const alts = o.alternatives.slice(1, 5).map((a) => ({ strategy: a.strategy }));

  const all = [...plans, ...sweep, ...swaps, ...alts];
  const res = await evalMany(all.map((x) => x.strategy));
  all.forEach((x, i) => (x.res = res[i]));

  const ai = plans[0].res;
  const data = { ai: { ...plans[0], label: label(best), time: ai.estimated_race_time, pits: pitLaps(best), laps: lapTable(ai, pitLoss) }, plans: {}, pitLoss };
  plans.forEach((p) => {
    if (!p.res.valid) return;
    data.plans[p.key] = { ...p, label: label(p.strategy), time: p.res.estimated_race_time, pits: p.res.pit_laps, laps: lapTable(p.res, pitLoss), res: p.res };
  });
  data.sweep = sweep.filter((x) => x.res.valid).map((x) => ({ ...x, time: x.res.estimated_race_time }));
  data.swaps = swaps.filter((x) => x.res.valid).map((x) => ({ ...x, time: x.res.estimated_race_time }));
  data.alts = alts.filter((x) => x.res.valid).map((x) => ({ ...x, time: x.res.estimated_race_time, res: x.res }));
  // pit windows + cost of staying out per stop
  data.windows = data.ai.pits.map((p, k) => {
    const pts = [{ pit: p, time: data.ai.time }, ...data.sweep.filter((x) => x.k === k)].sort((a, b) => a.pit - b.pit);
    const okSet = pts.filter((x) => x.time <= data.ai.time + WINDOW_TOL).map((x) => x.pit);
    let lo = p, hi = p;
    while (okSet.includes(lo - 1)) lo--;
    while (okSet.includes(hi + 1)) hi++;
    const at = (q) => pts.find((x) => x.pit === q)?.time;
    const bestPt = pts.reduce((a, b) => (b.time < a.time ? b : a));
    return { k, pit: p, lo, hi, later: at(p + 1) != null ? at(p + 1) - data.ai.time : null, earlier: at(p - 1) != null ? at(p - 1) - data.ai.time : null, bestPt, pts };
  });

  // team-specific mode: what the GA picks without the team's data (same inputs otherwise), for comparison
  data.factors = o.context.team_factors || null;
  if (data.factors) {
    try {
      const n = await api("/api/strategy/optimise", { ...raceInputs(), team_specific: false, seed: Number($("in-seed").value),
        population_size: Number($("in-pop").value), generations: Number($("in-gen").value), crossover_rate: Number($("in-cx").value), mutation_rate: Number($("in-mut").value) });
      data.neutral = { label: label(n.best.strategy), time: n.best.estimated_race_time, pits: n.best.pit_laps, strategy: n.best.strategy };
    } catch (_) { data.neutral = null; }
  }
  renderTeamFactors(data);
  const changed = prevAI && prevAI !== data.ai.label;
  SIM.data = data;
  if (!data.plans[SIM.planKey]) SIM.planKey = "ai";
  fillPlanSelect();
  if (SIM.key !== key) { SIM.key = key; resetSim(false); }
  setTrack(); renderTimeline(); renderLab(); renderSimCharts();
  const linkLap = Number(new URLSearchParams(location.search).get("lap"));   // link option: open the simulation at a lap
  if (linkLap && !SIM.linkUsed) { SIM.linkUsed = true; SIM.lap = 1; goLap(1); for (let l = 2; l <= Math.min(linkLap, raceLaps()); l++) goLap(l); }
  else goLap(Math.min(SIM.lap, raceLaps()), { silent: !changed });
  if (changed) notify({ sev: "yellow", key: `chg-${Date.now()}`, title: "STRATEGY CHANGE", body: `The optimiser re-ran with the new inputs: AI plan ${prevAI} → ${data.ai.label} (pit ${data.ai.pits.join(", ") || "—"}).`, banner: true });
}

function fillPlanSelect() {
  const sel = $("sim-plan"); sel.innerHTML = "";
  Object.values(SIM.data.plans).forEach((p) => sel.appendChild(el("option", { value: p.key, textContent: `${p.name} (${p.label})`, selected: p.key === SIM.planKey })));
}
const curPlan = () => SIM.data.plans[SIM.planKey] || SIM.data.plans.ai;


// ================================================================== team-specific strategy inputs (sidebar panel)
function renderTeamFactors(data) {
  const box = $("team-factors"), f = data.factors, on = !!f;
  ["in-penalty", "in-pos"].forEach((id) => { $(id).disabled = on; $(id).closest("label").classList.toggle("locked", on); });
  if (!on) {
    box.innerHTML = selectedDriver() ? '<span class="hint">Team-specific strategy is off: the GA uses the team-neutral notebook inputs (only the team qualifying gap changes).</span>'
      : '<span class="hint">Pick a driver to use their team\'s historical data (pace, grid, tyre pace loss, pit-stop loss). Team-neutral uses the notebook defaults.</span>';
    return;
  }
  const st = TEAM_STYLE[f.team] || NEUTRAL_STYLE;
  box.style.setProperty("--brand", st.brand);
  const wear = f.wear_delta >= 0 ? `+${f.wear_delta.toFixed(4)}` : f.wear_delta.toFixed(4);
  const N = data.neutral;
  box.innerHTML = `<div class="tf-head">${f.driver} · ${f.team}</div>
    <dl><dt>Pace (qualifying gap)</dt><dd>+${f.qgap.toFixed(3)} s</dd><span class="src">${f.qgap_source}</span>
      <dt>Grid input</dt><dd>P${Math.round(f.grid)}</dd><span class="src">${f.grid_source}</span>
      <dt>Tyre pace loss vs field</dt><dd>${wear} s/lap</dd><span class="src">per lap of tyre age · ${f.wear_source}</span>
      <dt>Pit-stop loss</dt><dd>${f.pit_loss.toFixed(2)} s</dd><span class="src">${f.pit_source}</span></dl>
    <div class="tf-plan">Team plan <b>${data.ai.label}</b> (pit ${data.ai.pits.join(", ")})${N ? `<br>Without team data: <b>${N.label}</b> (pit ${N.pits.join(", ")})` : ""}</div>`;
}

// ================================================================== simulation clock
function initSimulation() {
  SIM.sound = localStorage.getItem("pitwall.sound") !== "off";
  const sb = $("btn-sound"); sb.setAttribute("aria-pressed", String(SIM.sound)); sb.textContent = SIM.sound ? "🔊" : "🔇";
  sb.onclick = () => { SIM.sound = !SIM.sound; localStorage.setItem("pitwall.sound", SIM.sound ? "on" : "off"); sb.setAttribute("aria-pressed", String(SIM.sound)); sb.textContent = SIM.sound ? "🔊" : "🔇"; };
  $("btn-notif").onclick = () => { showTab("overview"); $("notif-log").scrollIntoView({ behavior: "smooth", block: "center" }); };
  $("sim-play").onclick = () => (SIM.timer ? pauseSim() : playSim());
  $("sim-next").onclick = () => { pauseSim(); goLap(SIM.lap + 1); };
  $("sim-prev").onclick = () => { pauseSim(); goLap(SIM.lap - 1); };
  $("sim-reset").onclick = () => resetSim(true);
  $("sim-lap").addEventListener("input", () => { pauseSim(); goLap(Number($("sim-lap").value)); });
  $("sim-speed").onchange = () => { if (SIM.timer) { pauseSim(); playSim(); } };
  $("sim-plan").onchange = () => { SIM.planKey = $("sim-plan").value; renderTimeline(); renderSimCharts(); goLap(SIM.lap, { silent: true }); };
  $("pb-ack").onclick = () => { SIM.ack = SIM.bannerKey; $("pit-banner").hidden = true; };
}
function playSim() {
  if (!SIM.data) return;
  if (SIM.lap >= raceLaps()) resetSim(false);
  if (SIM.lap === 1) goLap(1);
  const ms = Number($("sim-speed").value);
  $("sim-play").textContent = "❚❚ Pause";
  animateDot(ms);
  SIM.timer = setInterval(() => {
    if (SIM.lap >= raceLaps()) { pauseSim(); return; }
    goLap(SIM.lap + 1, { auto: true });
    if (SIM.timer) animateDot(ms);
  }, ms);
}
function pauseSim() {
  if (SIM.timer) clearInterval(SIM.timer);
  SIM.timer = null; cancelAnimationFrame(SIM.anim);
  $("sim-play").textContent = SIM.lap >= raceLaps() ? "↺ Restart race" : SIM.lap > 1 ? "▶ Resume" : "▶ Start race";
  schedulePace(300);
}
function resetSim(render = true) {
  pauseSim(); SIM.fired.clear(); SIM.ack = null; SIM.lap = 1; $("pit-banner").hidden = true;
  if (render && SIM.data) goLap(1);
}

// ================================================================== one lap of the simulation
function goLap(lap, opts = {}) {
  if (!SIM.data) return;
  const n = raceLaps();
  lap = Math.max(1, Math.min(n, lap));
  if (lap < SIM.lap) [...SIM.fired].forEach((k) => { const m = k.match(/-(\d+)$/); if (m && Number(m[1]) > lap) SIM.fired.delete(k); });
  SIM.lap = lap;
  const P = curPlan(), A = SIM.data.ai, L = P.laps[lap - 1];
  $("sim-lap").max = n; $("sim-lap").value = lap;
  $("hdr-lap").textContent = `${lap} / ${n}`;
  if (!SIM.timer) $("sim-play").textContent = lap >= n ? "↺ Restart race" : lap > 1 ? "▶ Resume" : "▶ Start race";

  // race information strip
  const c = circ(S.gp), w = S.opt.context.weather, r = S.race;
  $("ri-circuit").textContent = c.full;
  $("ri-driver").textContent = selectedDriver() ? `${selectedDriver()} · ${selectedTeam()}` : "Team-neutral";
  $("ri-lap").textContent = `${lap} / ${n}`;
  $("ri-tyre").innerHTML = `${tyreDot(L.Compound)}${tc(L.Compound)}`;
  $("ri-age").textContent = `${L.TyreAge} ${L.TyreAge === 1 ? "lap" : "laps"}`;
  $("ri-air").textContent = `${w.air_temp.toFixed(1)} °C`;
  $("ri-track").textContent = `${w.track_temp.toFixed(1)} °C`;
  $("ri-cond").textContent = `${r.weather.rainfall_share > 0.05 ? "Damp" : "Dry"} · ${w.humidity.toFixed(0)}% RH · ${w.wind_speed.toFixed(1)} m/s`;

  // state of the AI plan at this lap
  const nextK = A.pits.findIndex((p) => p >= lap);
  const nextPit = nextK >= 0 ? A.pits[nextK] : null;
  const win = nextK >= 0 ? SIM.data.windows[nextK] : null;
  const toGo = nextPit != null ? nextPit - lap : null;
  const [lvl, lvlName] = wearLevel(L.LightGBMIncrement);
  let state = "green";
  if (toGo === 0) state = "red"; else if (toGo != null && (toGo <= 3 || lap >= win.lo)) state = "yellow"; else if (lvl !== "ok") state = "yellow";
  $("status-lights").className = "lights state-" + state;
  $("status-text").textContent = state === "red" ? "PIT NOW · box this lap" : state === "yellow" ? (toGo != null && (toGo <= 3 || lap >= win.lo) ? "Pit window approaching" : `Tyre ${lvlName.toLowerCase()}`) : "Strategy stable";
  $("pit-countdown").textContent = toGo == null ? "No more stops · run to the flag" : toGo === 0 ? `Box at the end of lap ${nextPit} → ${tc(A.strategy[nextK + 1].compound)}` : `Box in ${toGo} ${toGo === 1 ? "lap" : "laps"} (lap ${nextPit})`;

  // AI intelligence strip
  $("ai-deg").textContent = `+${L.LightGBMIncrement.toFixed(3)} s`;
  $("ai-deg").className = "v mono " + (lvl === "crit" ? "neg" : lvl === "warn" ? "warn" : "");
  $("ai-deg-sub").textContent = `${tc(L.Compound)} age ${L.TyreAge} · ${lvlName} · vs age one`;
  const N1 = P.laps[lap];
  $("ai-next").textContent = N1 ? fmtLap(N1.Hybrid) : "—";
  $("ai-next-sub").textContent = N1 ? `lap ${lap + 1} · ${tc(N1.Compound)} age ${N1.TyreAge}` : "chequered flag";
  $("ai-window").textContent = win ? (win.lo === win.hi ? `Lap ${win.lo}` : `L${win.lo}–${win.hi}`) : "—";
  $("ai-window-sub").textContent = win ? `GA pit lap ${win.pit} · within ${WINDOW_TOL} s` : "no further stops";
  $("ai-strategy").innerHTML = chips(A.strategy);
  $("ai-strategy-sub").textContent = `${A.pits.length} stop${A.pits.length === 1 ? "" : "s"}` + (S.opt.baseline ? ` · ${fmtGap(-S.opt.baseline.gap_to_best)} s vs fixed baseline` : "");
  $("ai-time").textContent = fmtRace(A.time);
  $("ai-time-sub").textContent = `elapsed ${fmtRace(L.elapsed).replace(/^0:/, "")} after lap ${lap}`;

  // strategy status
  $("ss-current").innerHTML = `${P.name}<span class="s">${chips(P.strategy)}</span>`;
  $("ss-rec").innerHTML = `${chips(A.strategy)}<span class="s">pit ${A.pits.join(", ") || "—"} · ${fmtRace(A.time)}</span>`;
  const doneStops = A.pits.filter((p) => p < lap).length;
  $("ss-pit").innerHTML = toGo === 0 ? `<span class="neg">BOX THIS LAP</span> <span class="s">stop ${nextK + 1} of ${A.pits.length}</span>`
    : nextPit != null ? `Stop ${nextK + 1} of ${A.pits.length} on lap ${nextPit}<span class="s">in ${toGo} laps · window ${win.lo}–${win.hi}</span>` : `All stops done (${doneStops}/${A.pits.length})`;
  $("ss-next").innerHTML = toGo === 0 ? `<span class="neg">Box, box → ${tc(A.strategy[nextK + 1].compound)}</span>` : toGo != null && toGo <= 3 ? `Prepare to box on lap ${nextPit}` : nextPit != null ? "Stay out" : "Bring it home";
  const dlt = P.time - A.time;
  $("ss-delta").innerHTML = SIM.planKey === "ai" ? `Following the AI plan` : `<span class="${dlt > 0 ? "neg" : "pos"}">${fmtGap(dlt)} s</span> vs AI plan<span class="s">model estimate over the full race</span>`;

  // timeline cursor + track dot + charts
  const cur = $("tl-cursor"); cur.style.left = `calc(86px + (100% - 86px) * ${(lap - 0.5) / n})`; cur.dataset.lap = `L${lap}`;
  $("sim-dot").style.fill = COLORS[L.Compound];
  if (!SIM.timer) placeDot(0);
  ["ch-ov-laps"].forEach((id) => { const ch = S.charts[id]; if (ch) { ch.$cursor = lap - 1; ch.draw(); } });
  renderStintChart(lap);
  renderCarPanel(lap, L);

  // sidebar car state follows the simulation (Race Pace uses it)
  $("in-lap").value = lap; $("in-compound").value = L.Compound; $("in-age").value = L.TyreAge;
  if (!SIM.timer) schedulePace(600);

  checkEvents(lap, P, A, L, opts);
}


// ================================================================== car panel: team colours + real speed-trap data
// Team colour schemes only (no logos or sponsor marks). Speeds are the FastF1 timing data for the selected driver's
// real race (or the field median when team-neutral) at the simulated lap number.
const TEAM_STYLE = {
  "Red Bull Racing": { c1: "#1e2a5a", c2: "#e8002d", c3: "#ffd100", brand: "#3671c6" },
  "Ferrari":         { c1: "#dc0000", c2: "#ffeb00", c3: "#111111", brand: "#e8002d" },
  "Mercedes":        { c1: "#16171b", c2: "#00d2be", c3: "#c3c9cf", brand: "#27f4d2" },
  "McLaren":         { c1: "#ff8000", c2: "#1d1d1f", c3: "#47c7fc", brand: "#ff8000" },
  "Aston Martin":    { c1: "#00594f", c2: "#cedc00", c3: "#ffffff", brand: "#229971" },
  "Alpine":          { c1: "#0093cc", c2: "#ff87bc", c3: "#ffffff", brand: "#0093cc" },
  "Williams":        { c1: "#00205b", c2: "#00a3e0", c3: "#ffffff", brand: "#64c4ff" },
  "Racing Bulls":    { c1: "#e9edf7", c2: "#1634cc", c3: "#e10600", brand: "#6692ff" },
  "Kick Sauber":     { c1: "#111214", c2: "#52e252", c3: "#ffffff", brand: "#52e252" },
  "Haas":            { c1: "#e6e8ea", c2: "#b6babd", c3: "#e10600", brand: "#b6babd" },
};
const NEUTRAL_STYLE = { c1: "#2a2e35", c2: "#e10600", c3: "#f2f4f7", brand: "#e10600" };
let SPD_SHOWN = null;

function renderCarPanel(lap, L) {
  const panel = $("car-panel"); if (!panel) return;
  const drv = selectedDriver(), team = selectedTeam();
  const st = (team && TEAM_STYLE[team]) || NEUTRAL_STYLE;
  Object.entries(st).forEach(([k, v]) => panel.style.setProperty("--" + k, v));
  panel.style.setProperty("--tc", COLORS[L.Compound]);
  $("car-code").textContent = drv || "AI";
  $("car-team").textContent = drv ? team : "team-neutral car";
  const dspeeds = drv && S.avp?.driver?.driver === drv ? S.avp.driver.speeds : null;
  const speeds = dspeeds || S.avp?.speeds || [];
  const row = speeds.find((x) => x.lap === lap) || {};
  const all = speeds.map((x) => x.st).filter((v) => v != null);
  const med = all.length ? all.slice().sort((a, b) => a - b)[Math.floor(all.length / 2)] : null;
  const max = all.length ? Math.max(...all) : null;
  $("car-src").textContent = dspeeds ? `${drv} · ${S.year} race timing` : `field median · ${S.year} race timing`;
  const v = row.st;
  // gauge 0–360 km/h on a 157-unit half circle
  $("g-val").style.strokeDasharray = `${v ? Math.min(1, v / 360) * 157 : 0} 200`;
  tweenSpeed(v);
  const slow = v != null && med != null && v < med * 0.85;
  const lab = $("spd-lab");
  lab.textContent = v == null ? `no speed-trap reading on lap ${lap}` : slow ? `lap ${lap} speed trap · slow lap in the real race (safety car, pit or traffic)` : `lap ${lap} speed trap`;
  lab.className = "spd-lab" + (slow ? " slow" : "");
  $("spd-fl").textContent = row.fl != null ? `${Math.round(row.fl)} km/h` : "—";
  $("spd-i").textContent = row.i1 != null || row.i2 != null ? `${row.i1 != null ? Math.round(row.i1) : "—"} / ${row.i2 != null ? Math.round(row.i2) : "—"}` : "—";
  $("spd-max").textContent = max != null ? `${Math.round(max)} km/h` : "—";
  $("spd-pos").textContent = row.pos != null ? `P${Math.round(row.pos)} (real race)` : drv ? "—" : "pick a driver";
}
function tweenSpeed(v) {
  const elv = $("spd-val");
  if (v == null) { elv.textContent = "—"; SPD_SHOWN = null; return; }
  const from = SPD_SHOWN ?? v, t0 = performance.now(), dur = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 400;
  const step = (t) => { const f = dur ? Math.min(1, (t - t0) / dur) : 1; elv.textContent = Math.round(from + (v - from) * f); if (f < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step); SPD_SHOWN = v;
}

// ================================================================== notifications
function checkEvents(lap, P, A, L, opts) {
  const n = raceLaps(), drv = selectedDriver() ? `${selectedDriver()} (${selectedTeam()})` : "Team-neutral car";
  // silent = state refresh without new messages (first render, plan switch); red calls always fire
  const fire = (k, ev) => { if (SIM.fired.has(k) || (opts.silent && ev.sev !== "red")) return; SIM.fired.add(k); notify({ key: k, ...ev }); };
  if (lap === 1) fire("start-1", { sev: "green", title: "LIGHTS OUT · STRATEGY STABLE", body: `${drv} starts on ${tc(L.Compound)}. AI plan ${A.label}, first stop lap ${A.pits[0] ?? "—"}.` });

  A.pits.forEach((p, k) => {
    const win = SIM.data.windows[k], next = A.strategy[k + 1].compound;
    const warnLap = Math.max(1, Math.min(p - 3, win.lo));
    if (lap === warnLap && lap < p) fire(`win-${k}-${lap}`, { sev: "yellow", title: "PIT WINDOW APPROACHING", banner: true,
      body: `Stop ${k + 1}: box on lap ${p} (window laps ${win.lo}–${win.hi}, within ${WINDOW_TOL} s). Next compound ${tc(next)}.`,
      grid: [["Box on", `lap ${p}`], ["In", `${p - lap} laps`], ["Next tyre", tc(next)]] });
    if (lap === p - 1 && p - 1 !== warnLap) fire(`next-${k}-${lap}`, { sev: "yellow", title: "BOX NEXT LAP", banner: true,
      body: `Pit crew on standby: ${tc(next)} for the end of lap ${p}.`, grid: [["Box on", `lap ${p}`], ["Tyre now", `${tc(L.Compound)} · ${L.TyreAge} laps`], ["Next tyre", tc(next)]] });
    if (lap === p) {
      const later = win.later != null ? `${fmtGap(win.later)} s if you stay out one more lap` : "staying out is not a valid plan";
      const vsBase = S.opt.baseline ? `${fmtGap(-S.opt.baseline.gap_to_best)} s vs fixed baseline` : "";
      const offPlan = !P.pits.includes(p) ? ` Car's plan (${P.name}) does not stop now.` : "";
      fire(`pit-${k}-${lap}`, { sev: "red", title: "PIT NOW", sub: "Recommended pit window reached", banner: true, pause: true,
        body: `Box this lap → ${tc(next)}. ${later}.${offPlan}`,
        grid: [["Driver", drv], ["Current tyre", tc(L.Compound)], ["Tyre age", `${L.TyreAge} laps`], ["Action", "Box this lap"], ["Next compound", tc(next)],
          ["Strategy benefit", win.later != null ? (win.later >= 0 ? `${win.later.toFixed(3)} s saved vs staying out 1 lap` : `staying out 1 lap is ${(-win.later).toFixed(3)} s faster`) : vsBase]] });
    }
    if (lap === p + 1) {
      if (P.pits.includes(p)) fire(`done-${k}-${lap}`, { sev: "green", title: "PIT STOP COMPLETE · STRATEGY STABLE", banner: true, body: `New ${tc(L.Compound)} fitted. ${A.pits[k + 1] ? `Next stop lap ${A.pits[k + 1]}.` : "No more stops: run to the flag."}` });
      else fire(`dev-${k}-${lap}`, { sev: "yellow", title: "STRATEGY DEVIATION", banner: true, body: `The car stayed out past the AI pit lap ${p}. Car's plan is ${fmtGap(P.time - A.time)} s vs the AI plan over the race (model estimate).` });
    }
  });
  // car's own pit stops when it is not following the AI plan
  if (SIM.planKey !== "ai" && P.pits.includes(lap) && !A.pits.includes(lap)) fire(`own-${lap}`, { sev: "info", title: "CAR PITS (OWN PLAN)", body: `${P.name} boxes on lap ${lap}; the AI plan does not stop here.` });
  // tyre pace loss thresholds (LightGBM), once per stint
  const stintStartLap = lap - L.TyreAge + 1;
  if (L.LightGBMIncrement >= WEAR_CRIT) fire(`crit-${stintStartLap}-${lap}x`.replace(/x$/, ""), { sev: "yellow", title: "HIGH ESTIMATED TYRE-RELATED PACE LOSS", body: `${tc(L.Compound)} at ${L.TyreAge} laps is estimated to lose ${L.LightGBMIncrement.toFixed(3)} s per lap vs age one (LightGBM estimate).` , once: `crit-${stintStartLap}` });
  else if (L.LightGBMIncrement >= WEAR_WARN) fire(`warn-${stintStartLap}-${lap}x`.replace(/x$/, ""), { sev: "yellow", title: "ESTIMATED TYRE-RELATED PACE LOSS", body: `${tc(L.Compound)} at ${L.TyreAge} laps: estimated +${L.LightGBMIncrement.toFixed(3)} s per lap vs age one (LightGBM estimate).`, once: `warn-${stintStartLap}` });
  if (lap === n) fire(`flag-${lap}`, { sev: "green", title: "CHEQUERED FLAG", body: `Race time ${fmtRace(P.laps[n - 1].elapsed)} on ${P.name} (model estimate).` });

  // banner reflects the current state even when no new event fired (e.g. jumping with the slider)
  const pitNow = A.pits.indexOf(lap);
  if (pitNow >= 0 && SIM.ack !== `pit-${pitNow}-${lap}`) showBanner(SIM.notifs.find((x) => x.key === `pit-${pitNow}-${lap}`) || null);
  else if (SIM.banner && (lap < SIM.banner.lap || lap > SIM.banner.lap + (SIM.banner.sev === "yellow" ? 3 : 1))) hideBanner();
}

function notify(ev) {
  // "once" keys: only the first crossing per stint is logged (wear warnings)
  if (ev.once) { if (SIM.fired.has(ev.once)) return; SIM.fired.add(ev.once); }
  const item = { ...ev, lap: SIM.lap, time: new Date() };
  SIM.notifs.unshift(item);
  renderLog();
  if (ev.banner || ev.sev === "red") showBanner(item);
  if (SIM.sound) beep(ev.sev);
  if (ev.pause && SIM.timer && $("sim-autopause").checked) pauseSim();
}
function renderLog() {
  const box = $("notif-log"); box.innerHTML = "";
  SIM.notifs.slice(0, 60).forEach((x) => box.appendChild(el("li", { className: x.sev },
    `<span class="n-when"><b>L${x.lap}</b>${x.time.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })}</span><span class="n-title">${x.title}</span><span class="n-body">${x.body}</span>`)));
  if (!SIM.notifs.length) box.innerHTML = '<li class="empty">Start the race simulation to receive strategy calls.</li>';
  $("notif-count").textContent = SIM.notifs.length;
  $("notif-tag").textContent = `${SIM.notifs.length} message${SIM.notifs.length === 1 ? "" : "s"} · simulated race`;
}
function showBanner(item) {
  if (!item) return;
  const b = $("pit-banner");
  SIM.banner = item; SIM.bannerKey = item.key;
  if (SIM.ack === item.key) return;
  b.className = "pit-banner " + (item.sev === "red" ? "red" : item.sev === "green" ? "green" : "yellow");
  $("pb-title").textContent = item.title;
  $("pb-sub").textContent = item.sub || item.body;
  $("pb-grid").innerHTML = (item.grid || []).map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  b.hidden = false;
  b.style.animation = "none"; void b.offsetWidth; b.style.animation = "";
}
function hideBanner() { $("pit-banner").hidden = true; SIM.banner = null; }

let AUDIO = null;
function beep(sev) {
  try {
    AUDIO = AUDIO || new (window.AudioContext || window.webkitAudioContext)();
    const pattern = sev === "red" ? [[880, 0], [880, .22], [1175, .44]] : sev === "yellow" ? [[660, 0]] : sev === "green" ? [[523, 0], [784, .14]] : [];
    pattern.forEach(([f, at]) => {
      const o = AUDIO.createOscillator(), g = AUDIO.createGain(), t = AUDIO.currentTime + at;
      o.type = "square"; o.frequency.value = f; g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.08, t + 0.01); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.16);
      o.connect(g).connect(AUDIO.destination); o.start(t); o.stop(t + 0.18);
    });
  } catch (_) { /* audio not available */ }
}


// ================================================================== circuit outlines (schematic, hand-drawn from the real layouts;
// the dataset has lap times but no GPS track coordinates). Each path starts on the start/finish line in the race direction.
const TRACKS = {
  Saudi_Arabian_Grand_Prix: {   // Jeddah Corniche: long, narrow coastal loop (north to the right)
    d: "M 70 120 L 120 121 L 126 113 L 133 124 L 150 124 C 160 124 164 118 172 118 C 180 118 184 126 192 126 C 200 126 204 118 212 118 C 220 118 224 126 232 126 C 240 126 244 119 252 119 L 270 117 C 292 114 300 96 286 88 C 276 82 262 86 248 84 L 180 80 C 170 79 166 84 156 83 L 90 80 C 76 80 70 76 58 78 C 40 81 34 94 40 104 C 46 113 56 119 70 120 Z",
    pit: "M 74 130 L 132 132", label: [170, 104],
  },
  British_Grand_Prix: {         // Silverstone: Hamilton Straight → Abbey … Copse, Maggots-Becketts, Hangar Straight, Stowe, Club
    d: "M 230 148 L 186 150 C 172 151 166 144 158 140 L 148 136 C 140 132 134 138 138 146 C 142 154 132 158 124 154 L 70 152 C 56 151 40 146 40 134 C 40 124 50 120 60 118 L 72 112 C 84 104 100 70 120 48 C 128 40 138 38 146 42 C 154 46 160 36 168 38 C 176 40 180 32 190 34 C 200 36 206 42 212 46 L 278 104 C 292 116 290 138 274 144 C 266 147 256 147 230 148 Z",
    pit: "M 236 139 L 190 141", label: [168, 100],
  },
  Abu_Dhabi_Grand_Prix: {       // Yas Marina (2021 layout): start straight, T5 hairpin, two long straights, marina and hotel section
    d: "M 70 140 L 150 140 C 166 140 170 128 160 120 L 136 100 C 126 92 130 80 142 82 L 276 108 C 292 112 298 96 286 88 L 210 36 C 200 30 186 34 184 46 L 180 60 C 178 70 168 72 160 66 L 120 40 C 108 32 92 36 90 50 L 88 70 C 86 80 76 84 66 80 L 48 72 C 36 68 26 78 30 90 L 40 124 C 44 136 54 140 70 140 Z",
    pit: "M 72 150 L 146 150", label: [214, 74],
  },
};
function setTrack() {
  const t = TRACKS[S.gp]; if (!t) return;
  $("sim-path").setAttribute("d", t.d); $("sim-pit").setAttribute("d", t.pit);
  const lab = $("sim-trk-label"); lab.setAttribute("x", t.label[0]); lab.setAttribute("y", t.label[1]);
  lab.textContent = `${circ(S.gp).name} · schematic`;
  const p0 = $("sim-path").getPointAtLength(0), p1 = $("sim-path").getPointAtLength(2);
  const ang = Math.atan2(p1.y - p0.y, p1.x - p0.x) * 180 / Math.PI;
  const st = $("sim-start"); st.setAttribute("x", p0.x - 1.5); st.setAttribute("y", p0.y - 7);
  st.setAttribute("transform", `rotate(${ang + 90} ${p0.x} ${p0.y})`);
  placeDot(0);
}

// ================================================================== schematic track dot
function placeDot(f) {
  const path = $("sim-path"), len = path.getTotalLength(), p = path.getPointAtLength((f % 1) * len);
  $("sim-dot").setAttribute("cx", p.x); $("sim-dot").setAttribute("cy", p.y);
}
function animateDot(ms) {
  cancelAnimationFrame(SIM.anim);
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const t0 = performance.now();
  const step = (t) => { const f = Math.min(1, (t - t0) / ms); placeDot(f); if (f < 1) SIM.anim = requestAnimationFrame(step); };
  SIM.anim = requestAnimationFrame(step);
}

// ================================================================== timeline + charts on Race Control
function renderTimeline() {
  const A = SIM.data.ai, P = curPlan(), n = raceLaps();
  strategyBar($("tl-ai"), A.strategy); strategyBar($("tl-cur"), P.strategy);
  $("tl-ai").querySelectorAll(".tl-window").forEach((x) => x.remove());
  $("tl-ai").style.position = "relative";
  SIM.data.windows.forEach((w) => {
    const d = el("div", { className: "tl-window" });
    d.style.left = `${((w.lo - 1) / n) * 100}%`; d.style.width = `${((w.hi - w.lo + 1) / n) * 100}%`;
    d.dataset.tip = `<b>Pit window</b><br>Laps ${w.lo}–${w.hi}: within ${WINDOW_TOL} s of the GA plan`;
    $("tl-ai").appendChild(d);
  });
  const ticks = new Set([1, n]); for (let i = 5; i < n; i += 5) ticks.add(i);
  const pits = new Set([...A.pits, ...P.pits]);
  $("tl-ruler").innerHTML = [...new Set([...ticks, ...pits])].sort((a, b) => a - b)
    .map((t) => `<span class="${pits.has(t) ? "pit" : ""}" style="left:${((t - 0.5) / n) * 100}%">${pits.has(t) ? "P" + t : t}</span>`).join("");
  $("tl-tag").textContent = `AI plan from the GA · car follows: ${P.name}`;
}

// crosshair at the simulated lap
Chart.register({
  id: "simCursor",
  afterDatasetsDraw(c) {
    if (c.$cursor == null) return;
    const m = c.getDatasetMeta(0).data[c.$cursor]; if (!m) return;
    const g = c.ctx, { top, bottom } = c.chartArea;
    g.save(); g.strokeStyle = INK(); g.lineWidth = 1.5; g.beginPath(); g.moveTo(m.x, top); g.lineTo(m.x, bottom); g.stroke();
    g.fillStyle = INK(); g.beginPath(); g.arc(m.x, m.y, 4.5, 0, Math.PI * 2); g.fill(); g.restore();
  },
});
// green / yellow / red wear bands
Chart.register({
  id: "wearBands",
  beforeDatasetsDraw(c, _, o) {
    if (!o || !o.on) return;
    const y = c.scales.y, { left, right } = c.chartArea, g = c.ctx;
    [[y.min, WEAR_WARN, "#20c35a12"], [WEAR_WARN, WEAR_CRIT, "#ffc21a14"], [WEAR_CRIT, Math.max(y.max, WEAR_CRIT), "#ff2a1f14"]].forEach(([a, b, col]) => {
      if (b <= y.min || a >= y.max) return;
      const y1 = y.getPixelForValue(Math.min(b, y.max)), y2 = y.getPixelForValue(Math.max(a, y.min));
      g.fillStyle = col; g.fillRect(left, y1, right - left, y2 - y1);
    });
  },
});

function renderSimCharts() {
  const P = curPlan(), A = SIM.data.ai, n = raceLaps();
  const labels = Array.from({ length: n }, (_, i) => i + 1);
  const ds = [{ label: `Car's plan (${P.label})`, data: P.laps.map((l) => l.Hybrid), borderColor: "#e10600", pointRadius: 0, borderWidth: 2.2,
    segment: { borderColor: (cx) => COLORS[P.laps[cx.p1DataIndex].Compound] } }];
  if (SIM.planKey !== "ai") ds.push({ label: `AI plan (${A.label})`, data: A.laps.map((l) => l.Hybrid), borderColor: "#b46bff", borderDash: [5, 4], pointRadius: 0, borderWidth: 1.8 });
  ds.push({ label: "X1 base (tyre age 1)", data: P.laps.map((l) => l.XGBoostAgeOne), borderColor: "#2ec5ff", borderDash: [3, 4], pointRadius: 0, borderWidth: 1.2 });
  const act = S.avp?.driver ? new Map(S.avp.driver.laps.map((l) => [l.lap, l.actual])) : null;
  if (act) ds.push({ label: `${S.avp.driver.driver} actual ${S.year}`, data: labels.map((i) => act.get(i) ?? null), borderColor: "#f2f4f7", backgroundColor: "#f2f4f7", showLine: false, pointRadius: 2.5 });
  chart("ch-ov-laps", { type: "line", data: { labels, datasets: ds },
    options: { scales: { x: axis("Lap"), y: axis("Lap time (s)") }, plugins: { tooltip: { callbacks: { afterBody: (it) => { const l = P.laps[it[0].dataIndex]; return `${tc(l.Compound)} age ${l.TyreAge} · pace loss +${l.LightGBMIncrement.toFixed(3)} s`; } } } } } });
  $("ov-laps-tag").textContent = act ? "model prediction vs actual laps" : "hybrid: X1 base + LightGBM pace loss";
  S.charts["ch-ov-laps"].$cursor = SIM.lap - 1;
}
function renderStintChart(lap) {
  const P = curPlan(), L = P.laps[lap - 1];
  const stint = P.laps.filter((l) => l.Stint === L.Stint);
  const ages = stint.map((l) => l.TyreAge), inc = stint.map((l) => l.LightGBMIncrement);
  const key = `${SIM.planKey}-${L.Stint}-${P.label}`;
  if (S.charts["ch-ov-deg"] && S.charts["ch-ov-deg"].$key === key) { const ch = S.charts["ch-ov-deg"]; ch.$cursor = L.TyreAge - 1; ch.draw(); return; }
  chart("ch-ov-deg", { type: "line", data: { labels: ages, datasets: [
    { label: `${tc(L.Compound)} · stint ${L.Stint} pace loss vs age-one tyre (s)`, data: inc, borderColor: COLORS[L.Compound], backgroundColor: COLORS[L.Compound] + "22", fill: true, pointRadius: 0, borderWidth: 2.4 }] },
    options: { scales: { x: axis("Tyre age (laps)"), y: axis("Seconds lost per lap", { suggestedMax: WEAR_CRIT + 0.1, min: Math.min(0, ...inc) }) }, plugins: { wearBands: { on: true } } } });
  S.charts["ch-ov-deg"].$key = key; S.charts["ch-ov-deg"].$cursor = L.TyreAge - 1;
}

// ================================================================== Strategy Lab
function renderLab() {
  const D = SIM.data, A = D.ai, o = S.opt, b = o.best;
  // plan list
  const box = $("lab-timeline"); box.innerHTML = "";
  let lap = 1;
  A.strategy.forEach((s, i) => {
    const st = b.stints[i], end = lap + s.laps - 1;
    box.appendChild(el("li", { className: s.compound }, `<span class="laps">LAP ${lap}–${end}</span><span class="what">${tyreDot(s.compound)}${s.compound}</span><span class="det">${s.laps} laps · ${fmtRace(st.HybridStintTime).replace(/^0:/, "")} · pace loss +${st.LightGBMDegIncrement.toFixed(2)} s</span>`));
    if (i < A.strategy.length - 1) box.appendChild(el("li", { className: "pit" }, `<span class="laps">LAP ${end}</span><span class="what">PIT STOP → ${A.strategy[i + 1].compound}</span><span class="det">pit loss ${D.pitLoss} s · window ${D.windows[i].lo}–${D.windows[i].hi}</span>`));
    lap = end + 1;
  });
  box.appendChild(el("li", {}, `<span class="laps">FINISH</span><span class="what">${fmtRace(A.time)}</span><span class="det">estimated race time · GA seed ${o.seed}</span>`));
  $("lab-tag").textContent = `GA ${o.config.population_size} × ${o.config.generations} · seed ${o.seed}`;

  // why
  const why = [];
  if (D.factors) {
    const f = D.factors;
    why.push(`Team-specific inputs for <b>${f.driver} (${f.team})</b>: pace +${f.qgap.toFixed(3)} s, grid P${Math.round(f.grid)}, tyre pace loss ${f.wear_delta >= 0 ? "+" : ""}${f.wear_delta.toFixed(4)} s per lap of tyre age vs the field, pit loss ${f.pit_loss.toFixed(2)} s.` +
      (D.neutral ? (D.neutral.label === A.label ? ` The plan matches the team-neutral one (${D.neutral.label}).` : ` Without the team's data the GA would pick ${D.neutral.label} (pit ${D.neutral.pits.join(", ")}).`) : ""));
  }
  if (o.baseline) why.push(`<b>${fmtGap(-o.baseline.gap_to_best)} s</b> vs the fixed baseline ${label(o.baseline.strategy)} (an even Medium → Hard split).`);
  const sumDeg = (r) => r.stints.reduce((a, s) => a + s.LightGBMDegIncrement, 0);
  const otherStops = D.alts.find((x) => x.strategy.length !== A.strategy.length);
  if (otherStops) {
    const ds = otherStops.res.pit_stops - b.pit_stops, dWear = sumDeg(b) - sumDeg(otherStops.res);
    why.push(`A ${otherStops.res.pit_stops}-stop plan (${label(otherStops.strategy)}) is <b>${fmtGap(otherStops.time - A.time)} s</b>: ${ds > 0 ? `the extra stop adds ${(ds * D.pitLoss).toFixed(1)} s of pit loss but saves only ${dWear.toFixed(1)} s of tyre pace loss` : `one stop fewer saves ${(-ds * D.pitLoss).toFixed(1)} s of pit loss but costs ${(-dWear).toFixed(1)} s more tyre pace loss`}.`);
  }
  D.windows.forEach((w) => {
    const parts = [];
    if (w.earlier != null) parts.push(`one lap earlier ${fmtGap(w.earlier)} s`);
    if (w.later != null) parts.push(`one lap later ${fmtGap(w.later)} s`);
    why.push(`Stop ${w.k + 1} on lap <b>${w.pit}</b>: ${parts.join(", ")}. Window laps ${w.lo}–${w.hi} stay within ${WINDOW_TOL} s.`);
    if (w.bestPt.pit !== w.pit) why.push(`<span class="warn">Honest note:</span> pitting on lap ${w.bestPt.pit} would be ${fmtGap(w.bestPt.time - A.time)} s. The GA (30 × 50, seed ${o.seed}) stopped one step from this neighbour; the difference is within the window.`);
  });
  const bestSwap = D.swaps.slice().sort((x, y) => x.time - y.time)[0];
  if (bestSwap) why.push(`Compound choice: the best alternative compound (${label(bestSwap.strategy)}) is <b>${fmtGap(bestSwap.time - A.time)} s</b>.`);
  $("lab-why").innerHTML = why.map((h) => `<li>${h}</li>`).join("") + '<li class="note">All times are model estimates: X1 lap time + LightGBM tyre pace loss + the pit-loss assumption, evaluated by the backend.</li>';

  // pit-lap sensitivity
  const colors = ["#e10600", "#2ec5ff", "#b46bff"];
  chart("ch-pit-sweep", { type: "line", data: { datasets: D.windows.map((w, k) => ({ label: `Stop ${k + 1}`, data: w.pts.map((p) => ({ x: p.pit, y: p.time - A.time })), borderColor: colors[k % 3], backgroundColor: colors[k % 3],
    pointRadius: w.pts.map((p) => (p.pit === w.pit ? 6 : 3)), pointStyle: w.pts.map((p) => (p.pit === w.pit ? "rectRot" : "circle")) })) },
    options: { interaction: { mode: "nearest", intersect: false }, scales: { x: axis("Pit lap", { type: "linear", ticks: { stepSize: 1 } }), y: axis("Race time vs GA plan (s)") },
      plugins: { tooltip: { callbacks: { label: (cx) => `pit lap ${cx.raw.x}: ${fmtGap(cx.raw.y)} s` } } } } });
  $("pit-sweep-hint").textContent = `Each point re-evaluates the GA plan with one stop moved (same models, same inputs). The diamond is the GA's pit lap; the flatter the curve, the wider the pit window.`;

  // strategy comparison
  const rows = [{ n: `AI ${A.label}`, t: A.time, c: "#b46bff" }, ...D.alts.map((x) => ({ n: label(x.strategy), t: x.time, c: "#5b6370" }))];
  if (o.baseline) rows.push({ n: `Baseline ${label(o.baseline.strategy)}`, t: o.baseline.estimated_race_time, c: "#2ec5ff" });
  if (D.plans.driver) rows.push({ n: `${selectedDriver()} actual ${D.plans.driver.label}`, t: D.plans.driver.time, c: "#f2f4f7" });
  rows.sort((x, y) => x.t - y.t);
  chart("ch-alt-compare", { type: "bar", data: { labels: rows.map((r) => r.n), datasets: [{ label: "Gap to AI plan (s)", data: rows.map((r) => r.t - A.time), backgroundColor: rows.map((r) => r.c) }] },
    options: { indexAxis: "y", interaction: { mode: "nearest", intersect: true }, plugins: { legend: { display: false }, tooltip: { callbacks: { label: (cx) => `${fmtGap(cx.raw)} s · ${fmtRace(rows[cx.dataIndex].t)}` } } },
      scales: { x: axis("Seconds slower than the AI plan"), y: { grid: { display: false } } } } });
  const t = $("lab-compounds");
  t.innerHTML = "<tr><th>Compound alternative</th><th class='num'>Race time</th><th class='num'>vs AI</th></tr>" +
    D.swaps.slice().sort((x, y) => x.time - y.time).map((x) => `<tr><td>${chips(x.strategy)}</td><td class="num">${fmtRace(x.time)}</td><td class="num">${fmtGap(x.time - A.time)}</td></tr>`).join("");
}

// ================================================================== Tyre Intelligence: life gauges
function renderTyreLife() {
  if (!S.deg) return;
  const box = $("tyre-life"); box.innerHTML = "";
  const M = MAX_AGE();
  S.meta.compounds.forEach((c) => {
    const inc = S.deg.curves[c].increment, n = inc.length;
    const warn = inc.findIndex((v) => v >= WEAR_WARN) + 1 || null, crit = inc.findIndex((v) => v >= WEAR_CRIT) + 1 || null;
    const w1 = (warn || n + 1) - 1, w2 = (crit || n + 1) - 1;
    const card = el("div", { className: "tl-card" });
    card.style.setProperty("--tc", COLORS[c]);
    card.innerHTML = `<h5>${tyreDot(c)}${tc(c)}</h5>
      <div class="tl-gauge"><span class="z-ok" style="width:${(w1 / n) * 100}%"></span><span class="z-warn" style="width:${((w2 - w1) / n) * 100}%"></span><span class="z-crit" style="width:${((n - w2) / n) * 100}%"></span>
        <i class="max" style="left:${(M[c] / n) * 100}%" data-tip="GA maximum stint: ${M[c]} laps"></i></div>
      <div class="tl-scale"><span>1</span><span>tyre age (laps)</span><span>${n}</span></div>
      <dl><dt>Low until</dt><dd>${warn ? `lap ${warn - 1}` : `${n}+ laps`}</dd>
        <dt>High from</dt><dd>${crit ? `lap ${crit}` : `beyond ${n}`}</dd>
        <dt>Loss after 10 / 20 laps</dt><dd>+${inc[9].toFixed(2)} / +${inc[19].toFixed(2)} s</dd>
        <dt>GA maximum stint</dt><dd>${M[c]} laps</dd></dl>`;
    box.appendChild(card);
  });
  $("tyre-life-tag").textContent = `LightGBM · ${circ(S.gp).name} ${S.year} · race progress ${Math.round(Number($("in-progress").value) * 100)}%`;
}

// ================================================================== Race Pace: driver picks + stint performance
function renderDriverQuick() {
  const box = $("driver-quick"); if (!S.race) return;
  const cur = selectedDriver();
  box.innerHTML = "<span>Driver:</span>";
  const mk = (v, t) => { const b = el("button", { type: "button", textContent: t, className: (cur || "") === v ? "on" : "" }); b.onclick = () => { $("in-driver").value = v; $("in-driver").onchange(); }; box.appendChild(b); };
  mk("", "Team-neutral");
  S.race.drivers.slice(0, 12).forEach((d) => mk(d.driver, d.driver));
}
function renderStints(avp) {
  const t = $("avp-stints");
  if (!avp.driver) { t.innerHTML = '<tr><td class="hint">Pick a driver above to compare their real stints with the X1 predictions.</td></tr>'; $("stint-tag").textContent = "actual vs X1 prediction per stint"; return; }
  const by = new Map();
  avp.driver.laps.forEach((l) => { if (!by.has(l.stint)) by.set(l.stint, []); by.get(l.stint).push(l); });
  const slope = (xs, ys) => { const n = xs.length; if (n < 3) return null; const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n; let num = 0, den = 0; xs.forEach((x, i) => { num += (x - mx) * (ys[i] - my); den += (x - mx) ** 2; }); return den ? num / den : null; };
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  t.innerHTML = "<tr><th>Stint</th><th>Tyre</th><th class='num'>Clean laps</th><th class='num'>Actual avg</th><th class='num'>Predicted avg</th><th class='num'>Avg error</th><th class='num'>Actual trend s/lap</th><th class='num'>Predicted trend s/lap</th></tr>" +
    [...by.entries()].map(([s, L]) => {
      const a = mean(L.map((l) => l.actual)), p = mean(L.map((l) => l.predicted));
      const sa = slope(L.map((l) => l.lap), L.map((l) => l.actual)), sp = slope(L.map((l) => l.lap), L.map((l) => l.predicted));
      return `<tr><td>${s}</td><td><span class="chip ${L[0].compound}">${L[0].compound[0]}</span> ${tc(L[0].compound)}</td><td class="num">${L.length}</td><td class="num">${fmtLap(a)}</td><td class="num">${fmtLap(p)}</td><td class="num">${fmtGap(p - a)}</td><td class="num">${sa == null ? "—" : fmtGap(sa)}</td><td class="num">${sp == null ? "—" : fmtGap(sp)}</td></tr>`;
    }).join("");
  $("stint-tag").textContent = `${avp.driver.driver} · ${circ(S.gp).name} ${S.year} · trend = lap-time change per lap (fuel burn + tyre pace loss)`;
}

// Race Pace re-runs (debounced) when the simulated car state changes and the user is looking at it.
let PACE_T = null;
function schedulePace(ms) {
  S.paceStale = true;
  clearTimeout(PACE_T);
  PACE_T = setTimeout(() => { if (document.getElementById("tab-pace").classList.contains("active") && S.meta && S.race) { S.paceStale = false; runPace([]).catch(() => {}); } }, ms);
}
