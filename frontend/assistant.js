/* F1 Pit Wall Intelligence — built-in pit-wall assistant.
 *
 * No external AI service, no API key, no cost. It matches the question to a topic (keyword rules) and answers
 * with the numbers the dashboard has already computed: the GA plan (S.opt), the race-simulation analysis
 * (SIM.data: pit windows, pit-lap sweep, compound swaps, alternatives, team factors), the LightGBM curves (S.deg)
 * and the model metadata (/api/meta). It never invents a number: if the data is not loaded it says so.
 * Loaded after race.js and app.js; uses their globals at call time.
 */
"use strict";

const ASSIST = { open: false, history: [] };

// LightGBM Abu Dhabi metrics (Objective 1 notebook, evaluated once on the unseen circuit; docs/TECHNICAL_HANDOVER.md §6).
const LGBM_METRICS = { mae: 0.596, rmse: 0.791, r2: -0.199, bias: -0.477, linMae: 0.557, meanMae: 0.750 };

const ready = () => !!(S.opt && SIM.data);
const notReady = () => "The analysis is still running. Give it a few seconds and ask again.";
const b = (x) => `<b>${x}</b>`;
const curLap = () => SIM.lap || 1;
const lapRow = () => { const P = curPlan(); return P.laps[Math.min(curLap(), P.laps.length) - 1]; };
const who = () => (selectedDriver() ? `${selectedDriver()} (${selectedTeam()})` : "the team-neutral car");
const compoundIn = (q) => ["SOFT", "MEDIUM", "HARD"].filter((c) => q.includes(c.toLowerCase()));
const lapNumberIn = (q) => { const m = q.match(/\blap\s*(\d{1,2})\b/) || q.match(/\bl(\d{1,2})\b/) || q.match(/\b(\d{1,2})\b/); return m ? Number(m[1]) : null; };

// ================================================================== answers
const TOPICS = [
  {
    id: "help", keys: [/^(hi|hello|hey|salam|help|what can you do|\?)\b/, /what can (you|i) ask/, /how do i use/],
    answer: () => `I'm the pit-wall assistant. I answer from this dashboard's own models and the current race simulation. Try:<ul>
      <li>${b("Why this strategy?")} or ${b("When should I pit?")}</li>
      <li>${b("What if we pit on lap 25?")} or ${b("What if we stay out longer?")}</li>
      <li>${b("How worn are the tyres?")}, ${b("Soft vs hard")}, ${b("One stop or two?")}</li>
      <li>${b("Team factors")}, ${b("How accurate is X1?")}, ${b("How does the GA work?")}, ${b("Limitations")}</li>
      <li>Commands: ${b("go to lap 20")}, ${b("start the race")}, ${b("open strategy lab")}</li></ul>`,
  },
  {
    id: "goto", keys: [/\b(go|jump|skip|take me) to lap\b/, /^lap \d+$/],
    answer: (q) => {
      if (!ready()) return notReady();
      const n = lapNumberIn(q), max = raceLaps();
      if (!n || n < 1 || n > max) return `Tell me a lap between 1 and ${max}, e.g. "go to lap 20".`;
      pauseSim(); showTab("overview"); goLap(n);
      return `Moved the simulation to ${b("lap " + n)}. ${pitAnswer()}`;
    },
  },
  {
    id: "play", keys: [/\b(start|play|resume|run) (the )?(race|simulation|sim)\b/, /^(start|play|go)$/],
    answer: () => { if (!ready()) return notReady(); showTab("overview"); if (!SIM.timer) playSim(); return "Race simulation running on Race Control. PIT NOW calls will appear as the AI pit laps come up."; },
  },
  {
    id: "pause", keys: [/\b(pause|stop) (the )?(race|simulation|sim)\b/],
    answer: () => { pauseSim(); return `Simulation paused on lap ${curLap()}.`; },
  },
  {
    id: "tab", keys: [/\bopen\b|\bshow me\b|\bgo to (the )?(strategy|tyre|race|track|weather|simulator)/],
    answer: (q) => {
      const map = [[/strategy lab|\blab\b/, "strategy", "Strategy Lab"], [/simulator/, "sim", "Strategy Simulator"], [/tyre|tire/, "tyres", "Tyre Intelligence"],
        [/pace/, "pace", "Race Pace"], [/track|weather/, "track", "Track & Weather"], [/race control|overview|home/, "overview", "Race Control"]];
      const hit = map.find(([re]) => re.test(q));
      if (!hit) return null;
      showTab(hit[1]); return `Opened ${b(hit[2])}.`;
    },
  },
  {
    id: "whatif", keys: [/what if|instead|pit (on|at) lap|box (on|at) lap|stop (on|at) lap|earlier|later|stay out|extend|undercut|overcut/],
    answer: (q) => whatIf(q),
  },
  {
    id: "when", keys: [/when (should|do|will|to)|next (pit|stop)|pit now|box now|should (we|i) (pit|box)|how many laps (until|to|left)|countdown/],
    answer: () => pitAnswer(),
  },
  {
    id: "window", keys: [/pit window|window/],
    answer: () => {
      if (!ready()) return notReady();
      const D = SIM.data;
      return `Pit windows for the AI plan ${b(D.ai.label)}:<ul>${D.windows.map((w) => `<li>Stop ${w.k + 1}: GA pit lap ${b(w.pit)}, window ${b(`laps ${w.lo}–${w.hi}`)}${w.earlier != null ? `, 1 lap earlier ${fmtGap(w.earlier)} s` : ""}${w.later != null ? `, 1 lap later ${fmtGap(w.later)} s` : ""}</li>`).join("")}</ul>
        The window is every pit lap whose re-evaluated race time stays within ${WINDOW_TOL} s of the GA plan (same models, stop moved ±5 laps).`;
    },
  },
  {
    id: "why", keys: [/why|explain (the )?(strategy|plan)|reason|recommend|best strategy|what (is|'s) the (plan|strategy)|strategy/],
    answer: () => {
      if (!ready()) return notReady();
      const D = SIM.data, A = D.ai, o = S.opt;
      const pts = [`The Genetic Algorithm searched ${o.config.population_size} × ${o.config.generations} strategies for ${who()} at ${circ(S.gp).full} ${S.year} and picked ${b(A.label)} (pit ${A.pits.join(", ") || "none"}), estimated race time ${b(fmtRace(A.time))}.`];
      if (o.baseline) pts.push(`That is ${b(Math.abs(o.baseline.gap_to_best).toFixed(3) + " s " + (o.baseline.gap_to_best >= 0 ? "faster" : "slower"))} than the fixed baseline ${label(o.baseline.strategy)}.`);
      const sumDeg = (r) => r.stints.reduce((a, s) => a + s.LightGBMDegIncrement, 0);
      const other = D.alts.find((x) => x.strategy.length !== A.strategy.length);
      if (other) {
        const ds = other.res.pit_stops - o.best.pit_stops, dW = sumDeg(o.best) - sumDeg(other.res);
        pts.push(`A ${other.res.pit_stops}-stop plan (${label(other.strategy)}) is ${b(fmtGap(other.time - A.time) + " s")}: ${ds > 0 ? `the extra stop costs ${(ds * D.pitLoss).toFixed(1)} s of pit loss but saves only ${dW.toFixed(1)} s of tyre pace loss` : `one stop fewer saves ${(-ds * D.pitLoss).toFixed(1)} s of pit loss but costs ${(-dW).toFixed(1)} s more tyre pace loss`}.`);
      }
      const sw = D.swaps.slice().sort((x, y) => x.time - y.time)[0];
      if (sw) pts.push(`The best different compound choice (${label(sw.strategy)}) is ${b(fmtGap(sw.time - A.time) + " s")}.`);
      if (D.factors && D.neutral) pts.push(D.neutral.label === A.label ? `With the team's own data the plan is the same as the team-neutral one.` : `Without the team's data the GA would pick ${D.neutral.label}; the team's pace, tyre pace loss and pit loss move it to ${A.label}.`);
      return pts.join(" ") + `<br><span class="as-src">Model estimates: X1 lap time + LightGBM tyre pace loss + pit loss ${D.pitLoss.toFixed(1)} s. Full breakdown in Strategy Lab.</span>`;
    },
  },
  {
    id: "stops", keys: [/one.?stop|two.?stop|1.?stop|2.?stop|three.?stop|how many stops|number of stops/],
    answer: () => {
      if (!ready()) return notReady();
      const D = SIM.data, A = D.ai;
      const byStops = {};
      [{ strategy: A.strategy, time: A.time }, ...D.alts].forEach((x) => { const s = x.strategy.length - 1; if (!byStops[s] || x.time < byStops[s].time) byStops[s] = x; });
      const rows = Object.entries(byStops).sort((a, b2) => a[0] - b2[0]).map(([s, x]) => `<li>${s}-stop best found: ${label(x.strategy)} · ${fmtRace(x.time)} (${x.time === A.time ? "AI plan" : fmtGap(x.time - A.time) + " s"})</li>`);
      return `The AI plan is a ${b(A.pits.length + "-stop")}. Best plans per number of stops among the GA's top results:<ul>${rows.join("")}</ul>Each extra stop costs about ${D.pitLoss.toFixed(1)} s of pit loss, so it only pays if fresher tyres save more than that.`;
    },
  },
  {
    id: "wear", keys: [/wear|degrad|worn|tyre (state|condition|life)|how (old|long).*tyre|\bgrip\b|\btires?\b/],
    answer: (q) => {
      if (!ready()) return notReady();
      const L = lapRow(), [lvl, name] = wearLevel(L.LightGBMIncrement);
      const cs = compoundIn(q);
      let s = `On lap ${curLap()} ${who()} is on ${b(tc(L.Compound))}, ${L.TyreAge} ${L.TyreAge === 1 ? "lap" : "laps"} old, losing ${b("+" + L.LightGBMIncrement.toFixed(3) + " s")} per lap vs age one (LightGBM estimate). Status: ${b(name)}${lvl !== "ok" ? "" : " (below the 0.3 s warning line)"}.`;
      if (S.deg) {
        const list = cs.length ? cs : [L.Compound];
        s += "<ul>" + list.map((c) => { const inc = S.deg.curves[c].increment; const w = inc.findIndex((v) => v >= WEAR_WARN) + 1; return `<li>${tc(c)}: +${inc[9].toFixed(2)} s after 10 laps, +${inc[19].toFixed(2)} s after 20${w ? `, worn from lap ${w}` : ""}; GA max stint ${MAX_AGE()[c]} laps</li>`; }).join("") + "</ul>";
      }
      return s + `<span class="as-src">Warning 0.3 s / critical 0.6 s are display thresholds, not model outputs.</span>`;
    },
  },
  {
    id: "compound", keys: [/soft|medium|hard|compound|which tyre|best tyre/],
    answer: () => {
      if (!ready() || !S.deg) return notReady();
      const D = SIM.data, A = D.ai;
      const rows = S.meta.compounds.map((c) => { const inc = S.deg.curves[c].increment; return `<li>${tyreDot(c)}${tc(c)}: +${inc[9].toFixed(2)} s after 10 laps, +${inc[19].toFixed(2)} s after 20 · max stint ${MAX_AGE()[c]} laps</li>`; });
      const sw = D.swaps.slice().sort((x, y) => x.time - y.time).slice(0, 3).map((x) => `<li>${label(x.strategy)}: ${fmtGap(x.time - A.time)} s</li>`);
      return `Tyre pace loss from LightGBM at ${circ(S.gp).name} ${S.year}:<ul>${rows.join("")}</ul>The AI plan uses ${b(A.strategy.map((s) => tc(s.compound)).join(" → "))}. Swapping one stint's compound:<ul>${sw.join("") || "<li>no valid swap</li>"}</ul><span class="as-src">Note: X1 itself shows only a weak compound effect (check D fails), so compound differences come mostly from LightGBM pace loss.</span>`;
    },
  },
  {
    id: "team", keys: [/team|driver|factor|qualif|grid|pit loss|pit.?stop (loss|time)|mclaren|ferrari|red bull|mercedes|aston|alpine|williams|haas|sauber|racing bulls/],
    answer: () => {
      if (!ready()) return notReady();
      const D = SIM.data, f = D.factors;
      if (!f) return selectedDriver()
        ? `Team-specific strategy is ${b("off")} for ${selectedDriver()}: the GA uses the team-neutral notebook inputs (only the qualifying gap changes). Tick "Team-specific strategy" in the sidebar to use ${selectedTeam()}'s data.`
        : `No driver selected, so the GA is ${b("team-neutral")} (the notebook setting: median qualifying gap, grid P9, pit loss ${D.pitLoss} s). Pick a driver in the sidebar to use their team's pace, grid, tyre pace loss and pit-stop loss.`;
      return `Team-specific inputs for ${b(f.driver + " · " + f.team)} (from historical data, models unchanged):<ul>
        <li>Pace: +${f.qgap.toFixed(3)} s to pole (${f.qgap_source})</li>
        <li>Grid: P${Math.round(f.grid)} (${f.grid_source})</li>
        <li>Tyre pace loss vs field: ${f.wear_delta >= 0 ? "+" : ""}${f.wear_delta.toFixed(4)} s per lap of tyre age (${f.wear_source})</li>
        <li>Pit loss: ${f.pit_loss.toFixed(2)} s (${f.pit_source})</li></ul>
        Plan with team data: ${b(D.ai.label)}${D.neutral ? `; team-neutral plan: ${b(D.neutral.label)}` : ""}.`;
    },
  },
  {
    id: "pitnow", keys: [/pit now/, /notification|alert|banner|\b(green|yellow|red)\b|colou?r|sound|beep|what does .* mean|\bmean(s|ing)?\b/],
    answer: () => `The simulation sends strategy calls from the GA plan:<ul>
      <li>${b("Green")}: strategy stable, pit stop complete, chequered flag.</li>
      <li>${b("Yellow")}: pit window approaching (3 laps before or when the window opens), box next lap, estimated tyre-related pace loss warning (+0.3 s) or high (+0.6 s), strategy deviation or change.</li>
      <li>${b("Red · PIT NOW")}: the GA pit lap is reached. It shows the next compound and the benefit = model race time if you stay out one more lap minus the GA plan.</li></ul>
      Each device runs its own simulation, so alerts depend on the driver chosen on that screen. It is a replay of historical inputs, not live timing.`,
  },
  {
    id: "x1", keys: [/x1|xgboost|lap.?time model|objective 2|accura|mae|r2|r²|error|how good|reliable|trust/],
    answer: (q) => {
      const X = S.meta?.sets?.x1?.xgboost, ab = S.meta?.comparison?.abu_dhabi;
      if (/lightgbm|tyre model|degradation model|objective 1/.test(q)) return lgbmAnswer();
      if (!X) return notReady();
      const checks = (X.readiness_checks || []).map((c) => `<li>${c.Check}: ${b(c.Result)} (${c.Evidence})</li>`).join("");
      return `${b("Lap-time model: XGBoost X1")} (Objective 2, monotone: an older tyre or a later lap is never predicted faster).<ul>
        <li>Abu Dhabi (unseen circuit) MAE ${b(X.test_mae.toFixed(4) + " s")}${ab ? `, RMSE ${ab.X1.RMSE.toFixed(3)}, R² ${ab.X1.R2.toFixed(3)}, bias ${ab.X1.Bias.toFixed(3)} s` : ""}</li>
        <li>Transfer score (development CV) ${X.transfer_mae.toFixed(4)} s · original XGBoost ${S.meta.models?.xgboost?.transfer_mae ?? "0.6563"} s</li></ul>
        Readiness checks for the GA:<ul>${checks}</ul>X1 was chosen for physical consistency at comparable accuracy, not for being more accurate. The negative R² is mostly race-level bias plus lap noise. For tyre pace loss ask "LightGBM accuracy".`;
    },
  },
  {
    id: "lgbm", keys: [/lightgbm|tyre model|degradation model|objective 1/],
    answer: () => lgbmAnswer(),
  },
  {
    id: "ga", keys: [/\bga\b|genetic|optimi[sz]|objective 3|algorithm|how does .* (work|choose|find)|fitness|generation|population|mutation|crossover|seed/],
    answer: () => {
      const g = S.meta?.ga; if (!g) return notReady();
      const c = g.config;
      return `${b("Genetic Algorithm (Objective 3)")}: each candidate is a list of stints (compound + laps), ${g.min_stints}–${g.max_stints} stints, at least ${g.min_stint_length} laps each, at least 2 compounds, laps summing to the race distance, max tyre age S${g.max_tyre_age.SOFT}/M${g.max_tyre_age.MEDIUM}/H${g.max_tyre_age.HARD}.<ul>
        <li>Fitness (hybrid): race time = Σ laps of X1 lap time at tyre age 1 + LightGBM pace loss increment, + stops × pit loss. Lower is better.</li>
        <li>Population ${c.population_size}, ${c.generations} generations, tournament size ${c.tournament_size}, ${c.elite_count} elites kept, crossover ${c.crossover_rate}, mutation ${c.mutation_rate}.</li>
        ${S.opt ? `<li>This run: seed ${S.opt.seed}, ${S.opt.history.length - 1} generations in ${S.opt.elapsed_seconds.toFixed(1)} s, best ${fmtRace(S.opt.best.estimated_race_time)}.</li>` : ""}</ul>
        The GA is stochastic: across 5 seeds it finds the same or practically equivalent plans (within a few hundredths of a second).`;
    },
  },
  {
    id: "limits", keys: [/limit|weakness|problem|downside|not modell?ed|assumption|caveat|can't|cannot/],
    answer: () => {
      const X = S.meta?.sets?.x1?.xgboost;
      return `Honest limitations:<ul>
        <li>${b("Race simulation")}: historical 2023–2025 inputs replayed lap by lap, not live data. No safety cars, traffic, overtaking or weather changes during the race.</li>
        <li>${b("X1 lap time")}: ${(X?.limitations || ["dry laps only", "weak tyre-age and compound effects"]).join("; ")}. GA readiness checks C and D fail.</li>
        <li>${b("LightGBM pace loss")}: Abu Dhabi MAE ${LGBM_METRICS.mae} s with bias ${LGBM_METRICS.bias} s; its predicted pace-loss rate is about half the observed one, so it under-predicts degradation.</li>
        <li>${b("GA")}: optimises the model's race time, so it inherits the models' errors; pit loss is an assumption (${S.opt ? S.opt.context.pit_stop_penalty.toFixed(1) : 20} s); results vary slightly by seed.</li>
        <li>${b("Team mode")}: team factors are estimated from other races and shrunk towards the field; grid penalties are not in the data.</li></ul>`;
    },
  },
  {
    id: "live", keys: [/live|real.?time|real race|is this real|actual race|fake|simulat/],
    answer: () => `It is a ${b("simulation")}, clearly not live. Every lap time and tyre pace-loss value comes from the models (X1 + LightGBM) using ${circ(S.gp)?.full || "the circuit"} ${S.year} inputs; the plan comes from the GA. Real FastF1 data is used for the speed-trap readings and for "actual vs predicted" in Race Pace.`,
  },
  {
    id: "time", keys: [/race time|how long|total time|finish time|estimated time/],
    answer: () => {
      if (!ready()) return notReady();
      const A = SIM.data.ai, P = curPlan(), L = lapRow();
      return `Estimated race time for the AI plan ${b(A.label)}: ${b(fmtRace(A.time))}. After lap ${curLap()} the elapsed time is ${fmtRace(L.elapsed)}${SIM.planKey !== "ai" ? `; the car's plan (${P.name}) finishes in ${fmtRace(P.time)} (${fmtGap(P.time - A.time)} s)` : ""}.`;
    },
  },
  {
    id: "weather", keys: [/weather|temperature|\btemp\b|\brain|humid|\bwind\b|pressure|\bhot\b|\bcold\b/],
    answer: () => {
      if (!S.opt) return notReady();
      const w = S.opt.context.weather;
      return `Weather inputs for ${circ(S.gp).full} ${S.year} (race averages): air ${w.air_temp.toFixed(1)} °C, track ${w.track_temp.toFixed(1)} °C, humidity ${w.humidity.toFixed(0)}%, pressure ${w.pressure.toFixed(1)} hPa, wind ${w.wind_speed.toFixed(1)} m/s. They feed the X1 lap-time model. You can change them on ${b("Track & Weather")} and the GA re-runs. X1 is a dry-lap model, so rain is not modelled.`;
    },
  },
  {
    id: "abu", keys: [/abu dhabi|yas marina|unseen|test circuit|holdout|generali[sz]/],
    answer: () => `${b("Abu Dhabi (Yas Marina)")} is the unseen test circuit: X1 was trained on Jeddah and Silverstone only and evaluated once on Abu Dhabi (MAE ${S.meta?.sets?.x1?.xgboost?.test_mae?.toFixed(4) ?? "0.8483"} s). LightGBM's Abu Dhabi MAE is ${LGBM_METRICS.mae} s. No Abu Dhabi data was used for training or model selection.`,
  },
  {
    id: "hybrid", keys: [/hybrid|how is .* calculat|how .* comput|formula|lap time (is|calculated)/],
    answer: () => `Every simulated lap = ${b("X1 lap time at tyre age 1")} (pace for that lap number, weather and qualifying gap) ${b("+ LightGBM pace loss increment")} (estimated seconds lost vs age one at that tyre age${SIM.data?.factors ? ", plus the team's pace-loss difference vs the field" : ""}). Race time = sum of laps + stops × pit loss. This is the same hybrid fitness the GA uses in the Objective 3 notebook.`,
  },
  {
    id: "baseline", keys: [/baseline|compare|vs (the )?fixed|benchmark/],
    answer: () => {
      if (!S.opt?.baseline) return notReady();
      const o = S.opt;
      return `The fixed baseline is ${b(label(o.baseline.strategy))} (an even Medium → Hard split), ${fmtRace(o.baseline.estimated_race_time)}. The GA plan is ${b(Math.abs(o.baseline.gap_to_best).toFixed(3) + " s " + (o.baseline.gap_to_best >= 0 ? "faster" : "slower"))} than that baseline over the race (model estimate).`;
    },
  },
  {
    id: "objectives", keys: [/objective|project|who (made|built)|team members|overview|about/],
    answer: () => `F1 Pit Wall Intelligence has three objectives:<ul><li>${b("Objective 1")}: LightGBM tyre degradation.</li><li>${b("Objective 2")}: XGBoost lap time; X1 (monotone) is the final model.</li><li>${b("Objective 3")}: Genetic Algorithm pit-stop optimiser with the hybrid fitness (X1 + LightGBM + pit loss).</li></ul>The dashboard runs all three and replays the race as a simulation.`,
  },
];

function lgbmAnswer() {
  const m = LGBM_METRICS;
  return `${b("Tyre-degradation model: LightGBM")} (Objective 1), target DegDelta (seconds lost vs a new tyre), features tyre life, compound, FP long-run degradation, fresh tyre, race progress and grid position.<ul>
    <li>Abu Dhabi (evaluated once): MAE ${b(m.mae + " s")}, RMSE ${m.rmse}, R² ${m.r2}, bias ${m.bias} s</li>
    <li>Baselines: linear regression MAE ${m.linMae} s, mean baseline ${m.meanMae} s</li></ul>
    Most of the error is bias: it predicts about half the observed pace-loss rate. None of the 7 alternatives tested beat it in development cross-validation, so it was kept.`;
}

function pitAnswer() {
  if (!ready()) return notReady();
  const D = SIM.data, A = D.ai, lap = curLap();
  const k = A.pits.findIndex((p) => p >= lap);
  if (k < 0) return `On lap ${lap}: all stops are done (${A.pits.length}). Run to the flag on ${tc(lapRow().Compound)}.`;
  const p = A.pits[k], w = D.windows[k], next = tc(A.strategy[k + 1].compound), toGo = p - lap;
  const ben = w.later != null ? (w.later >= 0 ? ` Staying out one more lap costs ${w.later.toFixed(3)} s.` : ` Staying out one more lap is ${(-w.later).toFixed(3)} s faster (within the window).`) : "";
  if (toGo === 0) return `${b("PIT NOW")}: box at the end of lap ${p} for ${b(next)}.${ben}`;
  return `On lap ${lap}: next stop is ${b("lap " + p)} (in ${toGo} ${toGo === 1 ? "lap" : "laps"}) for ${b(next)}, stop ${k + 1} of ${A.pits.length}. Pit window laps ${w.lo}–${w.hi}.${ben}`;
}

function whatIf(q) {
  if (!ready()) return notReady();
  const D = SIM.data, A = D.ai;
  if (!A.pits.length) return "The AI plan has no pit stops to move.";
  const lapCur = curLap();
  let k = A.pits.findIndex((p) => p >= lapCur); if (k < 0) k = A.pits.length - 1;
  const w = D.windows[k];
  const n = lapNumberIn(q);
  let target = null;
  const rel = q.match(/(\d+)\s*(more\s*)?laps?\s*(later|longer|more|earlier|sooner|extra)/) || q.match(/(?:stay out|extend|later|earlier|sooner)\D{0,12}?(\d+)/);
  const abs = q.match(/\b(?:pit|box|stop)\w*\s+(?:on|at|in)?\s*lap\s*(\d{1,2})\b/) || q.match(/\blap\s*(\d{1,2})\b/);
  if (rel) { const num = Number(rel[1]) || 1; target = /earlier|sooner|undercut/.test(q) ? w.pit - num : w.pit + num; }
  else if (abs) target = Number(abs[1]);
  else target = /earlier|sooner|undercut/.test(q) ? w.pit - 1 : w.pit + 1;
  void n;
  // which stop: the one nearest to the target
  let kk = k, best = Infinity;
  D.windows.forEach((x, i) => { const d = Math.abs(x.pit - target); if (d < best) { best = d; kk = i; } });
  const W = D.windows[kk], pt = W.pts.find((x) => x.pit === target);
  if (target === W.pit) return `Lap ${target} is already the GA pit lap for stop ${kk + 1} (${fmtRace(A.time)}).`;
  if (!pt) {
    const range = `${Math.min(...W.pts.map((x) => x.pit))}–${Math.max(...W.pts.map((x) => x.pit))}`;
    return `I only have re-evaluated pit laps ${range} for stop ${kk + 1} (the GA lap ±5, valid stints only). Lap ${target} is outside that range, so I can't give a model number for it. Try the Strategy Simulator tab to evaluate any plan.`;
  }
  const d = pt.time - A.time, inWin = target >= W.lo && target <= W.hi;
  return `Moving stop ${kk + 1} from lap ${W.pit} to ${b("lap " + target)}: estimated race time ${fmtRace(pt.time)}, ${b(fmtGap(d) + " s")} vs the AI plan. ${inWin ? `That is inside the pit window (laps ${W.lo}–${W.hi}), so it is a near-equal option.` : `That is outside the pit window (laps ${W.lo}–${W.hi}).`}${W.bestPt.pit !== W.pit ? ` The fastest pit lap in the sweep is ${W.bestPt.pit} (${fmtGap(W.bestPt.time - A.time)} s).` : ""}<br><span class="as-src">Same models and inputs, only the pit lap moved.</span>`;
}

// ================================================================== matching
function answer(raw) {
  const q = raw.toLowerCase().replace(/[’']/g, "'").trim();
  if (!q) return null;
  // score = number of key patterns matched; earlier topics win ties (commands and specific questions first)
  const ranked = TOPICS.map((t, i) => ({ t, i, s: t.keys.reduce((a, re) => a + (re.test(q) ? 1 : 0), 0) }))
    .filter((x) => x.s > 0).sort((a, c) => c.s - a.s || a.i - c.i);
  for (const { t } of ranked) {
    try { const r = t.answer(q); if (r) return r; } catch (e) { return `I couldn't compute that from the current data (${e.message}).`; }
  }
  return `I can only answer questions about this dashboard: the strategy, pit stops, tyres, team factors, models, the GA and the simulation. I can't answer general questions. Try one of the suggestions below.`;
}

// ================================================================== UI
const SUGGEST = ["Why this strategy?", "When should I pit?", "What if we stay out 3 laps longer?", "How worn are the tyres?", "One stop or two?", "Team factors", "How accurate is X1?", "How does the GA work?", "Limitations"];

function addMsg(who, html) {
  const log = $("as-log");
  const m = el("div", { className: "as-msg " + who }, html);
  log.appendChild(m); log.scrollTop = log.scrollHeight;
}
function ask(text) {
  addMsg("me", text.replace(/</g, "&lt;"));
  const r = answer(text);
  setTimeout(() => addMsg("bot", r), 120);
}
function toggleAssist(open = !ASSIST.open) {
  ASSIST.open = open;
  $("as-panel").hidden = !open;
  $("as-fab").setAttribute("aria-expanded", String(open));
  if (open) {
    if (!$("as-log").children.length) addMsg("bot", `Box, box. I'm the pit-wall assistant for ${circ(S.gp)?.full || "this race"}. Ask me about the strategy, pit stops, tyres or the models. My answers use this dashboard's own numbers.`);
    $("as-input").focus();
  }
}
function initAssistant() {
  const fab = el("button", { id: "as-fab", className: "as-fab", type: "button", title: "Ask the pit wall" }, `<span class="as-ico">💬</span><span>Ask the pit wall</span>`);
  fab.setAttribute("aria-expanded", "false"); fab.setAttribute("aria-controls", "as-panel");
  const panel = el("section", { id: "as-panel", className: "as-panel" }, `
    <header><div><b>Pit-wall assistant</b><span>built in · uses this dashboard's models</span></div><button type="button" id="as-close" aria-label="Close">✕</button></header>
    <div id="as-log" class="as-log" aria-live="polite"></div>
    <div class="as-sugg" id="as-sugg"></div>
    <form id="as-form" autocomplete="off"><input id="as-input" placeholder="Ask about the strategy, tyres, models…" aria-label="Question"><button type="submit">Send</button></form>`);
  panel.hidden = true;
  panel.setAttribute("role", "dialog"); panel.setAttribute("aria-label", "Pit-wall assistant");
  document.body.append(fab, panel);
  SUGGEST.forEach((s) => { const c = el("button", { type: "button", textContent: s }); c.onclick = () => ask(s); $("as-sugg").appendChild(c); });
  fab.onclick = () => toggleAssist();
  $("as-close").onclick = () => toggleAssist(false);
  $("as-form").onsubmit = (e) => { e.preventDefault(); const v = $("as-input").value.trim(); if (!v) return; $("as-input").value = ""; ask(v); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && ASSIST.open) toggleAssist(false); });
}
initAssistant();
