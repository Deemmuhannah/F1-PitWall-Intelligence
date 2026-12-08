/* Homepage: fills the readout and circuit cards with the recorded GA results served by the backend
 * (/api/meta → comparison.three_circuit, X1 rows). Nothing on this page is hard-coded model output. */
"use strict";

// Old dashboard links such as /#strategy now live under /dashboard.
const DASH_TABS = ["overview", "tyres", "pace", "strategy", "sim", "track"];
if (DASH_TABS.includes(location.hash.slice(1))) location.replace("/dashboard" + location.hash);

const NAME = { "Saudi_Arabian_Grand_Prix": "Jeddah", "British_Grand_Prix": "Silverstone", "Abu_Dhabi_Grand_Prix": "Abu Dhabi" };
const title = (c) => c[0] + c.slice(1).toLowerCase();
const fmtRace = (s) => { const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s - h * 3600 - m * 60; return `${h}:${String(m).padStart(2, "0")}:${r.toFixed(3).padStart(6, "0")}`; };
const parse = (label) => label.split("->").map((p) => { const m = p.trim().match(/^([A-Z]+)(\d+)$/); return { compound: m[1], laps: Number(m[2]) }; });

async function load() {
  const box = document.getElementById("lp-circuits");
  try {
    const meta = await (await fetch("/api/meta")).json();
    const rows = (meta.comparison?.three_circuit || []).filter((r) => r.Model === "X1");
    if (!rows.length) throw new Error("no recorded GA results");
    box.innerHTML = "";
    meta.circuits.forEach((c) => {
      const r = rows.find((x) => x.Circuit === NAME[c.grand_prix]);
      if (!r) return;
      const st = parse(r.Strategy);
      let lap = 0;
      const pits = st.slice(0, -1).map((s) => (lap += s.laps));
      const el = document.createElement("article");
      el.className = "circ";
      el.innerHTML = `<h3>${c.name}</h3><div class="full">${c.full} · ${c.race_laps} laps</div>
        <div class="bar">${st.map((s) => `<span class="${s.compound}" style="flex:${s.laps}">${title(s.compound)} ${s.laps}</span>`).join("")}</div>
        <dl><dt>Pit on lap</dt><dd>${pits.join(", ")}</dd><dt>Estimated race time</dt><dd>${fmtRace(r.EstimatedRaceTime)}</dd>
        <dt>Stops</dt><dd>${st.length - 1}</dd></dl>
        <span class="role">${c.role}</span>`;
      box.appendChild(el);
      if (c.grand_prix === "Saudi_Arabian_Grand_Prix") {
        document.getElementById("ro-label").textContent = `${c.name} · recommended`;
        document.getElementById("ro-strategy").textContent = st.map((s) => `${title(s.compound)} ${s.laps}`).join(" → ");
        document.getElementById("ro-time").textContent = fmtRace(r.EstimatedRaceTime);
        document.getElementById("ro-lap").textContent = `box at the end of lap ${pits[0]} · simulated`;
      }
    });
  } catch (e) {
    box.innerHTML = `<div class="circ loading">Could not load the recorded results (${e.message}). The pit wall still works: open it to run the models.</div>`;
    document.getElementById("ro-lap").textContent = "open the pit wall to run the models";
  }
}
load();
