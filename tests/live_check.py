"""Acceptance checks against a running deployment (default: the live site).

Run: python tests/live_check.py [base_url]
"""

import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE = (sys.argv[1] if len(sys.argv) > 1 else "https://f1-pitwall-intelligence.vercel.app").rstrip("/")
# Expected GA results (seed 42, 2023 inputs, 20 s pit loss) = the results recorded by the GA notebook
# (Objective3_GA_Strategy_LightGBM_X1_FINAL.ipynb §6.37-6.49 original, §17.4 X1), exported in the outputs ZIP.
_GA_ZIP = Path(__file__).resolve().parents[1] / "training" / "notebook_exports" / "F1_PitWall_Final_GA_X1_Outputs.zip"
_nb = pd.read_csv(zipfile.ZipFile(_GA_ZIP).open("original_vs_x1_three_circuit.csv"))
_GP = {"Jeddah": "Saudi_Arabian_Grand_Prix", "Silverstone": "British_Grand_Prix", "Abu Dhabi": "Abu_Dhabi_Grand_Prix"}
_V = {"Original GA (LightGBM + regular XGBoost)": "v1", "Final GA (LightGBM + X1)": "x1"}
EXPECTED = {(_GP[r.Circuit], _V[r.Configuration]): ("-".join(s.strip()[0] + "".join(ch for ch in s if ch.isdigit())
                                                             for s in r.BestStrategy.split("->")), float(r.OptimizedRaceTime))
            for r in _nb.itertuples()}
rows = []


def call(path, body=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=280) as r:
        raw = r.read()
        return r.status, (json.loads(raw) if r.headers.get_content_type() == "application/json" else raw.decode())


def check(name, ok, detail=""):
    rows.append(("PASS" if ok else "FAIL", name, detail))


s, h = call("/api/health")
check("backend health, default model = X1", s == 200 and h["default"] == "x1" and set(h["model_sets"]) == {"v1", "x1"}, json.dumps(h))
s, home = call("/")
check("homepage served at / (link to the pit wall)", s == 200 and 'href="/dashboard"' in home and "landing.js" in home)
s, page = call("/dashboard")
check("dashboard served at /dashboard", s == 200 and "tab-strategy" in page and "pit-banner" in page and "race.js" in page and "assistant.js" in page)
for asset in ("/static/app.js?v=4.5", "/static/race.js?v=4.3", "/static/styles.css?v=4.8", "/static/assistant.js?v=1.2", "/static/theme.js?v=1.0", "/static/landing.css?v=4.1", "/static/landing.js?v=4.0"):
    check(f"asset {asset}", call(asset)[0] == 200)
for gp in ("Saudi_Arabian_Grand_Prix", "British_Grand_Prix", "Abu_Dhabi_Grand_Prix"):
    short = gp.split("_")[0]
    _, d = call("/api/degradation", {"grand_prix": gp})
    check(f"{short}: LightGBM curves S/M/H", all(len(d["curves"][c]["deg_delta"]) == 45 for c in ("SOFT", "MEDIUM", "HARD")))
    _, l = call("/api/pace/lap", {"grand_prix": gp, "compound": "MEDIUM", "tyre_age": 10, "lap_number": 20})
    out_of_range = [w["variable"] for w in l["weather_checks"] if not w["within"]]
    check(f"{short}: X1 lap prediction", l["model_version"] == "x1" and 80 < l["lap_time"] < 110,
          f"{l['lap_time']:.3f} s; out-of-range weather: {out_of_range or 'none'}")
    for v in ("x1", "v1"):
        _, o = call("/api/strategy/optimise", {"grand_prix": gp, "model_version": v})
        lab = "-".join(f"{x['compound'][0]}{x['laps']}" for x in o["best"]["strategy"])
        exp = EXPECTED[(gp, v)]
        check(f"{short}: GA with {'X1' if v == 'x1' else 'original baseline'} = notebook", lab == exp[0] and abs(o["best"]["fitness"] - exp[1]) < 1e-3,
              f"{lab} {o['best']['fitness']:.3f}")
try:
    call("/api/strategy/optimise", {"grand_prix": "Monaco"})
    check("invalid input rejected", False, "no error")
except urllib.error.HTTPError as e:
    check("invalid input rejected with HTTP 422", e.code == 422)

print(f"Target: {BASE}")
for st, n, det in rows:
    print(f"{st:5s} {n:48s} {det}")
print("SUMMARY:", {k: sum(1 for r in rows if r[0] == k) for k in ("PASS", "FAIL")})
sys.exit(1 if any(r[0] == "FAIL" for r in rows) else 0)
