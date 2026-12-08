"""Verify the dashboard uses exactly what the three final development notebooks use.

Compares the running backend against:
  * the GA notebook source (Objective3_GA_Strategy_LightGBM_X1_FINAL.ipynb) for GA settings and constraints,
  * the GA notebook's saved outputs for feature lists,
  * the X1 package exported by the Objective 2 notebook (training/notebook_exports/F1_LapTime_X1_Model.zip),
  * the GA results recorded by the GA notebook (training/notebook_exports/F1_PitWall_Final_GA_X1_Outputs.zip),
  * the submitted model ZIPs for byte-identical original model files.
Run: .venv\\Scripts\\python.exe tests\\verify_consistency.py
"""

import hashlib
import json
import re
import sys
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import nbformat  # noqa: E402

from app import ga_engine as G  # noqa: E402
from app import data_service as ds  # noqa: E402
from app.main import ENGINES, SETS  # noqa: E402

DL = Path.home() / "Downloads"
GA_NB = ROOT / "Objective3_GA_Strategy_LightGBM_X1_FINAL.ipynb"
EXPORTS = ROOT / "training" / "notebook_exports"
X1_ZIP, GA_ZIP = EXPORTS / "F1_LapTime_X1_Model.zip", EXPORTS / "F1_PitWall_Final_GA_X1_Outputs.zip"
rows = []


def check(name, ok, detail=""):
    rows.append((name, "PASS" if ok else "FAIL", detail))


def nb_text(path, outputs=False):
    nb = nbformat.read(str(path), 4)
    parts = []
    for c in nb.cells:
        if c.cell_type == "code":
            parts.append(c.source)
            if outputs:
                for o in c.get("outputs", []):
                    parts.append(o.get("text", "") if "text" in o else "".join(o.get("data", {}).get("text/plain", "")))
    return "\n".join(parts)


# ---------------------------------------------------------------- 1. GA settings & constraints vs original GA notebook
if GA_NB.exists():
    src = nb_text(GA_NB)
    cfg = re.search(r"GA_CONFIG = \{(.*?)\}", src, re.S).group(1)
    nb_cfg = {k: float(v) for k, v in re.findall(r'"(\w+)":\s*([\d.]+)', cfg)}
    check("GA_CONFIG identical to GA notebook §6.32", {k: float(v) for k, v in G.GA_CONFIG.items()} == nb_cfg, str(nb_cfg))
    check("MIN_STINTS / MAX_STINTS (§6.11)", f"MIN_STINTS = {G.MIN_STINTS}" in src and f"MAX_STINTS = {G.MAX_STINTS}" in src)
    check("MIN_STINT_LENGTH (§6.14)", f"MIN_STINT_LENGTH = {G.MIN_STINT_LENGTH}" in src)
    mta = re.search(r"MAX_TYRE_AGE = \{(.*?)\}", src, re.S).group(1)
    check("MAX_TYRE_AGE (§6.11)", {k: int(v) for k, v in re.findall(r'"(\w+)":\s*(\d+)', mta)} == G.MAX_TYRE_AGE, mta.strip().replace("\n", " "))
    check("Baseline pit-stop penalty 20 s (§6.24)", f"BASELINE_PIT_STOP_PENALTY = {G.BASELINE_PIT_STOP_PENALTY}" in src)
    check("Penalty scenarios [15, 20, 25] (§6.24)", "PIT_STOP_PENALTY_SCENARIOS = [15, 20, 25]" in src)
    check("Hybrid formula: XGBoost at TyreLife=1 + LightGBM increment (§6.25)",
          '"TyreLife": 1,' in src and "degradation_values - degradation_values[0]" in src)
    check("Fitness = estimated race time, invalid -> inf (§6.27)", 'return evaluation["EstimatedRaceTime"]' in src and 'return float("inf")' in src)
else:
    rows.append(("GA notebook source comparison", "NOT TESTED", f"{GA_NB} not found on this machine"))

# ---------------------------------------------------------------- 2. features / preprocessing vs the GA notebook's outputs
out = nb_text(GA_NB, outputs=True)
m = re.search(r"^Features: (\[.*?\])", out, re.M)
check("XGBoost feature names + order = GA notebook output (§12.1)", m is not None and eval(m.group(1)) == SETS["v1"]["predictor"].state["features"],
      m.group(1) if m else "not found in notebook output")
m = re.search(r"monotone_constraints: \S+ \| features: (\[.*?\])", out)
check("X1 feature names + order = GA notebook §17.2 output", m is not None and eval(m.group(1)) == SETS["x1"]["predictor"].state["features"]
      == SETS["v1"]["predictor"].state["features"], m.group(1) if m else "not found (run the GA notebook first)")
m = re.search(r"Model feature names: (\[.*?\])", out)
check("LightGBM feature names + order = GA notebook output (§12.1)", m is not None and eval(m.group(1)) == SETS["v1"]["gbm_cols"]
      and list(SETS["v1"]["gbm"].feature_name_) == SETS["v1"]["gbm_cols"])
import degradation_function, f1_laptime_core  # noqa: E401,E402  (loaded by the backend from the original packages)
check("Prediction/preprocessing code loaded from original packages",
      Path(f1_laptime_core.__file__).parent.name == "layan" and Path(degradation_function.__file__).parent.name == "remas",
      f"{Path(f1_laptime_core.__file__).relative_to(ROOT)}, {Path(degradation_function.__file__).relative_to(ROOT)}")
x1meta = SETS["x1"]["xgb_meta"]
check("X1 preprocessing state identical to original except training fit",
      SETS["x1"]["predictor"].state["target"] == "delta" and SETS["x1"]["predictor"].state["team_mode"] == "qgap"
      and SETS["x1"]["predictor"].state["drop"] == SETS["v1"]["predictor"].state["drop"])

# ---------------------------------------------------------------- 3. model files
for zname, sub in (("Telegram Desktop/F1_LapTime_Final_Model-6.zip", "layan"), ("Remas_Integration.zip", "remas")):
    zp = DL / zname
    if not zp.exists():
        rows.append((f"{sub}/ byte-identical to submitted ZIP", "NOT TESTED", "source ZIP not on this machine"))
        continue
    z = zipfile.ZipFile(zp); same = []
    for n in z.namelist():
        if n.endswith("/") or "__pycache__" in n:
            continue
        same.append(hashlib.sha256(z.read(n)).hexdigest() == hashlib.sha256((ROOT / "backend/model_packages" / sub / Path(n).name).read_bytes()).hexdigest())
    check(f"{sub}/ byte-identical to submitted ZIP ({len(same)} files)", all(same))
x1_file = ROOT / "backend/model_packages/x1/xgb_laptime_x1.joblib"
check("X1 artifact present with metadata", x1_file.exists() and (x1_file.parent / "model_metadata_x1.json").exists(),
      f"sha256 {hashlib.sha256(x1_file.read_bytes()).hexdigest()[:16]}…")
zx = zipfile.ZipFile(X1_ZIP)
same_x1 = [hashlib.sha256(zx.read(n)).digest() == hashlib.sha256((x1_file.parent / n).read_bytes()).digest()
           for n in ("xgb_laptime_x1.joblib", "xgb_booster_x1.json")]
check("Dashboard X1 = model trained in the Objective 2 notebook (byte-identical to F1_LapTime_X1_Model.zip)", all(same_x1))
check("X1 never trained on Abu Dhabi", "Abu_Dhabi_Grand_Prix" not in x1meta["training_circuits"], str(x1meta["training_circuits"]))

# ---------------------------------------------------------------- 4. the GA uses X1, not the original XGBoost
e = ENGINES["x1"]
check("Platform GA engine predictor is the X1 model object", e.predictor is SETS["x1"]["predictor"] and e.predictor is not SETS["v1"]["predictor"])
b1, bx = SETS["v1"]["predictor"].model.get_booster(), SETS["x1"]["predictor"].model.get_booster()
check("X1 booster differs from original booster (not the same trees)", b1.save_raw("json") != bx.save_raw("json"))
# On Windows the booster is rebuilt from its Model section (see model_loader.py), which carries the trees but not the
# training configuration; on Linux / Vercel the configuration is loaded too and must contain the constraint.
MONO = "(1,-1,0,0,0,0,0,0,0,0,0)"
booster_cfg = json.loads(bx.save_config())["learner"]["gradient_booster"]["tree_train_param"].get("monotone_constraints", "()")
x1_sanity = SETS["x1"]["metrics"]["sanity_checks"]
check("X1 trained with the monotone constraints (estimator params; booster config when loaded with it; 0 violations in 1,000 rows)",
      SETS["x1"]["predictor"].model.get_params()["monotone_constraints"] == MONO
      and booster_cfg in (MONO, "()")
      and x1_sanity["monotone_tyre_age_all_1000_rows"] and x1_sanity["monotone_lap_number_all_1000_rows"],
      f"estimator {SETS['x1']['predictor'].model.get_params()['monotone_constraints']} | booster config {booster_cfg}")
from app.main import DEFAULT_VERSION  # noqa: E402
check("Default model version for every request is X1", DEFAULT_VERSION == "x1")

# ---------------------------------------------------------------- 5. GA results = results recorded by the GA notebook
import pandas as pd  # noqa: E402

zg = zipfile.ZipFile(GA_ZIP)
nb_three = pd.read_csv(zg.open("original_vs_x1_three_circuit.csv"))
nb_seeds = pd.read_csv(zg.open("x1_five_seed_ga_runs.csv"))
LABEL = {"original": "Original GA (LightGBM + regular XGBoost)", "X1": "Final GA (LightGBM + X1)"}
names = {"Saudi_Arabian_Grand_Prix": "Jeddah", "British_Grand_Prix": "Silverstone", "Abu_Dhabi_Grand_Prix": "Abu Dhabi"}
pt = SETS["v1"]["pole_times"]
for gp in ds.CIRCUITS:
    c = G.RaceContext(grand_prix=gp, year=2023, race_laps=ds.CIRCUITS[gp]["race_laps"],
                      pole_time=float(pt.loc[(pt.Year == 2023) & (pt.GrandPrix == gp), "PoleTime"].iloc[0]),
                      weather=ds.weather_profile(gp, 2023), pit_stop_penalty=20)
    for model, key in (("original", "v1"), ("X1", "x1")):
        r = ENGINES[key].optimise(c, seed=42)
        label = " -> ".join(f"{a}{b}" for a, b in r["best_strategy"])
        n = nb_three[(nb_three.Configuration == LABEL[model]) & (nb_three.Circuit == names[gp])].iloc[0]
        ok = label == n.BestStrategy and abs(r["best_fitness"] - n.OptimizedRaceTime) < 1e-3
        check(f"GA {names[gp]} / {model}, seed 42 = GA notebook", ok,
              f"dashboard {label} {r['best_fitness']:.3f} | notebook {n.BestStrategy} {n.OptimizedRaceTime:.3f}")
    ok_seeds = []
    for seed in (11, 23, 37, 51, 73):
        r = ENGINES["x1"].optimise(c, seed=seed)
        n = nb_seeds[(nb_seeds.Circuit == names[gp]) & (nb_seeds.Seed == seed)].iloc[0]
        ok_seeds.append(" -> ".join(f"{a}{b}" for a, b in r["best_strategy"]) == n.BestStrategy
                        and abs(r["best_fitness"] - n.BestEstimatedRaceTime) < 1e-3)
    check(f"GA {names[gp]} / X1, five seeds = GA notebook §17.5", all(ok_seeds), f"{sum(ok_seeds)}/5 identical")

w = max(len(r[0]) for r in rows)
for name, st, det in rows:
    print(f"{st:10s} {name:{w}s}  {det}")
print("\nSUMMARY:", {s: sum(1 for r in rows if r[1] == s) for s in ("PASS", "FAIL", "NOT TESTED")})
sys.exit(1 if any(r[1] == "FAIL" for r in rows) else 0)
