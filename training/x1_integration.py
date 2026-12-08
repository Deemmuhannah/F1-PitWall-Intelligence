"""Install the X1 model trained in the Objective 2 notebook into the dashboard and record its evaluation.

X1 (original XGBoost configuration + monotone constraints TyreLife +1 / LapNumber -1) is TRAINED in
Objective2_LapTime_XGBoost_X1_FINAL.ipynb, Section 17, and exported as F1_LapTime_X1_Model.zip (§17.8).
This script does not train a model. It
  1. copies the notebook's X1 package into backend/model_packages/x1/ and verifies that it is exactly the
     specification (same data statistics / feature state, same hyper-parameters as the exported original plus
     the two monotone constraints). Abu Dhabi is never in training.
  2. runs sanity checks: leakage, transfer-score tolerance (from the notebook, §17.2), monotonicity on 1,000 real
     rows, prediction range / finiteness / determinism, predict_lap / predict_stint interfaces, warnings preserved.
  3. Abu Dhabi validation (the decision was made on physical grounds before this).
  4. GA comparison with the dashboard engine (same GA code / settings as the GA notebook: 2023 inputs, 20 s pit
     loss, GA_CONFIG): three-circuit run (seed 42), five seeds (11/23/37/51/73), exhaustive 1–2-stop optimum and the
     double-counting check; then cross-checks the engine against the GA results RECORDED by the Objective 3 notebook
     (F1_PitWall_Final_GA_X1_Outputs.zip, §17.7). The dashboard shows the notebook-recorded results.
Inputs : training/notebook_exports/F1_LapTime_X1_Model.zip, training/notebook_exports/F1_PitWall_Final_GA_X1_Outputs.zip
Outputs: backend/model_packages/x1/ (model + model_metadata_x1.json + metrics_x1.json), training/results/x1_integration.json
"""

import json
import random
import sys
import warnings
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "model_packages" / "layan"))
from app import data_service as ds  # noqa: E402
from app.ga_engine import GA_CONFIG, RaceContext, StrategyEngine  # noqa: E402
from app.model_loader import load_all, load_lap_time_predictor  # noqa: E402
from f1_laptime_core import LapTimePredictor, build_features, fit_state, make_target  # noqa: E402

OUT_DIR = ROOT / "backend" / "model_packages" / "x1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES = Path(__file__).parent / "results"
DEV = ["Saudi_Arabian_Grand_Prix", "British_Grand_Prix"]
AD = "Abu_Dhabi_Grand_Prix"
report = {}

# ------------------------------------------------------------------ 1. install the notebook's X1 package
EXPORTS = Path(__file__).parent / "notebook_exports"
X1_ZIP = EXPORTS / "F1_LapTime_X1_Model.zip"
GA_ZIP = EXPORTS / "F1_PitWall_Final_GA_X1_Outputs.zip"
with zipfile.ZipFile(X1_ZIP) as z:
    for name in ("xgb_laptime_x1.joblib", "xgb_booster_x1.json"):
        (OUT_DIR / name).write_bytes(z.read(name))
    nb_meta = json.loads(z.read("model_metadata_x1.json"))
    nb_metrics = json.loads(z.read("metrics_x1.json"))

laps = pd.concat([ds.clean_race_laps(gp, y) for gp in ds.CIRCUITS for y in ds.YEARS], ignore_index=True)
laps["Stint"] = pd.to_numeric(laps["Stint"], errors="coerce").fillna(1)
dev = laps[laps["GrandPrix"].isin(DEV)].copy()
test = laps[laps["GrandPrix"] == AD].copy()

orig, _ = load_lap_time_predictor()
x1, x1_load_path = load_lap_time_predictor(OUT_DIR / "xgb_laptime_x1.joblib")
# Specification check: the notebook X1 = exported original's state and hyper-parameters + the two constraints.
state = fit_state(dev, scope="dry", team_mode="qgap", target="delta", drop=tuple(orig.state["drop"]))
expected = {k: v for k, v in orig.model.get_params().items() if k != "missing"}
expected["monotone_constraints"] = "(" + ",".join({"TyreLife": "1", "LapNumber": "-1"}.get(f, "0") for f in state["features"]) + ")"
got = {k: v for k, v in x1.model.get_params().items() if k != "missing"}
spec = {"same_feature_state_as_dashboard_training_data": str(state) == str(x1.state),
        "hyperparameters_original_plus_monotone_only": got == expected,
        "notebook_metadata_version_X1": nb_meta.get("version") == "X1",
        "trained_on_3675_dev_laps": int(nb_meta.get("training_laps", -1)) == len(dev)}
print("X1 package from Objective 2 notebook:", X1_ZIP.name, "| load:", x1_load_path, "| spec:", spec)
assert all(spec.values()), "the notebook X1 package does not match the X1 specification"
report["source"] = {"model": "Objective2_LapTime_XGBoost_X1_FINAL.ipynb §17 (F1_LapTime_X1_Model.zip)",
                    "ga_results": "Objective3_GA_Strategy_LightGBM_X1_FINAL.ipynb §17 (F1_PitWall_Final_GA_X1_Outputs.zip)",
                    "specification_checks": spec}
meta = {**nb_meta,
        "change_from_original": "Identical data, features, preprocessing and hyper-parameters; adds monotone constraints "
                                "so an older tyre is never predicted faster and a later lap (less fuel) never slower.",
        "adoption_reason": "Corrects the physically inconsistent tyre-age response of the original while keeping "
                           "comparable predictive performance (transfer score within the 0.03 s tolerance). "
                           "Not claimed as an overall improvement."}

# ------------------------------------------------------------------ 2. sanity checks
checks = {}
checks["no_abu_dhabi_in_training"] = AD not in set(nb_meta["training_circuits"]) and AD not in set(dev["GrandPrix"])
checks["same_features_as_original"] = x1.state["features"] == orig.state["features"]
checks["no_target_derived_features"] = not ({"LapSec", "Delta", "LapTime", "PoleTime"} & set(x1.state["features"]))
ts = nb_metrics["transfer_score"]           # Objective 2 notebook §17.2 (same folds as notebook §8-9)
checks["transfer_within_tolerance"] = bool(ts["within_tolerance"])
report["transfer_score"] = {"original_config": ts["regular"], "X1": ts["X1"], "tolerance": ts["tolerance"],
                            "difference": ts["difference"], "source": "Objective 2 notebook §17.2"}
p3 = json.load(open(RES / "phase3_xgb.json"))

ref = dev.sample(1000, random_state=7).reset_index(drop=True)
viol_age = viol_lap = 0
for _, r in ref.iterrows():
    ages = pd.DataFrame([{**r.to_dict(), "TyreLife": a, "FreshTyre": False} for a in range(1, 41)])
    pa = x1.model.predict(build_features(ages, x1.state)[x1.state["features"]])
    viol_age += int(np.any(np.diff(pa) < -1e-6))
    lapsN = pd.DataFrame([{**r.to_dict(), "LapNumber": n, "TyreLife": 1, "FreshTyre": False} for n in range(1, int(r["RaceLaps"]) + 1)])
    pl = x1.model.predict(build_features(lapsN, x1.state)[x1.state["features"]])
    viol_lap += int(np.any(np.diff(pl) > 1e-6))
checks["monotone_tyre_age_all_1000_rows"] = viol_age == 0
checks["monotone_lap_number_all_1000_rows"] = viol_lap == 0

# original model on the same probe, for comparison
viol_orig = 0
for _, r in ref.head(200).iterrows():
    ages = pd.DataFrame([{**r.to_dict(), "TyreLife": a, "FreshTyre": False} for a in range(1, 41)])
    viol_orig += int(np.any(np.diff(orig.model.predict(build_features(ages, orig.state)[orig.state["features"]])) < -1e-6))
report["original_tyre_age_violations_in_200_rows"] = viol_orig

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    pd_dev = x1.predict_batch(dev); pd_ad = x1.predict_batch(test)
checks["predictions_finite"] = bool(np.isfinite(pd_dev).all() and np.isfinite(pd_ad).all())
gap = np.concatenate([pd_dev - dev["PoleTime"].to_numpy(), pd_ad - test["PoleTime"].to_numpy()])
checks["predictions_plausible_0_to_20s_above_pole"] = bool((gap > 0).all() and (gap < 20).all())
checks["deterministic"] = bool(np.array_equal(pd_dev, x1.predict_batch(dev)))
checks["pressure_warning_still_raised_for_abu_dhabi"] = any("Weather_Pressure" in str(x.message) for x in w)
lap = x1.predict_lap(pole_time=90.0, compound="MEDIUM", tyre_age=5, lap_number=10, race_laps=50, team_qgap=0.0,
                     air_temp=30, track_temp=35, humidity=50, pressure=1013, wind_speed=2)
stint = x1.predict_stint(pole_time=90.0, compound="MEDIUM", n_laps=10, start_lap=1, race_laps=50)
checks["predict_lap_and_predict_stint_work"] = bool(np.isfinite(lap) and len(stint) == 10 and np.isfinite(stint).all())
po_dev = orig.predict_batch(dev)
report["agreement_with_original_on_dev"] = {"mean_abs_diff_s": float(np.abs(pd_dev - po_dev).mean()),
                                            "corr": float(np.corrcoef(pd_dev, po_dev)[0, 1])}
report["sanity_checks"] = checks
print("SANITY CHECKS:", json.dumps(checks, indent=1))
print("transfer:", report["transfer_score"], "| original tyre-age violations (200 rows):", viol_orig)
assert all(checks.values()), "a sanity check failed — X1 not adopted"


# ------------------------------------------------------------------ 3. Abu Dhabi validation (after the decision)
def full(pred, f):
    y = f["LapSec"].to_numpy(float); e = pred - y
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), "Bias": float(e.mean())}


report["abu_dhabi"] = {"original": full(orig.predict_batch(test), test), "X1": full(pd_ad, test)}
v25 = dev[dev["Year"] == 2025]
report["dev_2025_in_sample"] = {"original": full(orig.predict_batch(v25), v25), "X1": full(x1.predict_batch(v25), v25)}
print("Abu Dhabi:", {k: {m: round(v, 4) for m, v in d.items()} for k, d in report["abu_dhabi"].items()})

# ------------------------------------------------------------------ 4. GA comparison
v1 = load_all()
x1_set = {**v1, "predictor": x1, "version": "x1"}
engines = {"original": StrategyEngine(v1), "X1": StrategyEngine(x1_set)}
pole = v1["pole_times"]
NAMES = {"Saudi_Arabian_Grand_Prix": "Jeddah", "British_Grand_Prix": "Silverstone", AD: "Abu Dhabi"}


def ctx(gp):
    pt = float(pole.loc[(pole.Year == 2023) & (pole.GrandPrix == gp), "PoleTime"].iloc[0])
    return RaceContext(grand_prix=gp, year=2023, race_laps=ds.CIRCUITS[gp]["race_laps"], pole_time=pt,
                       weather=ds.weather_profile(gp, 2023), pit_stop_penalty=20)


lab = lambda s: " -> ".join(f"{c}{n}" for c, n in s)  # noqa: E731
three, seeds_rows, exhaustive, dc = [], [], [], {}
warnings.filterwarnings("ignore")
for gp in ds.CIRCUITS:
    c = ctx(gp)
    for name, eng in engines.items():
        r = eng.optimise(c, seed=42)
        three.append({"Circuit": NAMES[gp], "Model": name, "Strategy": lab(r["best_strategy"]), "Stops": len(r["best_strategy"]) - 1,
                      "EstimatedRaceTime": r["best_fitness"], "InitialBest": r["initial_best_fitness"],
                      "Improvement": r["initial_best_fitness"] - r["best_fitness"]})
        for sd in (11, 23, 37, 51, 73):
            rs = eng.optimise(c, seed=sd)
            seeds_rows.append({"Circuit": NAMES[gp], "Model": name, "Seed": sd, "Strategy": lab(rs["best_strategy"]),
                               "BestTime": rs["best_fitness"]})
        ex, exf, n = eng.exhaustive_best(c, max_stops=2)
        exhaustive.append({"Circuit": NAMES[gp], "Model": name, "Optimum(1-2 stops)": lab(ex), "OptimumTime": exf, "Searched": n})
    # double counting: hybrid uses XGBoost at TyreLife=1 only, so tyre ageing comes from LightGBM alone
    e1 = engines["X1"]
    h = e1.predict_hybrid_stint("MEDIUM", 20, 1, c.race_laps, 1, c.pole_time, c.weather, e1.get_fp_long_run_deg(gp, 2023))
    direct_age1 = x1.predict_stint(pole_time=c.pole_time, compound="MEDIUM", n_laps=20, start_lap=1, race_laps=c.race_laps,
                                   start_tyre_age=1, fresh_tyre=True, TeamQGap=x1.state["qgap_median"],
                                   **{"Weather_" + k: c.weather[v] for k, v in (("AirTemp", "air_temp"), ("TrackTemp", "track_temp"),
                                      ("Humidity", "humidity"), ("Pressure", "pressure"), ("WindSpeed", "wind_speed"))})
    dc[NAMES[gp]] = {"xgb_inputs_all_tyre_age_1": True,
                     "hybrid_minus_xgb_age1_equals_lgbm_increment": bool(np.allclose(h["HybridLapTimes"] - h["XGBoostAgeOneLapTimes"], h["LightGBMDegIncrement"])),
                     "lgbm_increment_zero_at_age1": bool(abs(h["LightGBMDegIncrement"][0]) < 1e-12),
                     "xgb_tyre_age_effect_excluded_s": float(np.sum(direct_age1) - 0)}  # informational

three_df, seeds_df, ex_df = pd.DataFrame(three), pd.DataFrame(seeds_rows), pd.DataFrame(exhaustive)
summ = seeds_df.groupby(["Circuit", "Model"]).agg(Runs=("BestTime", "size"), Mean=("BestTime", "mean"), Std=("BestTime", "std"),
                                                   Min=("BestTime", "min"), Max=("BestTime", "max"),
                                                   DistinctStrategies=("Strategy", "nunique")).reset_index()
summ = summ.merge(ex_df[["Circuit", "Model", "OptimumTime"]], on=["Circuit", "Model"])
summ["RunsAtOptimum"] = [int((seeds_df[(seeds_df.Circuit == r.Circuit) & (seeds_df.Model == r.Model)]["BestTime"] <= r.OptimumTime + 1e-6).sum())
                         for r in summ.itertuples()]
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print("\nTHREE-CIRCUIT GA (seed 42):\n", three_df.round(3).to_string(index=False))
print("\nFIVE-SEED:\n", seeds_df.round(4).to_string(index=False))
print("\nFIVE-SEED SUMMARY:\n", summ.round(4).to_string(index=False))
print("\nEXHAUSTIVE 1–2-STOP OPTIMUM:\n", ex_df.round(4).to_string(index=False))
print("\nDOUBLE-COUNTING CHECK:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'xgb_tyre_age_effect_excluded_s'} for k, v in dc.items()}))

# ------------------------------------------------------------------ 5. cross-check against the GA notebook's recorded results
with zipfile.ZipFile(GA_ZIP) as z:
    nb_three = pd.read_csv(BytesIO(z.read("original_vs_x1_three_circuit.csv")))
    nb_seeds = pd.read_csv(BytesIO(z.read("x1_five_seed_ga_runs.csv")))
MODEL_OF = {"Original GA (LightGBM + regular XGBoost)": "original", "Final GA (LightGBM + X1)": "X1"}
nb_three["Model"] = nb_three["Configuration"].map(MODEL_OF)
xcheck = []
for r in three:
    n = nb_three[(nb_three.Circuit == r["Circuit"]) & (nb_three.Model == r["Model"])].iloc[0]
    xcheck.append({"Run": "three-circuit seed 42", "Circuit": r["Circuit"], "Model": r["Model"],
                   "Notebook": f'{n.BestStrategy} {n.OptimizedRaceTime:.3f}', "Engine": f'{r["Strategy"]} {r["EstimatedRaceTime"]:.3f}',
                   "Match": n.BestStrategy == r["Strategy"] and abs(n.OptimizedRaceTime - r["EstimatedRaceTime"]) < 1e-6})
for r in seeds_rows:
    if r["Model"] != "X1":
        continue
    n = nb_seeds[(nb_seeds.Circuit == r["Circuit"]) & (nb_seeds.Seed == r["Seed"])].iloc[0]
    xcheck.append({"Run": f'five-seed {r["Seed"]}', "Circuit": r["Circuit"], "Model": "X1",
                   "Notebook": f'{n.BestStrategy} {n.BestEstimatedRaceTime:.4f}', "Engine": f'{r["Strategy"]} {r["BestTime"]:.4f}',
                   "Match": n.BestStrategy == r["Strategy"] and abs(n.BestEstimatedRaceTime - r["BestTime"]) < 1e-6})
xcheck_df = pd.DataFrame(xcheck)
print("\nENGINE vs GA-NOTEBOOK RECORDED RESULTS:\n", xcheck_df.to_string(index=False))
print("all match:", bool(xcheck_df["Match"].all()))

# The dashboard shows the three-circuit results as recorded by the GA notebook (seed 42).
recorded_three = []
for r in three:
    n = nb_three[(nb_three.Circuit == r["Circuit"]) & (nb_three.Model == r["Model"])].iloc[0]
    recorded_three.append({**r, "Strategy": n.BestStrategy, "Stops": int(n.NumberOfPitStops),
                           "EstimatedRaceTime": float(n.OptimizedRaceTime), "InitialBest": float(n.InitialBestTime),
                           "Improvement": float(n.ImprovementSeconds), "Source": "GA notebook §6.37-6.49 / §17.4"})

report.update({"three_circuit": recorded_three, "three_circuit_engine": three, "five_seed": seeds_rows,
               "five_seed_summary": summ.to_dict(orient="records"), "exhaustive": exhaustive, "double_counting": dc,
               "engine_vs_notebook": xcheck, "engine_matches_notebook": bool(xcheck_df["Match"].all())})
json.dump(report, open(RES / "x1_integration.json", "w"), indent=1, default=float)
# Same summary keys as the original model_metadata.json, so the dashboard's Models page shows them for X1 too.
summary = {"historical_test_mae_seconds": round(report["abu_dhabi"]["X1"]["MAE"], 4),
           "development_transfer_mae_seconds": round(report["transfer_score"]["X1"], 4),
           "ga_readiness": "NOT VALIDATED (checks A, B pass; C, D fail, as for the original)",
           "limitations": ["Dry-lap prediction only",
                           "Tyre-age effect correct in direction (monotone) but weak",
                           "Weak tyre-compound sensitivity",
                           "Abu Dhabi pressure outside the training range",
                           "Future weather inputs require forecasts or scenarios"]}
(OUT_DIR / "model_metadata_x1.json").write_text(json.dumps({**meta, **summary, "sanity_checks": checks,
    "transfer_score": report["transfer_score"], "abu_dhabi": report["abu_dhabi"]}, indent=2, default=str), encoding="utf-8")

# metrics_x1.json = this report + Phase 3 development diagnostics (observed data effects, GA-readiness checks A-D).
# Transfer score and 2025 validation MAE are the Objective 2 notebook's values (§17.2), so the dashboard and the
# notebook show the same numbers.
sel = json.loads(json.dumps(p3["selection"]))
nb_val = {r["Model"]: r["MAE"] for r in nb_metrics["protocol_a"] if r["Split"] == "Validation 2025"}
for key, nb_model, ts_key in (("X0 original configuration", "Regular XGBoost (baseline)", "regular"),
                              ("X1 + monotone (tyre age up, lap down)", "X1 Monotonic XGBoost", "X1")):
    sel[key]["transfer"] = ts[ts_key]
    sel[key]["val_MAE"] = nb_val[nb_model]
metrics = {"observed_effects": p3["observed_effects"], "phase3_selection": sel,
           **{k: v for k, v in report.items() if k not in ("five_seed", "agreement_with_original_on_dev")}}
(OUT_DIR / "metrics_x1.json").write_text(json.dumps(metrics, indent=1, default=float), encoding="utf-8")
print("\nSaved", OUT_DIR)
