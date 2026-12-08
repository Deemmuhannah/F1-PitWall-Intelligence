"""Phase 1 audit of the ORIGINAL models: measure the causes of the reported weaknesses.
Nothing is trained or modified here. Abu Dhabi is only used where the original notebooks
already evaluated on it (to explain the published numbers)."""

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "model_packages" / "layan"))
from tyre_pipeline import build_degradation_dataset  # noqa: E402
from app import data_service as ds  # noqa: E402
from app.model_loader import load_lap_time_predictor  # noqa: E402
from f1_laptime_core import build_features  # noqa: E402

OUT = {}
REMAS = ROOT / "backend" / "model_packages" / "remas"
pd.set_option("display.width", 220)

# ====================================================================== LightGBM
print("=" * 30, "OBJECTIVE 1 — LightGBM", "=" * 30)
fp = pd.read_csv(REMAS / "circuit_fp_values.csv")
deg, stints = build_degradation_dataset(ROOT / "backend" / "data", fp)
base = deg[deg["use_for_model"]]
dev = base[base["GrandPrix"] != "Abu_Dhabi_Grand_Prix"]
ad = base[base["GrandPrix"] == "Abu_Dhabi_Grand_Prix"]
gbm = pickle.load(open(REMAS / "model_lightgbm.pkl", "rb"))
cols = list(gbm.feature_name_)

print("\n[1] Training data per race (use_for_model laps):")
print(dev.groupby(["GrandPrix", "Year"]).size().to_string())
print("Stint fit status (dev, non-mixed):", stints[~stints["mixed_race"] & (stints["GrandPrix"] != "Abu_Dhabi_Grand_Prix")]["status"].value_counts().to_dict())

print("\n[2] Label noise floor: a model that knew each stint's TRUE line exactly would still have")
floor_ad = ad["stint_resid"].abs().mean(); floor_dev = dev["stint_resid"].abs().mean()
print(f"    lap MAE = mean |stint_resid| = {floor_dev:.3f} s (dev), {floor_ad:.3f} s (Abu Dhabi)")
pred_ad = gbm.predict(ad[cols])
err = pred_ad - ad["DegDelta"]
print(f"    original LightGBM on Abu Dhabi: MAE {err.abs().mean():.3f}, bias {err.mean():+.3f}")
OUT["lgbm_noise_floor_ad"] = floor_ad

print("\n[3] Where the Abu Dhabi error comes from — bias vs noise:")
print(f"    MAE after removing the mean bias: {(err - err.mean()).abs().mean():.3f} s")
rates = []
for _, g in ad.assign(p=pred_ad).groupby(["Year", "Driver", "Stint"]):
    if len(g) >= 5:
        rates.append((g["Compound"].iloc[0], g["DegRate"].iloc[0], np.polyfit(g["TyreLife"], g["p"], 1)[0]))
r = pd.DataFrame(rates, columns=["Compound", "actual", "pred"])
print("    median degradation rate (s/lap) actual vs predicted:\n", r.groupby("Compound")[["actual", "pred"]].median().round(3).to_string())

print("\n[4] FP_LongRunDeg (the only circuit descriptor) — train range vs Abu Dhabi:")
print(fp.round(3).to_string(index=False))
print(f"    dev range {dev['FP_LongRunDeg'].min():.3f}–{dev['FP_LongRunDeg'].max():.3f}; "
      f"Abu Dhabi laps above dev max: {(ad['FP_LongRunDeg'] > dev['FP_LongRunDeg'].max()).mean():.0%}")
race_deg = stints[(stints["status"] == "ok") & ~stints["mixed_race"]].groupby(["GrandPrix", "Year"])["DegRate"].median()
print("    race median DegRate per event:\n", race_deg.round(3).to_string())

print("\n[5] Feature importance (split count, gain) of the exported LightGBM:")
imp = pd.DataFrame({"feature": cols, "splits": gbm.booster_.feature_importance("split"),
                    "gain": gbm.booster_.feature_importance("gain").round(1)}).sort_values("gain", ascending=False)
print(imp.to_string(index=False))

print("\n[6] Is a tree able to extrapolate FP beyond its training max? Prediction at age 20, MEDIUM:")
probe = pd.DataFrame({"TyreLife": 20, "is_SOFT": 0, "is_MEDIUM": 1, "is_HARD": 0, "FreshTyre": 1,
                      "RaceProgress": 0.5, "Position_start": 9, "FP_LongRunDeg": [0.10, 0.15, 0.181, 0.20, 0.25]})
probe["TyreLife_x_FP"] = probe["TyreLife"] * probe["FP_LongRunDeg"]
print("   ", dict(zip(probe["FP_LongRunDeg"], gbm.predict(probe[cols]).round(3))))

# ====================================================================== XGBoost
print("\n" + "=" * 30, "OBJECTIVE 2 — XGBoost", "=" * 30)
pred, _ = load_lap_time_predictor()
st, model = pred.state, pred.model
frames = [ds.clean_race_laps(gp, y) for gp in ds.CIRCUITS for y in ds.YEARS]
laps = pd.concat(frames, ignore_index=True)
devx = laps[laps["GrandPrix"] != "Abu_Dhabi_Grand_Prix"]
adx = laps[laps["GrandPrix"] == "Abu_Dhabi_Grand_Prix"]

print("\n[7] Exported model hyper-parameters:", {k: v for k, v in model.get_params().items()
      if k in ("n_estimators", "max_depth", "learning_rate", "min_child_weight", "gamma", "reg_lambda", "subsample", "colsample_bytree")})
print("    features:", st["features"])

print("\n[8] Compound encoding check — build_features output on one row per compound:")
demo = adx.head(3).copy(); demo["Compound"] = ["SOFT", "MEDIUM", "HARD"]
print(build_features(demo, st)[[c for c in st["features"] if c.startswith("C_")]].to_string())
print("    dev clean dry laps per compound:", devx["Compound"].value_counts().to_dict())

print("\n[9] Do trees use the compound / tyre-age features at all? (splits in the booster)")
b = model.get_booster()
fscore = b.get_score(importance_type="weight"); gain = b.get_score(importance_type="total_gain")
tot = sum(gain.values())
print(pd.DataFrame({"splits": pd.Series(fscore), "gain_share": (pd.Series(gain) / tot).round(3)})
      .reindex(st["features"]).fillna(0).to_string())

print("\n[10] Controlled compound test (same inputs, compound changed) on 500 dev laps:")
ref = devx.sample(500, random_state=1).reset_index(drop=True)
outs = {c: pred.predict_batch(ref.assign(Compound=c)) for c in ("SOFT", "MEDIUM", "HARD")}
print("    mean |SOFT-HARD| =", round(float(np.abs(outs["SOFT"] - outs["HARD"]).mean()), 4),
      " mean |MEDIUM-HARD| =", round(float(np.abs(outs["MEDIUM"] - outs["HARD"]).mean()), 4))

print("\n[11] Tyre-age response curve (MEDIUM, lap 30 of 50, Jeddah 2023 weather):")
base_row = {"PoleTime": 88.265, "Compound": "MEDIUM", "LapNumber": 30, "RaceLaps": 50, "Stint": 2, "FreshTyre": True}
w = ds.weather_profile("Saudi_Arabian_Grand_Prix", 2023)
fr = pd.DataFrame([{**base_row, "TyreLife": a, "Weather_AirTemp": w["air_temp"], "Weather_TrackTemp": w["track_temp"],
                    "Weather_Humidity": w["humidity"], "Weather_Pressure": w["pressure"], "Weather_WindSpeed": w["wind_speed"]}
                   for a in range(1, 31)])
curve = pred.predict_batch(fr)
print("    lap time by age 1..30:", np.round(curve - curve[0], 3).tolist())
print("    monotone non-decreasing:", bool(np.all(np.diff(curve) >= -1e-9)))

print("\n[12] Weather as a circuit fingerprint — race-lap weather ranges per circuit:")
print(laps.groupby("GrandPrix")[["Weather_Pressure", "Weather_AirTemp", "Weather_TrackTemp", "Weather_Humidity"]]
      .agg(["min", "max"]).round(1).to_string())

print("\n[13] Abu Dhabi error decomposition (original XGBoost):")
p_ad = pred.predict_batch(adx)
e = p_ad - adx["LapSec"].to_numpy()
y = adx["LapSec"].to_numpy()
r2 = 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)
print(f"    MAE {np.abs(e).mean():.3f}  RMSE {np.sqrt((e ** 2).mean()):.3f}  R2 {r2:.3f}  bias {e.mean():+.3f}")
adx2 = adx.assign(err=e)
ev = adx2.groupby("Year")["err"].agg(["mean", lambda x: np.abs(x).mean()]).round(3)
ev.columns = ["bias", "MAE"]
print("    per year:\n", ev.to_string())
within = adx2.groupby(["Year", "Driver"])["LapSec"].transform(lambda s: s - s.median())
print(f"    lap-to-lap spread inside each driver's race (median |dev|): {within.abs().median():.3f} s")
# R2 of a per-event-correct oracle
oracle = adx2.groupby("Year")["LapSec"].transform("mean")
print(f"    R2 of 'knows each race's average lap exactly' oracle: {1 - np.sum((y - oracle) ** 2) / np.sum((y - y.mean()) ** 2):.3f}")

(Path(__file__).parent / "audit_phase1_numbers.json").write_text(json.dumps(OUT, default=float, indent=1))
