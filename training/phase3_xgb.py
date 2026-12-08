"""Phase 3 — Objective 2 (lap time) improvement under the XGBoost notebook's own protocol.

Pre-registered (fixed before running):
  Data      clean dry race laps, XGBoost notebook filter (§4), target = lap - pole.
  Train     Jeddah + Silverstone 2023–2024.  Validation  Jeddah + Silverstone 2025.  Test  Abu Dhabi 2023–2025 (once).
  Selection transfer score = 0.5 x mean MAE(2 leave-one-circuit-out folds) + 0.5 x mean MAE(4 leave-one-event-out
            folds) on the TRAIN events, preprocessing refit per fold (notebook §8.1).
  Rule      eligible = transfer score <= original + 0.03 s (the notebook's SELECTION_TOL);
            winner = most GA-readiness checks passed (A–D, notebook §12.3 thresholds, model fitted on train,
            judged on validation 2025), then lowest transfer score.
  Final     winner refit on train + validation (like the exported original), evaluated once on Abu Dhabi
            next to the original exported model, the naive pole + median-gap baseline and Linear Regression.
All features are known before the race.
"""

import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "model_packages" / "layan"))
from tyre_pipeline import FP_SETTINGS  # noqa: E402
from app import data_service as ds  # noqa: E402
from app.model_loader import load_lap_time_predictor  # noqa: E402
from f1_laptime_core import build_features, fit_state  # noqa: E402

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
DEV = ["Saudi_Arabian_Grand_Prix", "British_Grand_Prix"]
AD = "Abu_Dhabi_Grand_Prix"


# ------------------------------------------------------------------ data
def practice_pace_gap():
    """Pre-race feature: median practice long-run lap time minus pole (same long-run filter as Objective 1)."""
    rows = []
    for gp in ds.CIRCUITS:
        for y in ds.YEARS:
            d = ds.load_laps()
            d = d[(d["GrandPrix"] == gp) & (d["Year"] == y) & d["Session"].astype(str).str.startswith("FP")]
            d = d[d["LapSec"].notna() & d["PitInTime"].isna() & d["PitOutTime"].isna()
                  & (d["TrackStatus"].astype(str) == "1") & d["Compound"].isin(["SOFT", "MEDIUM", "HARD"])
                  & ~d["Weather_Rainfall"].astype(str).str.lower().eq("true")]
            meds = []
            for _, g in d.groupby(["Session", "Driver", "Stint"]):
                g = g.sort_values("LapNumber")
                g = g[g["LapSec"] < g["LapSec"].median() * FP_SETTINGS["RUN_PCT"]]
                if len(g) >= FP_SETTINGS["MIN_LAPS"]:
                    meds.append(g["LapSec"].iloc[FP_SETTINGS["SKIP_LAPS"]:].median())
            pole, _ = ds.qualifying_reference(gp, y)
            rows.append({"GrandPrix": gp, "Year": y, "FP_PaceGap": float(np.median(meds) - pole) if meds else np.nan,
                         "FP_runs": len(meds)})
    return pd.DataFrame(rows)


laps = pd.concat([ds.clean_race_laps(gp, y) for gp in ds.CIRCUITS for y in ds.YEARS], ignore_index=True)
laps["Delta"] = laps["LapSec"] - laps["PoleTime"]
laps["EventID"] = laps["Year"].astype(str) + "_" + laps["GrandPrix"]
laps["DriverEvent"] = laps["EventID"] + "_" + laps["Driver"].astype(str)
laps["Stint"] = pd.to_numeric(laps["Stint"], errors="coerce").fillna(1)
fpg = practice_pace_gap()
laps = laps.merge(fpg[["GrandPrix", "Year", "FP_PaceGap"]], on=["GrandPrix", "Year"], how="left")
print("Practice pace gap (pre-race):\n", fpg.round(3).to_string(index=False))

train = laps[laps["GrandPrix"].isin(DEV) & (laps["Year"] <= 2024)].copy()
val = laps[laps["GrandPrix"].isin(DEV) & (laps["Year"] == 2025)].copy()
test = laps[laps["GrandPrix"] == AD].copy()
print("train", len(train), "val", len(val), "test", len(test))


# ------------------------------------------------------------------ model wrappers (same preprocessing as original)
class Model:
    def __init__(self, algo="xgb", params=None, monotone=None, drop_weather=(), extra=(), name=""):
        self.algo, self.params, self.monotone = algo, params or {}, monotone or {}
        self.drop_weather, self.extra, self.name = set(drop_weather), list(extra), name

    def _X(self, frame):
        X = build_features(frame, self.state)[self.state["features"]]
        X = X.drop(columns=[c for c in X.columns if c in self.drop_weather])
        for c in self.extra:
            X[c] = frame[c].to_numpy(float)
        return X

    def fit(self, tr):
        self.state = fit_state(tr, scope="dry", team_mode="qgap", target="delta", drop=("lapfrac", "stint_fresh"))
        X = self._X(tr); y = tr["Delta"].to_numpy(float)
        self.cols = list(X.columns)
        mono = [self.monotone.get(c, 0) for c in self.cols]
        if self.algo == "xgb":
            p = dict(objective="reg:squarederror", tree_method="hist", n_estimators=200, max_depth=2, learning_rate=0.03,
                     subsample=0.6, colsample_bytree=1.0, min_child_weight=40, gamma=1, reg_lambda=5, random_state=42, n_jobs=-1)
            p.update(self.params)
            if any(mono):
                p["monotone_constraints"] = "(" + ",".join(map(str, mono)) + ")"
            self.m = XGBRegressor(**p).fit(X, y)
        elif self.algo == "lgbm":
            p = dict(objective="regression", n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                     subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=42, verbose=-1)
            p.update(self.params)
            self.m = lgb.LGBMRegressor(monotone_constraints=mono, **p).fit(X, y)
        else:  # linear regression with one-hot compounds (all inputs numeric already)
            self.m = LinearRegression().fit(X, y)
        return self

    def predict(self, frame):
        return frame["PoleTime"].to_numpy(float) + self.m.predict(self._X(frame))


MONO = {"TyreLife": 1, "LapNumber": -1}
FINGERPRINT = ("Weather_Pressure", "Weather_Humidity", "Weather_WindSpeed")
LESS_REG = {"max_depth": 4, "n_estimators": 600, "min_child_weight": 20, "gamma": 0, "subsample": 0.85}
CANDIDATES = {
    "X0 original configuration": lambda: Model(),
    "X1 + monotone (tyre age up, lap down)": lambda: Model(monotone=MONO),
    "X2 X1 + less regularisation": lambda: Model(params=LESS_REG, monotone=MONO),
    "X3 X2 - pressure/humidity/wind": lambda: Model(params=LESS_REG, monotone=MONO, drop_weather=FINGERPRINT),
    "X4 X3 + practice pace gap": lambda: Model(params=LESS_REG, monotone=MONO, drop_weather=FINGERPRINT, extra=["FP_PaceGap"]),
    "X5 LightGBM, X4 features": lambda: Model("lgbm", monotone=MONO, drop_weather=FINGERPRINT, extra=["FP_PaceGap"]),
    "X6 Linear regression, X4 features": lambda: Model("lr", drop_weather=FINGERPRINT, extra=["FP_PaceGap"]),
}


def mae(m, f): return float(np.abs(m.predict(f) - f["LapSec"].to_numpy(float)).mean())


def transfer_score(fn):
    circ = [mae(fn().fit(train[train["GrandPrix"] != c]), train[train["GrandPrix"] == c]) for c in DEV]
    ev = [mae(fn().fit(train[train["EventID"] != e]), train[train["EventID"] == e]) for e in sorted(train["EventID"].unique())]
    return 0.5 * np.mean(circ) + 0.5 * np.mean(ev), circ, ev


# ------------------------------------------------------------------ readiness checks (notebook §12.3)
def fe_ols(frame):
    f = frame.reset_index(drop=True)
    X = pd.get_dummies(f["DriverEvent"], dtype=float)
    X["LapNumber"], X["TyreLife"] = f["LapNumber"].astype(float), f["TyreLife"].astype(float)
    for c in ("SOFT", "MEDIUM"):
        X["C_" + c] = (f["Compound"] == c).astype(float)
    A, y = X.to_numpy(), f["Delta"].to_numpy(float)
    XtX = np.linalg.pinv(A.T @ A); beta = XtX @ A.T @ y; e = y - A @ beta
    h = np.einsum("ij,jk,ik->i", A, XtX, A)
    se = np.sqrt(np.diag(XtX @ ((A * (e / (1 - h)).reshape(-1, 1) ** 2).T @ A) @ XtX))
    idx = {c: i for i, c in enumerate(X.columns)}
    return {k: (beta[idx[k]], beta[idx[k]] - 1.96 * se[idx[k]], beta[idx[k]] + 1.96 * se[idx[k]]) for k in ("TyreLife", "LapNumber", "C_SOFT", "C_MEDIUM")}


DEV_ALL = pd.concat([train, val])
EFF = fe_ols(DEV_ALL)
REF = DEV_ALL[(DEV_ALL["TyreLife"] >= 1) & (DEV_ALL["TyreLife"] < DEV_ALL["LapNumber"]) & (DEV_ALL["LapNumber"] < DEV_ALL["RaceLaps"])]
REF = REF.sample(n=1000, random_state=42).reset_index(drop=True)
print("Observed (fixed-effects, dev data): tyre {:+.4f} s/lap CI [{:+.4f}, {:+.4f}]; SOFT {:+.3f} [{:+.3f},{:+.3f}]; MEDIUM {:+.3f} [{:+.3f},{:+.3f}]".format(
    *EFF["TyreLife"], *EFF["C_SOFT"], *EFF["C_MEDIUM"]))


def readiness(m):
    naive = val["PoleTime"] + train["Delta"].median()
    A = mae(m, val) < float(np.abs(naive - val["LapSec"]).mean())
    v = val.assign(P=m.predict(val)); obs, prd = [], []
    for _, g in v.groupby(["EventID", "Driver", "Stint", "Compound"]):
        if len(g) >= 8 and g["TyreLife"].nunique() >= 8:
            obs.append(np.polyfit(g["TyreLife"], g["LapSec"], 1)[0]); prd.append(np.polyfit(g["TyreLife"], g["P"], 1)[0])
    obs, prd = np.array(obs), np.array(prd)
    corr = float(np.corrcoef(obs, prd)[0, 1]) if prd.std() > 0 else np.nan
    skill = 1 - np.abs(prd - obs).mean() / np.abs(obs).mean()
    B = bool(np.isfinite(corr) and corr >= 0.30 and skill > 0)
    base = m.predict(REF)
    tyre = float(np.mean(m.predict(REF.assign(TyreLife=REF["TyreLife"] + 1)) - base))
    ratio = tyre / EFF["TyreLife"][0]
    C = bool(tyre * EFF["TyreLife"][0] > 0 and 0.5 <= ratio <= 2.0)
    comp = {c: float(np.mean(m.predict(REF.assign(Compound=c)) - m.predict(REF.assign(Compound="HARD")))) for c in ("SOFT", "MEDIUM")}
    clear = {c: EFF["C_" + c] for c in comp if EFF["C_" + c][1] > 0 or EFF["C_" + c][2] < 0}
    D = bool(max(abs(x) for x in comp.values()) >= 0.10 and all(np.sign(v[0]) == np.sign(comp[c]) for c, v in clear.items()))
    E = all(EFF["C_" + c][1] <= comp[c] <= EFF["C_" + c][2] for c in comp)   # reported only: inside the data's 95% CI
    curve = m.predict(pd.DataFrame([{**REF.iloc[0].to_dict(), "TyreLife": a, "LapNumber": 30, "RaceLaps": 50, "Compound": "MEDIUM",
                                     "FreshTyre": True} for a in range(1, 26)]))
    return {"A": bool(A), "B": B, "C": C, "D": D, "passed": int(A) + int(B) + int(C) + int(D),
            "val_MAE": mae(m, val), "slope_corr": corr, "slope_skill": float(skill), "tyre_resp": tyre, "tyre_ratio": float(ratio),
            "compound": comp, "E_compound_within_data_CI": bool(E), "monotone_age": bool(np.all(np.diff(curve) >= -1e-9))}


# ------------------------------------------------------------------ selection
rows, details = [], {}
for name, fn in CANDIDATES.items():
    ts, circ, ev = transfer_score(fn)
    r = readiness(fn().fit(train))
    details[name] = {"transfer": ts, "circuit_folds": circ, "event_folds": ev, **r}
    rows.append({"model": name, "transfer": ts, "circ(J->S,S->J)": [round(x, 3) for x in circ], "val25": r["val_MAE"],
                 "A": r["A"], "B": r["B"], "C": r["C"], "D": r["D"], "n": r["passed"], "tyre": round(r["tyre_resp"], 4),
                 "S-H": round(r["compound"]["SOFT"], 3), "M-H": round(r["compound"]["MEDIUM"], 3),
                 "inCI": r["E_compound_within_data_CI"], "mono": r["monotone_age"]})
tab = pd.DataFrame(rows).set_index("model")
pd.set_option("display.width", 260)
print("\nSELECTION (train events / 2025 validation; Abu Dhabi untouched):")
print(tab.round(4).to_string())

orig_ts = details["X0 original configuration"]["transfer"]
elig = tab[(tab["transfer"] <= orig_ts + 0.03) & (~tab.index.str.startswith("X6"))]
winner = elig.sort_values(["n", "transfer"], ascending=[False, True]).index[0]
print(f"\nEligible (transfer <= {orig_ts:.4f} + 0.03): {list(elig.index)}\nWINNER (frozen): {winner}")

# ------------------------------------------------------------------ final: Abu Dhabi once
def full(pred, f):
    y = f["LapSec"].to_numpy(float); e = pred - y
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), "Bias": float(e.mean()),
            "by_year_MAE": {int(k): float(v) for k, v in f.assign(ae=np.abs(e)).groupby("Year")["ae"].mean().items()}}


orig, _ = load_lap_time_predictor()
final = {
    "Original exported XGBoost": full(orig.predict_batch(test), test),
    "Naive pole + median gap": full((test["PoleTime"] + DEV_ALL["Delta"].median()).to_numpy(), test),
    "Linear regression (X6, dev 2023–25)": full(CANDIDATES["X6 Linear regression, X4 features"]().fit(DEV_ALL).predict(test), test),
    f"NEW {winner} (dev 2023–25)": full(CANDIDATES[winner]().fit(DEV_ALL).predict(test), test),
}
print("\n=== ABU DHABI 2023–2025 (unseen circuit, evaluated once) ===")
print(pd.DataFrame(final).T.drop(columns="by_year_MAE").astype(float).round(4).to_string())
for k, v in final.items():
    print(f"  {k} by year MAE:", {y: round(x, 3) for y, x in v["by_year_MAE"].items()})

json.dump({"protocol": __doc__, "observed_effects": {k: list(map(float, v)) for k, v in EFF.items()},
           "practice_pace_gap": fpg.to_dict(orient="records"), "selection": details, "winner": winner,
           "abu_dhabi": final}, open(OUT / "phase3_xgb.json", "w"), indent=1, default=float)
