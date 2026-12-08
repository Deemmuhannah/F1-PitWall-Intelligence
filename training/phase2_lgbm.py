"""Phase 2 — Objective 1 (tyre degradation) improvement under the project's protocol.

Protocol (fixed BEFORE looking at any result):
  * Labels: the unchanged Objective 1 recipe (tyre_pipeline.py = notebook functions, PACE_CORR 0.0613).
  * Development data: Jeddah 2023/24/25 + Silverstone 2023 (the same 4 races as the original notebook;
    Silverstone 2024/25 excluded as mixed wet/dry, as originally).
  * Selection: leave-one-race-out (LORO) on those 4 races. Hyper-parameters are the original BEST params,
    NOT re-tuned. Rule: lowest LORO lap MAE; candidates within 0.010 s are a tie -> lowest LORO stint-rate MAE.
  * Abu Dhabi (2023–2025) is evaluated ONCE after the choice is frozen, for: the original exported model,
    the original Linear Regression baseline (refit, must reproduce 0.557), the mean baseline and the winner.
  * Features must be known before the race (practice sessions, tyre state, race schedule, start position).
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from tyre_pipeline import PACE_CORR, build_degradation_dataset, fp_long_run_slopes  # noqa: E402

DATA = ROOT / "backend" / "data"
REMAS = ROOT / "backend" / "model_packages" / "remas"
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
AD = "Abu_Dhabi_Grand_Prix"

# ------------------------------------------------------------------ data
fp_values = pd.read_csv(REMAS / "circuit_fp_values.csv")
d, stints = build_degradation_dataset(DATA, fp_values)

# Per-compound practice long-run degradation (pre-race), same function/settings as FP_LongRunDeg.
runs = fp_long_run_slopes(str(DATA), ["Saudi_Arabian_Grand_Prix", "British_Grand_Prix", AD], PACE_CORR)
chk = runs.groupby(["GrandPrix", "Year"])["slope"].median().rename("re").reset_index().merge(fp_values, on=["GrandPrix", "Year"])
assert np.allclose(chk["re"], chk["FP_LongRunDeg"], atol=1e-9), "FP_LongRunDeg not reproduced"
fpc = runs.groupby(["GrandPrix", "Year", "Compound"])["slope"].agg(FP_CompDeg="median", FP_CompRuns="size").reset_index()
d = d.merge(fpc, on=["GrandPrix", "Year", "Compound"], how="left")
d["FP_CompDeg_missing"] = d["FP_CompDeg"].isna().astype(int)
d["FP_CompDeg"] = d["FP_CompDeg"].fillna(d["FP_LongRunDeg"])          # no long run on that compound -> circuit value
d["TyreLife_x_FPC"] = d["TyreLife"] * d["FP_CompDeg"]
d["race_id"] = d["GrandPrix"].str.replace("_Grand_Prix", "") + "_" + d["Year"].astype(str)

base = d[d["use_for_model"]].copy()
dev = base[base["GrandPrix"] != AD].copy()
test = base[base["GrandPrix"] == AD].copy()
RACES = sorted(dev["race_id"].unique())
assert RACES == ["British_2023", "Saudi_Arabian_2023", "Saudi_Arabian_2024", "Saudi_Arabian_2025"], RACES
print("dev laps:", len(dev), dict(dev.groupby("race_id").size()), "| Abu Dhabi laps:", len(test))

# ------------------------------------------------------------------ models
P = {"num_leaves": 8, "min_data_in_leaf": 80, "n_estimators": 400, "learning_rate": 0.03, "lambda_l2": 1.0}
V1 = ["TyreLife", "is_SOFT", "is_MEDIUM", "is_HARD", "FP_LongRunDeg", "TyreLife_x_FP", "FreshTyre", "RaceProgress", "Position_start"]
LR_COLS = ["TyreLife_x_SOFT", "TyreLife_x_MEDIUM", "TyreLife_x_HARD", "TyreLife_x_FP"]
MONO = {"TyreLife", "FP_LongRunDeg", "TyreLife_x_FP", "FP_CompDeg", "TyreLife_x_FPC"}


def gbm(cols, mono=MONO, **kw):
    p = dict(objective="regression", n_estimators=P["n_estimators"], learning_rate=P["learning_rate"],
             num_leaves=P["num_leaves"], min_child_samples=P["min_data_in_leaf"], reg_lambda=P["lambda_l2"],
             subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
             monotone_constraints=[1 if c in mono else 0 for c in cols], random_state=42, verbose=-1)
    p.update(kw)
    return lgb.LGBMRegressor(**p)


def lr_model(cols):
    pre = ColumnTransformer([("num", StandardScaler(), cols), ("cat", OneHotEncoder(handle_unknown="ignore"), ["Compound"])])
    return Pipeline([("pre", pre), ("lr", LinearRegression())])


class Level:                       # original formulation
    def __init__(s, cols, mono=MONO, **kw): s.cols, s.mono, s.kw = cols, mono, kw
    def fit(s, tr): s.m = gbm(s.cols, s.mono, **s.kw).fit(tr[s.cols], tr["DegDelta"]); return s
    def predict(s, te): return s.m.predict(te[s.cols])


class LR:                          # original "LR physics + FP" baseline
    def __init__(s, cols=LR_COLS): s.cols = cols
    def fit(s, tr): s.m = lr_model(s.cols).fit(tr[s.cols + ["Compound"]], tr["DegDelta"]); return s
    def predict(s, te): return s.m.predict(te[s.cols + ["Compound"]])


class LRplusGBM:                   # LR physics baseline (extrapolates) + LightGBM on its residual (non-linear part)
    def __init__(s, lr_cols, cols, mono=frozenset()): s.lr_cols, s.cols, s.mono = lr_cols, cols, mono
    def fit(s, tr):
        s.lr = LR(s.lr_cols).fit(tr)
        s.m = gbm(s.cols, s.mono).fit(tr[s.cols], tr["DegDelta"] - s.lr.predict(tr)); return s
    def predict(s, te): return s.lr.predict(te) + s.m.predict(te[s.cols])


class Rate:                        # predict s/lap, multiply by tyre age
    def __init__(s, cols, mono=frozenset({"FP_LongRunDeg", "FP_CompDeg"})): s.cols, s.mono = cols, mono
    def fit(s, tr):
        s.m = gbm(s.cols, s.mono).fit(tr[s.cols], tr["DegDelta"] / tr["TyreLife"], sample_weight=tr["TyreLife"] ** 2); return s
    def predict(s, te): return s.m.predict(te[s.cols]) * te["TyreLife"].to_numpy()


NOPOS = [c for c in V1 if c != "Position_start"]
V1C = V1 + ["FP_CompDeg", "TyreLife_x_FPC"]
LRC = LR_COLS + ["TyreLife_x_FPC"]
CANDIDATES = {
    "A  original recipe (refit)": lambda: Level(V1),
    "B  original - Position_start": lambda: Level(NOPOS),
    "C  LR physics + FP (original baseline)": lambda: LR(),
    "D  LR physics + FP, + LightGBM residual": lambda: LRplusGBM(LR_COLS, V1),
    "E  LightGBM linear_tree": lambda: Level(V1, mono=frozenset(), linear_tree=True),
    "F  original + per-compound FP": lambda: Level(V1C),
    "G  LR(+per-compound FP) + LightGBM residual": lambda: LRplusGBM(LRC, V1C),
    "H  rate model + per-compound FP": lambda: Rate(["TyreLife", "is_SOFT", "is_MEDIUM", "is_HARD", "FP_LongRunDeg",
                                                     "FP_CompDeg", "FreshTyre", "RaceProgress", "Position_start"]),
}


def metrics(pred, te):
    y = te["DegDelta"].to_numpy(); e = pred - y
    rows = []
    for _, g in te.assign(p=pred).groupby(["race_id", "Driver", "Stint"]):
        if len(g) >= 5:
            rows.append((g["Compound"].iloc[0], g["DegRate"].iloc[0], np.polyfit(g["TyreLife"], g["p"], 1)[0]))
    s = pd.DataFrame(rows, columns=["Compound", "actual", "pred"])
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), "Bias": float(e.mean()),
            "RateMAE": float(np.abs(s["pred"] - s["actual"]).mean()), "stints": int(len(s)),
            "rates": {c: [round(float(r.actual), 3), round(float(r.pred), 3)] for c, r in s.groupby("Compound")[["actual", "pred"]].median().iterrows()}}


# ------------------------------------------------------------------ LORO selection (dev only)
loro = {}
for name, fn in CANDIDATES.items():
    oof = pd.Series(np.nan, index=dev.index)
    for race in RACES:
        tr, va = dev[dev["race_id"] != race], dev[dev["race_id"] == race]
        oof.loc[va.index] = fn().fit(tr).predict(va)
    loro[name] = metrics(oof.to_numpy(), dev)
tab = pd.DataFrame(loro).T[["MAE", "RMSE", "R2", "Bias", "RateMAE"]].astype(float)
print("\nLORO on development races (selection data):")
print(tab.round(4).to_string())

best_mae = tab["MAE"].min()
tied = tab[tab["MAE"] <= best_mae + 0.010]
winner = tied["RateMAE"].idxmin()
print(f"\nSelection rule -> tied within 0.010 s of {best_mae:.4f}: {list(tied.index)}\nWINNER (frozen): {winner}")

# ------------------------------------------------------------------ Abu Dhabi — evaluated once
orig = pickle.load(open(REMAS / "model_lightgbm.pkl", "rb"))
final = {"Original exported LightGBM": metrics(orig.predict(test[V1]), test),
         "Original LR baseline (refit)": metrics(CANDIDATES["C  LR physics + FP (original baseline)"]().fit(dev).predict(test), test),
         "Mean baseline": metrics(np.full(len(test), dev["DegDelta"].mean()), test),
         f"NEW: {winner}": metrics(CANDIDATES[winner]().fit(dev).predict(test), test)}
ft = pd.DataFrame(final).T
print("\n=== ABU DHABI 2023–2025 (unseen circuit, evaluated once) ===")
print(ft[["MAE", "RMSE", "R2", "Bias", "RateMAE"]].astype(float).round(4).to_string())
print("\nMedian stint degradation rate per compound [actual, predicted] (s/lap):")
for k, v in final.items():
    print(f"  {k}: {v['rates']}")

json.dump({"protocol": __doc__, "loro": loro, "winner": winner, "abu_dhabi": final},
          open(OUT / "phase2_lgbm.json", "w"), indent=1, default=float)
