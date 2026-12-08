"""Objective 1 data pipeline — copied verbatim from
Objective1_Tyre_Degradation_Complete_last_.ipynb (Notebook 01/02 "Shared functions",
re-declared unchanged in Notebook 04). Only the data path handling differs.
"""

import glob
import os

import numpy as np
import pandas as pd

SETTINGS = {
    "DRY": ["SOFT", "MEDIUM", "HARD"],
    "MIXED_RACES": [["British_Grand_Prix", 2024], ["British_Grand_Prix", 2025]],
    "RACE_START_LAPS": 2,
    "RESTART_GREEN_LAPS": 2,
    "SC_VSC_CODES": "467",
    "OUTLIER_PCT": 1.04,
    "MIN_STINT_LAPS": 8,
    "MAX_EXTRAPOLATION": 8,
    "SLOPE_RANGE": [-0.10, 0.50],
    "MAX_RESID": 1.0,
}
FP_SETTINGS = {"MIN_LAPS": 7, "RUN_PCT": 1.03, "SKIP_LAPS": 2, "SLOPE_RANGE": [-0.1, 0.5]}
STINT_KEY = ["Year", "GrandPrix", "Driver", "Stint"]
PACE_CORR = 0.06131389293452161  # objective1_config.json FUEL_EFFECT (estimated on development races)
RACE_LAPS = {"Saudi_Arabian_Grand_Prix": 50, "British_Grand_Prix": 52, "Abu_Dhabi_Grand_Prix": 58}


def load_race_laps(data_dir, gps):
    files = [f for f in sorted(glob.glob(os.path.join(data_dir, "laps_with_weather", "*", "*", "R_laps.csv")))
             if os.path.basename(os.path.dirname(f)) in gps]
    assert files, f"No race files for {gps} under {data_dir}"
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def add_sequence_features(raw, s=SETTINGS):
    raw = raw.copy()
    raw["LapTime_s"] = pd.to_timedelta(raw["LapTime"]).dt.total_seconds()
    raw["TrackStatus"] = raw["TrackStatus"].astype(str)
    mixed = {tuple(x) for x in s["MIXED_RACES"]}
    raw["mixed_race"] = [(gp, yr) in mixed for gp, yr in zip(raw["GrandPrix"], raw["Year"])]
    n_comp = raw.dropna(subset=["Compound"]).groupby(STINT_KEY)["Compound"].nunique()
    assert (n_comp == 1).all(), f"{(n_comp > 1).sum()} stints have more than one compound"
    raw = raw.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)
    g = raw.groupby(["Year", "GrandPrix", "Driver"])
    raw["prev_status_1"] = g["TrackStatus"].shift(1)
    raw["prev_status_2"] = g["TrackStatus"].shift(2)
    codes = set(s["SC_VSC_CODES"])
    is_sc = lambda v: isinstance(v, str) and bool(set(v) & codes)  # noqa: E731
    raw["laps_after_sc"] = np.select([raw["prev_status_1"].apply(is_sc), raw["prev_status_2"].apply(is_sc)], [1, 2], 0)
    raw["Position_start"] = g["Position"].shift(1)
    raw["prev_LapNumber"] = g["LapNumber"].shift(1)
    raw.loc[raw["prev_LapNumber"] != raw["LapNumber"] - 1, "Position_start"] = np.nan
    raw["stint_start_lap"] = raw.groupby(STINT_KEY)["LapNumber"].transform("min")
    raw["laps_since_stint_start"] = raw["LapNumber"] - raw["stint_start_lap"]
    return raw


def clean_laps(raw, s=SETTINGS, skip=()):
    rules = {
        "has_laptime":     raw["LapTime_s"].notna(),
        "not_pit_in":      raw["PitInTime"].isna(),
        "not_pit_out":     raw["PitOutTime"].isna(),
        "not_race_start":  raw["LapNumber"] > s["RACE_START_LAPS"],
        "green_flag_only": raw["TrackStatus"] == "1",
        "not_sc_restart":  ~raw["laps_after_sc"].between(1, s["RESTART_GREEN_LAPS"]),
        "fastf1_accurate": raw["IsAccurate"] == True,  # noqa: E712
        "dry_compound":    raw["Compound"].isin(s["DRY"]),
        "no_rain":         raw["Weather_Rainfall"] == False,  # noqa: E712
        "known_start_pos": raw["Position_start"].notna(),
    }
    keep, report = pd.Series(True, index=raw.index), []
    for name, cond in rules.items():
        if name in skip:
            continue
        before = keep.sum(); keep &= cond
        report.append((name, int(before - keep.sum()), int(keep.sum())))
    laps = raw[keep].copy()
    med = laps.groupby(["Year", "GrandPrix", "Driver"])["LapTime_s"].transform("median")
    before = len(laps)
    laps = laps[laps["LapTime_s"] < med * s["OUTLIER_PCT"]].copy()
    report.append(("not_outlier_104pct", before - len(laps), len(laps)))
    return laps, pd.DataFrame(report, columns=["rule", "removed", "remaining"])


def fit_stint(g, s=SETTINGS):
    out = {"baseline": np.nan, "DegRate": np.nan, "n_fit": len(g), "tl_start": g["TyreLife"].min(), "status": "ok"}
    if len(g) < s["MIN_STINT_LAPS"]:
        out["status"] = "too_short"; return pd.Series(out)
    if out["tl_start"] > s["MAX_EXTRAPOLATION"]:
        out["status"] = "too_much_extrapolation"; return pd.Series(out)
    x, y = g["TyreLife"].values, g["FuelCorrected_s"].values
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    mad = np.median(np.abs(resid - np.median(resid))) + 1e-9
    ok = np.abs(resid) <= 3 * 1.4826 * mad
    if ok.sum() >= s["MIN_STINT_LAPS"]:
        b, a = np.polyfit(x[ok], y[ok], 1)
    if not (s["SLOPE_RANGE"][0] <= b <= s["SLOPE_RANGE"][1]):
        out.update(DegRate=b, status="implausible_slope"); return pd.Series(out)
    out.update(baseline=a, DegRate=b, n_fit=int(ok.sum()))
    return pd.Series(out)


def build_target(clean, correction, s=SETTINGS):
    d = clean.copy()
    add = correction * d["LapNumber"] if np.isscalar(correction) else correction(d)
    d["FuelCorrected_s"] = d["LapTime_s"] + add
    d = d.sort_values(STINT_KEY + ["LapNumber"])
    st = d.groupby(STINT_KEY).apply(fit_stint, include_groups=False).reset_index()
    st = st.merge(d[STINT_KEY + ["Compound", "mixed_race"]].drop_duplicates(STINT_KEY), on=STINT_KEY)
    d = d.merge(st[STINT_KEY + ["baseline", "DegRate", "status"]], on=STINT_KEY, how="left")
    d["DegDelta"] = d["FuelCorrected_s"] - d["baseline"]
    d["stint_resid"] = d["FuelCorrected_s"] - (d["baseline"] + d["DegRate"] * d["TyreLife"])
    d["valid_lap"] = d["baseline"].notna() & (d["stint_resid"].abs() <= s["MAX_RESID"])
    d["use_for_model"] = d["valid_lap"] & ~d["mixed_race"]
    return d, st


def fp_long_run_slopes(data_dir, gps, fuel, fs=FP_SETTINGS):
    """Notebook 02 cell 33, verbatim: practice long-run degradation slopes (sessions before the race)."""
    rows = []
    files = [f for f in sorted(glob.glob(os.path.join(data_dir, "laps_with_weather", "*", "*", "FP*_laps.csv")))
             if os.path.basename(os.path.dirname(f)) in gps]
    assert files, f"No practice files for {gps}"
    for f in files:
        d = pd.read_csv(f)
        d["LT"] = pd.to_timedelta(d["LapTime"]).dt.total_seconds()
        d = d[d["LT"].notna() & d["PitInTime"].isna() & d["PitOutTime"].isna()
              & (d["TrackStatus"].astype(str) == "1") & d["Compound"].isin(["SOFT", "MEDIUM", "HARD"])
              & ~d["Weather_Rainfall"].astype(bool)]
        for (drv, st), g in d.groupby(["Driver", "Stint"]):
            g = g.sort_values("LapNumber")
            g = g[g["LT"] < g["LT"].median() * fs["RUN_PCT"]]
            if len(g) < fs["MIN_LAPS"]:
                continue
            g = g.iloc[fs["SKIP_LAPS"]:]
            fc = g["LT"] + fuel * np.arange(len(g))
            slope = np.polyfit(g["TyreLife"], fc, 1)[0]
            if fs["SLOPE_RANGE"][0] <= slope <= fs["SLOPE_RANGE"][1]:
                rows.append({"GrandPrix": g["GrandPrix"].iloc[0], "Year": g["Year"].iloc[0],
                             "Session": g["Session"].iloc[0], "Driver": drv, "Compound": g["Compound"].iloc[0],
                             "laps": len(g), "slope": slope})
    return pd.DataFrame(rows)


def prepare(d):
    d = d.copy()
    for c in ["SOFT", "MEDIUM", "HARD"]:
        d[f"is_{c}"] = (d["Compound"] == c).astype(int)
        d[f"TyreLife_x_{c}"] = d["TyreLife"] * d[f"is_{c}"]
    d["TyreLife_x_FP"] = d["TyreLife"] * d["FP_LongRunDeg"]
    return d


def build_degradation_dataset(data_dir, fp_values):
    """All three circuits, labelled with the frozen Objective 1 recipe."""
    raw = add_sequence_features(load_race_laps(data_dir, list(RACE_LAPS)))
    laps, _ = clean_laps(raw)
    laps, stints = build_target(laps, PACE_CORR)
    d = laps.merge(fp_values[["GrandPrix", "Year", "FP_LongRunDeg"]], on=["GrandPrix", "Year"], how="left")
    d["RaceProgress"] = d["LapNumber"] / d["GrandPrix"].map(RACE_LAPS)
    d["FreshTyre"] = d["FreshTyre"].astype(int)
    return prepare(d), stints
