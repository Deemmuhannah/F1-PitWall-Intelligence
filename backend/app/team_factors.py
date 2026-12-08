"""Team- and driver-specific strategy inputs, estimated from the historical FastF1 data.

The three models are NOT retrained or changed. These factors only change the *inputs* the existing hybrid
evaluator / GA already accept, so the team-neutral path (no driver selected) stays identical to the notebooks:

  pace       X1 `TeamQGap` input  = the driver's own qualifying gap to pole at this event (pre-race information).
  grid       LightGBM `Position_start` = the driver's qualifying position at this event (pre-race; grid
             penalties are not in the data).
  tyre wear  extra seconds per lap of tyre age vs the field, added to LightGBM's within-stint increment.
             Estimated from the team's / driver's real stints in the OTHER races of the dataset (never the race
             being simulated, so there is no hindsight), relative to the field median for the same race and
             compound, and shrunk towards 0 when there are few stints.
  pit loss   the circuit's measured pit-stop loss (other seasons at this circuit) + the team's measured offset
             vs the field (other races), shrunk towards 0. Same method as training/pit_loss.py.

Everything is cached: the data are static.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import data_service as ds

FUEL_EFFECT = 0.0613          # s/lap fuel burn-off used by Objective 1 (objective1_config.json)
MIN_STINT_LAPS = 8            # clean laps needed to fit a stint wear slope
K_STINTS = 8                  # shrinkage strength for wear (pseudo-stints at the field average)
K_STOPS = 6                   # shrinkage strength for pit loss (pseudo-stops at the field average)
WEAR_CLIP = 0.05              # |extra wear| cap, s per lap of tyre age
MIXED_RACES = {("British_Grand_Prix", 2024), ("British_Grand_Prix", 2025)}   # rain-affected (Objective 1 settings)


# ------------------------------------------------------------------ tyre wear from real stints
@lru_cache(maxsize=1)
def stint_slopes() -> pd.DataFrame:
    rows = []
    for gp in ds.CIRCUITS:
        for year in ds.YEARS:
            laps = ds.clean_race_laps(gp, year)
            for (drv, stint), g in laps.groupby(["Driver", "Stint"]):
                if len(g) < MIN_STINT_LAPS:
                    continue
                x = g["TyreLife"].astype(float).to_numpy()
                t = g["LapSec"].to_numpy() + FUEL_EFFECT * (g["LapNumber"].to_numpy() - 1)   # fuel-corrected
                keep = t < np.median(t) + 2.0                                                  # drop traffic laps
                if keep.sum() < MIN_STINT_LAPS or np.ptp(x[keep]) < 6:
                    continue
                slope = float(np.polyfit(x[keep], t[keep], 1)[0])
                rows.append({"gp": gp, "year": year, "driver": drv, "team": str(g["Team"].iloc[0]),
                             "compound": str(g["Compound"].iloc[0]), "laps": int(keep.sum()),
                             "slope": float(np.clip(slope, -0.2, 0.5))})
    df = pd.DataFrame(rows)
    df["field"] = df.groupby(["gp", "year", "compound"])["slope"].transform("median")
    df["resid"] = df["slope"] - df["field"]
    return df


def wear_delta(gp: str, year: int, team: str, driver: str | None) -> dict:
    df = stint_slopes()
    other = df[~((df["gp"] == gp) & (df["year"] == year))]           # never the race being simulated
    t = other[other["team"] == team]
    n_t = len(t)
    d_team = float(t["resid"].mean()) * n_t / (n_t + K_STINTS) if n_t else 0.0
    d = d_team
    n_d = 0
    if driver:
        dr = other[other["driver"] == driver]
        n_d = len(dr)
        if n_d:
            d = d_team + (float(dr["resid"].mean()) - d_team) * n_d / (n_d + K_STINTS)
    return {"value": float(np.clip(d, -WEAR_CLIP, WEAR_CLIP)), "team_value": float(np.clip(d_team, -WEAR_CLIP, WEAR_CLIP)),
            "team_stints": n_t, "driver_stints": n_d,
            "races": int(other.loc[other["team"] == team, ["gp", "year"]].drop_duplicates().shape[0])}


# ------------------------------------------------------------------ pit loss from real stops
@lru_cache(maxsize=1)
def pit_stops() -> pd.DataFrame:
    df = ds.load_laps()
    race = df[df["Session"] == "R"].copy()
    race["TrackStatus"] = race["TrackStatus"].astype(str).str.strip()
    race["Team"] = race["Team"].replace(ds.TEAM_CANON)
    rows = []
    for (gp, yr, drv), g in race.groupby(["GrandPrix", "Year", "Driver"]):
        if (gp, yr) in MIXED_RACES:
            continue
        g = g.sort_values("LapNumber").set_index("LapNumber")
        clean = g[(g["TrackStatus"] == "1") & ~g["PitIn"] & ~g["PitOut"] & g["LapSec"].notna() & (g.index > 1)]
        for lap in g.index[g["PitIn"]]:
            if lap <= 1 or lap + 1 not in g.index or not g.loc[lap + 1, "PitOut"]:
                continue
            inl, outl = g.loc[lap], g.loc[lap + 1]
            if inl["TrackStatus"] != "1" or outl["TrackStatus"] != "1":
                continue
            if not (np.isfinite(inl["LapSec"]) and np.isfinite(outl["LapSec"])):
                continue
            ref = clean[(clean.index >= lap - 5) & (clean.index <= lap + 6)]["LapSec"]
            if len(ref) < 4:
                continue
            loss = float(inl["LapSec"] + outl["LapSec"] - 2 * ref.median())
            if 10 < loss < 40:                                           # drop penalties / failures
                rows.append({"gp": gp, "year": int(yr), "driver": drv, "team": str(inl["Team"]), "loss": loss})
    p = pd.DataFrame(rows)
    p["race_median"] = p.groupby(["gp", "year"])["loss"].transform("median")
    p["resid"] = p["loss"] - p["race_median"]
    return p


def pit_loss(gp: str, year: int, team: str) -> dict:
    p = pit_stops()
    same_circuit = p[(p["gp"] == gp) & (p["year"] != year)]
    base = float(same_circuit["loss"].median()) if len(same_circuit) else float(p[p["gp"] == gp]["loss"].median())
    other = p[~((p["gp"] == gp) & (p["year"] == year)) & (p["team"] == team)]
    n = len(other)
    offset = float(other["resid"].median()) * n / (n + K_STOPS) if n else 0.0
    return {"value": base + offset, "circuit": base, "team_offset": offset, "team_stops": n,
            "circuit_stops": int(len(same_circuit))}


# ------------------------------------------------------------------ qualifying (pre-race) pace and grid
@lru_cache(maxsize=32)
def qualifying(gp: str, year: int) -> dict:
    df = ds.load_laps()
    q = df[(df["Session"] == "Q") & (df["GrandPrix"] == gp) & (df["Year"] == year) & df["LapSec"].notna()
           & df["IsAccurate"].astype("string").str.lower().eq("true")]
    best = q.groupby("Driver")["LapSec"].min().sort_values()
    pole = float(best.iloc[0])
    return {d: {"gap": float(t - pole), "position": i + 1} for i, (d, t) in enumerate(best.items())}


# ------------------------------------------------------------------ all factors for one driver
def factors(gp: str, year: int, driver: str) -> dict:
    drivers = {d["driver"]: d for d in ds.race_drivers(gp, year)}
    if driver not in drivers:
        raise ValueError(f"Driver {driver} did not start {gp} {year}.")
    team = drivers[driver]["team"]
    q = qualifying(gp, year).get(driver)
    qgap = q["gap"] if q else drivers[driver]["team_qgap"]
    grid = float(q["position"]) if q else 10.0
    w = wear_delta(gp, year, team, driver)
    pl = pit_loss(gp, year, team)
    return {
        "driver": driver, "team": team,
        "qgap": qgap, "qgap_source": f"{driver}'s best qualifying lap minus pole, {year} (pre-race)" if q else "team qualifying gap (driver has no timed lap)",
        "grid": grid, "grid_source": f"qualifying position P{int(grid)} (grid penalties not in the data)" if q else "no qualifying time: P10",
        "wear_delta": w["value"], "wear_team": w["team_value"], "wear_stints": w["team_stints"], "wear_driver_stints": w["driver_stints"], "wear_races": w["races"],
        "wear_source": f"{w['team_stints']} {team} stints ({w['driver_stints']} by {driver}) in {w['races']} other races; vs field median, shrunk",
        "pit_loss": pl["value"], "pit_circuit": pl["circuit"], "pit_team_offset": pl["team_offset"], "pit_team_stops": pl["team_stops"],
        "pit_source": f"circuit median {pl['circuit']:.1f} s ({pl['circuit_stops']} stops, other seasons) "
                      f"{pl['team_offset']:+.2f} s {team} offset ({pl['team_stops']} stops, other races), shrunk",
        "note": "Inputs estimated from historical data; the models themselves are unchanged.",
    }
