"""Historical data layer (cleaned FastF1 dataset, laps_with_weather, 2023–2025).

Reproduces the data preparation used by the notebooks:
  * GA notebook 3.7   – all 45 laps_with_weather CSVs concatenated into one frame.
  * GA notebook 6.9 / 6.41 / 6.47 – race weather profile = mean of the race
    session's per-lap weather for that Grand Prix and year.
  * XGBoost notebook 4.1–4.3 – pole time, TeamQGap and the clean-race-lap filter
    used for actual-vs-predicted comparisons.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "laps_with_weather"

CIRCUITS = {
    "Saudi_Arabian_Grand_Prix": {"name": "Jeddah", "full": "Jeddah Corniche Circuit",
                                 "country": "Saudi Arabia", "race_laps": 50, "length_km": 6.174,
                                 "role": "Development circuit (XGBoost training)"},
    "British_Grand_Prix": {"name": "Silverstone", "full": "Silverstone Circuit",
                           "country": "United Kingdom", "race_laps": 52, "length_km": 5.891,
                           "role": "Development circuit (XGBoost training)"},
    "Abu_Dhabi_Grand_Prix": {"name": "Abu Dhabi", "full": "Yas Marina Circuit",
                             "country": "United Arab Emirates", "race_laps": 58, "length_km": 5.281,
                             "role": "Held-out circuit (not used to train XGBoost)"},
}
YEARS = [2023, 2024, 2025]
WEATHER_COLS = ["Weather_AirTemp", "Weather_TrackTemp", "Weather_Humidity",
                "Weather_Pressure", "Weather_WindSpeed"]
WEATHER_KEYS = {"Weather_AirTemp": "air_temp", "Weather_TrackTemp": "track_temp",
                "Weather_Humidity": "humidity", "Weather_Pressure": "pressure",
                "Weather_WindSpeed": "wind_speed"}
TEAM_CANON = {"AlphaTauri": "Racing Bulls", "RB": "Racing Bulls",
              "Alfa Romeo": "Kick Sauber", "Haas F1 Team": "Haas"}
WET_GRACE_LAPS = 3  # XGBoost notebook value; used only to exclude wet laps from the dry-only comparison


@lru_cache(maxsize=1)
def load_laps() -> pd.DataFrame:
    files = sorted(DATA_DIR.rglob("*.csv"))
    if len(files) != 45:
        raise RuntimeError(f"Expected 45 laps_with_weather CSV files, found {len(files)} in {DATA_DIR}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["LapSec"] = pd.to_timedelta(df["LapTime"], errors="coerce").dt.total_seconds()
    df["PitIn"] = df["PitInTime"].notna()
    df["PitOut"] = df["PitOutTime"].notna()
    return df


def check_circuit(grand_prix: str, year: int | None = None):
    if grand_prix not in CIRCUITS:
        raise ValueError(f"Unknown circuit '{grand_prix}'. Choose one of {list(CIRCUITS)}.")
    if year is not None and int(year) not in YEARS:
        raise ValueError(f"Year must be one of {YEARS}.")


@lru_cache(maxsize=32)
def weather_profile(grand_prix: str, year: int) -> dict:
    check_circuit(grand_prix, year)
    df = load_laps()
    race = df[(df["GrandPrix"] == grand_prix) & (df["Session"] == "R") & (df["Year"] == year)]
    if race.empty:
        raise ValueError(f"No race laps for {grand_prix} {year}.")
    prof = {WEATHER_KEYS[c]: float(pd.to_numeric(race[c], errors="coerce").mean()) for c in WEATHER_COLS}
    rain = race["Weather_Rainfall"].astype("string").str.strip().str.lower().isin(["true", "1"])
    prof["rainfall_share"] = float(rain.mean())
    return prof


@lru_cache(maxsize=32)
def qualifying_reference(grand_prix: str, year: int):
    """Pole time and per-team qualifying gap (XGBoost notebook 4.2–4.3)."""
    df = load_laps()
    q = df[(df["Session"] == "Q") & (df["GrandPrix"] == grand_prix) & (df["Year"] == year)
           & df["LapSec"].notna()
           & df["IsAccurate"].astype("string").str.lower().eq("true")].copy()
    q["Team"] = q["Team"].replace(TEAM_CANON)
    pole = float(q["LapSec"].min())
    team_gap = (q.groupby("Team")["LapSec"].min() - pole).to_dict()
    return pole, {k: float(v) for k, v in team_gap.items()}


@lru_cache(maxsize=32)
def race_drivers(grand_prix: str, year: int) -> list:
    df = load_laps()
    race = df[(df["GrandPrix"] == grand_prix) & (df["Session"] == "R") & (df["Year"] == year)].copy()
    race["Team"] = race["Team"].replace(TEAM_CANON)
    _, team_gap = qualifying_reference(grand_prix, year)
    out = []
    for drv, g in race.groupby("Driver"):
        team = g["Team"].dropna().iloc[0] if g["Team"].notna().any() else None
        out.append({"driver": drv, "team": team, "laps": int(g["LapNumber"].max()),
                    "team_qgap": team_gap.get(team)})
    return sorted(out, key=lambda d: (d["team_qgap"] if d["team_qgap"] is not None else 99, d["driver"]))


def clean_race_laps(grand_prix: str, year: int) -> pd.DataFrame:
    """Clean dry race laps exactly as the XGBoost notebook's lap filter (4.1)."""
    df = load_laps()
    race = df[(df["Session"] == "R") & (df["GrandPrix"] == grand_prix) & (df["Year"] == year)].copy()
    race["Team"] = race["Team"].replace(TEAM_CANON)
    pole, team_gap = qualifying_reference(grand_prix, year)
    race["PoleTime"] = pole
    race["TeamQGap"] = race["Team"].map(team_gap)
    race["TeamQGap"] = race["TeamQGap"].fillna(race["TeamQGap"].median())
    race["RaceLaps"] = CIRCUITS[grand_prix]["race_laps"]

    rain = race["Weather_Rainfall"].astype("string").str.strip().str.lower().isin(["true", "1", "yes", "y"])
    wet_comp = race["Compound"].astype("string").str.strip().str.upper().isin(["INTERMEDIATE", "WET"]).fillna(False)
    signal = (rain | wet_comp).astype(bool)
    if signal.any():
        start, end = race.loc[signal, "LapNumber"].min(), race.loc[signal, "LapNumber"].max()
        in_window = (race["LapNumber"] >= start) & (race["LapNumber"] <= end + WET_GRACE_LAPS)
        race["WetLap"] = signal | in_window
    else:
        race["WetLap"] = False

    cur = race[race["LapSec"].notna()]
    cur = cur[cur["IsAccurate"].astype("string").str.strip().str.lower().isin(["true", "1"])]
    cur = cur[cur["TrackStatus"].astype("string").str.strip().eq("1")]
    cur = cur[~cur["PitIn"].fillna(False) & ~cur["PitOut"].fillna(False)]
    cur = cur[cur["Compound"].notna() & cur["TyreLife"].notna()]
    cur = cur[~cur["WetLap"]]
    cur = cur.copy()
    cur["Compound"] = cur["Compound"].astype("string").str.strip().str.upper()
    cur = cur[cur["Compound"].isin(["SOFT", "MEDIUM", "HARD"])]
    cur["FreshTyre"] = cur["FreshTyre"].astype("string").str.strip().str.lower().isin(["true", "1"])
    return cur.reset_index(drop=True)


def actual_stints(grand_prix: str, year: int, driver: str) -> list:
    """The strategy the driver actually ran (compound and stint lengths)."""
    df = load_laps()
    d = df[(df["Session"] == "R") & (df["GrandPrix"] == grand_prix) & (df["Year"] == year)
           & (df["Driver"] == driver)].sort_values("LapNumber")
    out = []
    for stint, g in d.groupby("Stint"):
        comp = g["Compound"].dropna()
        out.append({"stint": int(stint), "compound": str(comp.iloc[0]).upper() if len(comp) else "UNKNOWN",
                    "start_lap": int(g["LapNumber"].min()), "end_lap": int(g["LapNumber"].max()),
                    "laps": int(len(g))})
    return out


SPEED_COLS = {"SpeedST": "st", "SpeedFL": "fl", "SpeedI1": "i1", "SpeedI2": "i2"}


def race_speeds(grand_prix: str, year: int, driver: str | None = None) -> list:
    """Speed-trap readings (km/h) per race lap from the FastF1 timing data: speed trap (ST), finish line (FL) and
    the two intermediates (I1, I2). For one driver, or the field median per lap when no driver is given.
    All race laps are included (also pit and safety-car laps); missing readings are None."""
    df = load_laps()
    race = df[(df["Session"] == "R") & (df["GrandPrix"] == grand_prix) & (df["Year"] == year)]
    cols = dict(SPEED_COLS)
    if driver:
        race = race[race["Driver"] == driver]
        cols["Position"] = "pos"                         # the driver's real race position at the end of the lap
    g = race.groupby("LapNumber")[list(cols)].median()
    return [{"lap": int(lap), **{k: nan_to_none(float(r[c])) for c, k in cols.items()}} for lap, r in g.iterrows()]


def nan_to_none(x):
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x
