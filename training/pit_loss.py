"""Measure the net race-time loss of a pit stop per circuit from the race laps.

pit loss = (in-lap time + out-lap time) - 2 x the driver's reference pace,
reference pace = median of that driver's clean green-flag laps within +-5 laps of the stop.
Only stops where both the in-lap and out-lap are green-flag (TrackStatus == "1") and not lap 1
are used, so safety-car stops (cheap) and slow/penalty stops are handled; the median is reported.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app import data_service as ds  # noqa: E402


def measure():
    df = ds.load_laps()
    race = df[df["Session"] == "R"].copy()
    race["TrackStatus"] = race["TrackStatus"].astype(str)
    rows = []
    for (gp, yr, drv), g in race.groupby(["GrandPrix", "Year", "Driver"]):
        g = g.sort_values("LapNumber").set_index("LapNumber")
        clean = g[(g["TrackStatus"] == "1") & ~g["PitIn"] & ~g["PitOut"] & g["LapSec"].notna()
                  & (g.index > 1)]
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
            rows.append({"GrandPrix": gp, "Year": yr, "Driver": drv, "Lap": int(lap),
                         "InLap": inl["LapSec"], "OutLap": outl["LapSec"], "RefPace": ref.median(),
                         "PitLoss": inl["LapSec"] + outl["LapSec"] - 2 * ref.median()})
    return pd.DataFrame(rows)


MIXED_RACES = {("British_Grand_Prix", 2024), ("British_Grand_Prix", 2025)}  # rain-affected (Objective 1 settings)


def per_circuit(p):
    dry = p[[(g, y) not in MIXED_RACES for g, y in zip(p["GrandPrix"], p["Year"])]]
    s = dry.groupby("GrandPrix")["PitLoss"].agg(PitLoss="median", n="size",
                                                 q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75))
    return s.reset_index()


if __name__ == "__main__":
    p = measure()
    print(p.groupby(["GrandPrix", "Year"])["PitLoss"].agg(["count", "median"]).round(2))
    s = per_circuit(p)
    print("\nDry-race pit loss per circuit (measured; the GA keeps its validated 20 s default):")
    print(s.round(2).to_string(index=False))
    out = ROOT / "training" / "results" / "pit_loss_per_circuit.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    s.round(3).to_csv(out, index=False)
    print("written", out)
