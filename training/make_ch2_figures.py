"""Build the three Chapter 2 background figures from the project's own FastF1 race data.

Usage: python make_ch2_figs.py <data_dir> <out_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {"SOFT": "#DA291C", "MEDIUM": "#FFD12E", "HARD": "#B9B9B9",
          "INTERMEDIATE": "#43B02A", "WET": "#0067AD"}
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight"})


def load(year, gp):
    d = pd.read_csv(DATA / str(year) / gp / "R_laps.csv")
    d["LapSec"] = pd.to_timedelta(d["LapTime"]).dt.total_seconds()
    d["LapNumber"] = d["LapNumber"].astype(int)
    return d


def stints(g):
    s = g.groupby("Stint").agg(start=("LapNumber", "min"), end=("LapNumber", "max"),
                               comp=("Compound", "first")).sort_values("start")
    return s


def draw_stints(ax, rows, total):
    for y, (label, s) in enumerate(rows):
        for _, r in s.iterrows():
            ax.barh(y, r.end - r.start + 1, left=r.start - 0.5, color=COLORS.get(r.comp, "#888"),
                    edgecolor="black", linewidth=0.6, height=0.6)
        for _, r in s.iloc[:-1].iterrows():
            ax.text(r.end + 0.5, y, f"{r.end}", ha="center", va="center", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="black", lw=0.5))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0.5, total + 0.5)


def legend(ax, comps, y=-0.55):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=COLORS[c], ec="black", lw=0.6, label=c.title()) for c in comps],
              loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(comps), frameon=False)


# ---------------- Figure 2.1: lap times of two drivers + their stints ----------------
d = load(2025, "Saudi_Arabian_Grand_Prix")
total = d.LapNumber.max()
pair = [("LEC", "#C00000"), ("NOR", "#1F4E9A")]
fig, (ax, axs) = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True,
                              gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.08})
for drv, col in pair:
    g = d[d.Driver == drv]
    clean = g[(g.TrackStatus.astype(str) == "1") & g.PitInTime.isna() & g.PitOutTime.isna()
              & g.LapSec.notna() & (g.LapNumber > 1)]
    ax.plot(clean.LapNumber, clean.LapSec, "o-", ms=2.5, lw=1, color=col, label=drv)
ax.set_ylabel("Lap time (s)")
ax.legend(frameon=False, loc="upper right")
ax.grid(alpha=0.3)
draw_stints(axs, [(drv, stints(d[d.Driver == drv])) for drv, _ in pair], total)
axs.set_xlabel("Lap")
legend(axs, ["MEDIUM", "HARD"])
fig.savefig(OUT / "race_pace.png")
plt.close(fig)

# ---------------- Figure 2.2: strategies of the first five finishers ----------------
last = d.sort_values("LapNumber").groupby("Driver").tail(1)
top5 = last[last.LapNumber == total].sort_values("Position").Driver.tolist()[:5]
fig, ax = plt.subplots(figsize=(7, 2.6))
rows = [(f"P{i + 1} {drv}", stints(d[d.Driver == drv])) for i, drv in enumerate(top5)]
draw_stints(ax, rows, total)
ax.set_xlabel("Lap")
legend(ax, ["MEDIUM", "HARD"], y=-0.3)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.savefig(OUT / "pit_stop.png")
plt.close(fig)

# ---------------- Figure 2.3: race air and track temperatures ----------------
NAMES = {"Saudi_Arabian_Grand_Prix": "Jeddah", "British_Grand_Prix": "Silverstone",
         "Abu_Dhabi_Grand_Prix": "Yas Marina"}
recs = []
for gp, name in NAMES.items():
    for year in (2023, 2024, 2025):
        w = load(year, gp)
        recs.append(dict(label=f"{name}\n{year}", wet=bool(w.Weather_Rainfall.any()),
                         **{f"{k}_{s}": getattr(w[f"Weather_{k}"], s)() for k in ("AirTemp", "TrackTemp")
                            for s in ("mean", "min", "max")}))
t = pd.DataFrame(recs)
fig, ax = plt.subplots(figsize=(7, 3.2))
x = range(len(t))
for k, col, off, lab in (("AirTemp", "#1F4E9A", -0.12, "Air temperature"),
                         ("TrackTemp", "#C00000", 0.12, "Track temperature")):
    xs = [i + off for i in x]
    ax.errorbar(xs, t[f"{k}_mean"], yerr=[t[f"{k}_mean"] - t[f"{k}_min"], t[f"{k}_max"] - t[f"{k}_mean"]],
                fmt="o", color=col, ms=5, capsize=3, lw=1, label=lab)
ax.set_xticks(list(x), [l.split()[-1] + ("*" if w else "") for l, w in zip(t.label, t.wet)])
for i, name in enumerate(NAMES.values()):
    ax.text(3 * i + 1, -0.2, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)
    if i:
        ax.axvline(3 * i - 0.5, color="#999", lw=0.6, ls=":")
ax.set_ylabel("Temperature (°C)")
ax.grid(axis="y", alpha=0.3)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
fig.savefig(OUT / "weather.png")
plt.close(fig)

print("top5", top5)
print(t[["label", "wet", "AirTemp_mean", "TrackTemp_mean", "TrackTemp_min", "TrackTemp_max"]].round(1).to_string())
