
import numpy as np
import pandas as pd

GBM_COLS = [
    "TyreLife", "is_SOFT", "is_MEDIUM", "is_HARD",
    "FP_LongRunDeg", "TyreLife_x_FP", "FreshTyre",
    "RaceProgress", "Position_start"
]

def degradation_curve(
    gbm, fp_long_run_deg, compound,
    position_start, race_progress,
    fresh_tyre=1, max_tyre_life=45
):
    compound = compound.upper()
    if compound not in ["SOFT", "MEDIUM", "HARD"]:
        raise ValueError("Invalid tyre compound")

    g = pd.DataFrame({
        "TyreLife": np.arange(1, max_tyre_life + 1)
    })

    for c in ["SOFT", "MEDIUM", "HARD"]:
        g[f"is_{c}"] = int(c == compound)

    g["FP_LongRunDeg"] = fp_long_run_deg
    g["TyreLife_x_FP"] = g["TyreLife"] * fp_long_run_deg
    g["FreshTyre"] = fresh_tyre
    g["RaceProgress"] = race_progress
    g["Position_start"] = position_start

    return pd.Series(
        gbm.predict(g[GBM_COLS]),
        index=g["TyreLife"],
        name=compound
    )
