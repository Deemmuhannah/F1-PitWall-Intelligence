"""F1 Pit Wall Intelligence — FastAPI backend.

Two model sets, selected per request with `model_version`:
  v1  the submitted models, unchanged
      Objective 1  LightGBM   degradation_curve()             (Remas_Integration)
      Objective 2  XGBoost    LapTimePredictor.predict_*()    (F1_LapTime_Final_Model-6)
  x1  original LightGBM + X1 monotone-constrained XGBoost, trained in Objective2_LapTime_XGBoost_X1_FINAL.ipynb §17
Objective 3 (GA) is the Objective 3 notebook's algorithm (ga_engine.py) for both.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import data_service as ds
from .ga_engine import (BASELINE_PIT_STOP_PENALTY, COMPOUNDS, DEGRADATION_POSITION_START,
                        FIXED_BASELINE_STRATEGIES, GA_CONFIG, MAX_TYRE_AGE, MIN_STINT_LENGTH,
                        MAX_STINTS, MIN_STINTS, PIT_STOP_PENALTY_SCENARIOS, RaceContext, StrategyEngine)
from .model_loader import load_all, load_x1
from . import team_factors as tf

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if not (FRONTEND_DIR / "index.html").exists() or not (FRONTEND_DIR / "landing.html").exists():
    raise RuntimeError(f"Dashboard frontend not found at {FRONTEND_DIR}. The package must include frontend/ "
                       "(index.html, app.js, styles.css).")

# Final model decisions: Objective 1 = original LightGBM, Objective 2 = X1 (monotonic XGBoost),
# Objective 3 = the notebook GA using LightGBM + X1. The original XGBoost ("v1") stays loaded
# only as the comparison baseline.
SETS = {"v1": load_all()}
_x1 = load_x1(SETS["v1"])
if _x1 is None:
    raise RuntimeError("X1 model not found in backend/model_packages/x1 — the final platform requires it.")
SETS["x1"] = _x1
ENGINES = {v: StrategyEngine(m) for v, m in SETS.items()}
DEFAULT_VERSION = "x1"

app = FastAPI(title="F1 Pit Wall Intelligence API", version="3.0")


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# ---------------------------------------------------------------- schemas
GrandPrix = Literal["Saudi_Arabian_Grand_Prix", "British_Grand_Prix", "Abu_Dhabi_Grand_Prix"]
Compound = Literal["SOFT", "MEDIUM", "HARD"]
Year = Annotated[int, Field(ge=2023, le=2025)]
Version = Literal["v1", "x1"]


class Weather(BaseModel):
    air_temp: float = Field(ge=-10, le=60)
    track_temp: float = Field(ge=-10, le=80)
    humidity: float = Field(ge=0, le=100)
    pressure: float = Field(ge=900, le=1100)
    wind_speed: float = Field(ge=0, le=40)


class Versioned(BaseModel):
    model_version: Version | None = None


class RaceInputs(Versioned):
    grand_prix: GrandPrix
    year: Year = 2023
    race_laps: int | None = Field(default=None, ge=20, le=80)
    weather: Weather | None = None
    pit_stop_penalty: float = Field(default=BASELINE_PIT_STOP_PENALTY, ge=0, le=60)
    position_start: float = Field(default=DEGRADATION_POSITION_START, ge=1, le=20)
    team: str | None = None
    deg_multiplier: float = Field(default=1.0, ge=0.5, le=3.0)
    compounds: list[Compound] = Field(default_factory=lambda: list(COMPOUNDS))
    # Team-specific strategy: with a driver, pace / grid / tyre wear / pit loss come from that driver's and team's
    # historical data (team_factors.py) instead of the team-neutral defaults. The models are unchanged.
    driver: str | None = None
    team_specific: bool = False

    @field_validator("compounds")
    @classmethod
    def _two_compounds(cls, v):
        v = [c for c in COMPOUNDS if c in v]
        if len(v) < 2:
            raise ValueError("Select at least two compounds (the strategy rules require two different compounds).")
        return v


class Stint(BaseModel):
    compound: Compound
    laps: int = Field(ge=1, le=80)


class EvaluateRequest(RaceInputs):
    strategies: list[list[Stint]] = Field(min_length=1, max_length=8)


class OptimiseRequest(RaceInputs):
    seed: int = 42
    population_size: int = Field(default=GA_CONFIG["population_size"], ge=6, le=80)
    generations: int = Field(default=GA_CONFIG["generations"], ge=1, le=150)
    crossover_rate: float = Field(default=GA_CONFIG["crossover_rate"], ge=0, le=1)
    mutation_rate: float = Field(default=GA_CONFIG["mutation_rate"], ge=0, le=1)


class DegradationRequest(Versioned):
    grand_prix: GrandPrix
    year: Year = 2023
    compounds: list[Compound] = Field(default_factory=lambda: list(COMPOUNDS))
    position_start: float = Field(default=DEGRADATION_POSITION_START, ge=1, le=20)
    race_progress: float = Field(default=0.5, ge=0, le=1)
    fresh_tyre: bool = True
    max_tyre_life: int = Field(default=45, ge=2, le=45)
    fp_long_run_deg: float | None = Field(default=None, ge=-0.1, le=0.5)
    weather: Weather | None = None


class PaceRequest(Versioned):
    grand_prix: GrandPrix
    year: Year = 2023
    compound: Compound = "MEDIUM"
    start_lap: int = Field(default=1, ge=1)
    n_laps: int = Field(default=25, ge=1, le=80)
    start_tyre_age: int = Field(default=1, ge=1, le=60)
    stint: int = Field(default=1, ge=1, le=6)
    team: str | None = None
    weather: Weather | None = None


# ---------------------------------------------------------------- helpers
def _set(version):
    v = version or DEFAULT_VERSION
    if v not in SETS:
        raise ValueError(f"Model set {v} is not available. Install the X1 package exported by the Objective 2 notebook (training/x1_integration.py).")
    return v, SETS[v], ENGINES[v]


def _pole(gp, year):
    pt = SETS["v1"]["pole_times"]
    return float(pt.loc[(pt["Year"] == year) & (pt["GrandPrix"] == gp), "PoleTime"].iloc[0])


def _team_qgap(gp, year, team):
    if not team:
        return None, "Team-neutral (model qgap_median, as in the GA notebook)"
    _, gaps = ds.qualifying_reference(gp, year)
    if team not in gaps:
        raise ValueError(f"No qualifying gap for team '{team}' at {gp} {year}.")
    return gaps[team], f"{team} qualifying gap to pole at this event"


def _weather_checks(w: dict, state) -> list:
    out = []
    for col, key in ds.WEATHER_KEYS.items():
        lo, hi = state["weather_range"][col]
        v = w[key]
        out.append({"variable": key, "value": v, "min": lo, "max": hi, "within": bool(lo <= v <= hi)})
    return out


def _weather_dict(w):
    return {k: float(w[k]) for k in ("air_temp", "track_temp", "humidity", "pressure", "wind_speed")}


def _context(req: RaceInputs):
    v, M, E = _set(req.model_version)
    state = M["predictor"].state
    ds.check_circuit(req.grand_prix, req.year)
    weather = _weather_dict(req.weather.model_dump() if req.weather else ds.weather_profile(req.grand_prix, req.year))
    qgap, qgap_src = _team_qgap(req.grand_prix, req.year, req.team)
    penalty, position, wear, factors = req.pit_stop_penalty, req.position_start, 0.0, None
    if req.team_specific and req.driver:
        factors = tf.factors(req.grand_prix, req.year, req.driver)
        qgap, qgap_src = factors["qgap"], factors["qgap_source"]
        penalty, position, wear = factors["pit_loss"], factors["grid"], factors["wear_delta"]
    race_laps = req.race_laps or ds.CIRCUITS[req.grand_prix]["race_laps"]
    if race_laps > MAX_STINTS * max(MAX_TYRE_AGE[c] for c in req.compounds) or race_laps < MIN_STINTS * MIN_STINT_LENGTH:
        raise ValueError("Race distance cannot be covered under the GA strategy constraints.")
    ctx = RaceContext(grand_prix=req.grand_prix, year=req.year, race_laps=race_laps,
                      pole_time=_pole(req.grand_prix, req.year), weather=weather,
                      pit_stop_penalty=penalty, position_start=position,
                      team_qgap=qgap, deg_multiplier=req.deg_multiplier, compounds=list(req.compounds),
                      team_wear_delta=wear)
    info = {"model_version": v, "grand_prix": req.grand_prix, "year": req.year, "race_laps": race_laps,
            "pole_time": ctx.pole_time, "weather": weather, "weather_checks": _weather_checks(weather, state),
            "pit_stop_penalty": ctx.pit_stop_penalty, "position_start": ctx.position_start,
            "team": req.team, "team_qgap": qgap if qgap is not None else state["qgap_median"],
            "team_qgap_source": qgap_src, "deg_multiplier": ctx.deg_multiplier,
            "compounds": ctx.compounds, "fp_long_run_deg": E.get_fp_long_run_deg(req.grand_prix, req.year),
            "circuit_deg": (M.get("circuit_deg") or {}).get(req.grand_prix),
            "team_specific": factors is not None, "team_factors": factors}
    return ctx, info, E


def _strategy_json(strategy):
    return [{"compound": c, "laps": int(n)} for c, n in strategy]


def _label(strategy):
    return " → ".join(f"{c[0]}{n}" for c, n in strategy)


def _pit_laps(strategy):
    laps, cum = [], 0
    for _, n in strategy[:-1]:
        cum += int(n)
        laps.append(cum)
    return laps


def _eval_json(strategy, ev):
    return {"strategy": _strategy_json(strategy), "label": _label(strategy), "pit_laps": _pit_laps(strategy),
            "estimated_race_time": ev["EstimatedRaceTime"], "predicted_racing_time": ev["PredictedRacingTime"],
            "pit_stops": ev["NumberOfPitStops"], "total_pit_penalty": ev["TotalPitPenalty"],
            "stints": ev["StintDetails"], "laps": ev["Laps"]}


def _captured(fn, *a, **k):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*a, **k)
    return out, sorted({str(w.message) for w in caught})


def _model_info(M):
    state, xm = M["predictor"].state, M["xgb_meta"]
    info = {
        "version": M["version"], "label": M["label"],
        "lightgbm": {"name": "Tyre degradation", "algorithm": "LightGBM (LGBMRegressor)",
                     "features": M["gbm_cols"], "target": M["lgbm_config"].get("TARGET"),
                     "params": M["lgbm_config"].get("LGBM_PARAMS"), "uses_weather": M["deg_uses_weather"],
                     "circuit_deg": M.get("circuit_deg")},
        "xgboost": {"name": "Lap-time prediction", "algorithm": "XGBoost (XGBRegressor)",
                    "features": state["features"], "target": state["target"], "scope": state["scope"],
                    "team_mode": state["team_mode"], "training_circuits": xm.get("training_circuits"),
                    "training_years": xm.get("training_years"), "holdout": xm.get("historical_holdout"),
                    "test_mae": xm.get("historical_test_mae_seconds"),
                    "transfer_mae": xm.get("development_transfer_mae_seconds"),
                    "ga_readiness": xm.get("ga_readiness"), "limitations": xm.get("limitations"),
                    "changes": xm.get("changes_from_v1"),
                    "weather_range": state["weather_range"], "weather_median": state["weather_median"],
                    "qgap_median": state["qgap_median"], "max_age": state["max_age"],
                    "load_path": M["xgb_load_path"]},
    }
    if "ga_readiness" in M:
        info["xgboost"]["readiness_checks"] = M["ga_readiness"].to_dict(orient="records")
    return info


# ---------------------------------------------------------------- endpoints
@app.get("/api/health")
def health():
    return {"status": "ok", "model_sets": list(SETS), "default": DEFAULT_VERSION,
            "xgboost_load_path": {v: m["xgb_load_path"] for v, m in SETS.items()}}


@app.get("/api/meta")
def meta():
    M1 = SETS["v1"]
    pt, fp = M1["pole_times"], M1["fp_values"]
    circuits = []
    for gp, c in ds.CIRCUITS.items():
        circuits.append({
            "grand_prix": gp, **c,
            "pole_times": {int(r.Year): float(r.PoleTime) for r in pt[pt.GrandPrix == gp].itertuples()},
            "fp_long_run_deg": {int(r.Year): float(r.FP_LongRunDeg) for r in fp[fp.GrandPrix == gp].itertuples()},
            "weather": {y: ds.weather_profile(gp, y) for y in ds.YEARS},
            "fixed_baseline": _strategy_json(FIXED_BASELINE_STRATEGIES[gp]),
        })
    return {
        "circuits": circuits, "years": ds.YEARS, "compounds": COMPOUNDS,
        "default_version": DEFAULT_VERSION,
        "ga": {"config": GA_CONFIG, "min_stints": MIN_STINTS, "max_stints": MAX_STINTS,
               "min_stint_length": MIN_STINT_LENGTH, "max_tyre_age": MAX_TYRE_AGE,
               "penalty_default": BASELINE_PIT_STOP_PENALTY, "penalty_scenarios": PIT_STOP_PENALTY_SCENARIOS,
               "position_start_default": DEGRADATION_POSITION_START, "deg_multipliers": [1.0, 1.5, 2.0]},
        "sets": {v: _model_info(m) for v, m in SETS.items()},
        "comparison": SETS["x1"]["metrics"] if "x1" in SETS else None,
        # kept for backward compatibility with v1 clients
        "models": _model_info(M1),
    }


@app.get("/api/race")
def race(grand_prix: GrandPrix, year: Year = 2023, model_version: Version | None = None):
    v, M, E = _set(model_version)
    ds.check_circuit(grand_prix, year)
    pole, gaps = ds.qualifying_reference(grand_prix, year)
    w = ds.weather_profile(grand_prix, year)
    return {"grand_prix": grand_prix, "year": year, **ds.CIRCUITS[grand_prix], "model_version": v,
            "pole_time": _pole(grand_prix, year), "pole_time_from_laps": pole,
            "weather": w, "weather_checks": _weather_checks(w, M["predictor"].state),
            "fp_long_run_deg": E.get_fp_long_run_deg(grand_prix, year),
            "circuit_deg": (M.get("circuit_deg") or {}).get(grand_prix),
            "drivers": ds.race_drivers(grand_prix, year), "team_qgaps": gaps}


@app.get("/api/team-factors")
def team_factors(grand_prix: GrandPrix, driver: str, year: Year = 2023):
    """Team- and driver-specific strategy inputs estimated from the historical data (see team_factors.py)."""
    ds.check_circuit(grand_prix, year)
    return tf.factors(grand_prix, year, driver)


@app.post("/api/degradation")
def degradation(req: DegradationRequest):
    v, M, E = _set(req.model_version)
    fp = req.fp_long_run_deg if req.fp_long_run_deg is not None else E.get_fp_long_run_deg(req.grand_prix, req.year)
    weather = _weather_dict(req.weather.model_dump() if req.weather else ds.weather_profile(req.grand_prix, req.year))
    curves = {}
    for c in req.compounds:
        s = M["deg_curve"](compound=c, fp=fp, position_start=req.position_start, race_progress=req.race_progress,
                           fresh_tyre=int(req.fresh_tyre), max_tyre_life=req.max_tyre_life,
                           weather=weather, grand_prix=req.grand_prix)
        vals = s.values.astype(float)
        curves[c] = {"tyre_life": [int(i) for i in s.index], "deg_delta": vals.tolist(),
                     "increment": (vals - vals[0]).tolist(), "max_supported_age": MAX_TYRE_AGE[c]}
    return {"model_version": v, "fp_long_run_deg": fp, "position_start": req.position_start,
            "race_progress": req.race_progress, "fresh_tyre": req.fresh_tyre, "curves": curves,
            "uses_weather": M["deg_uses_weather"], "track_temp": weather["track_temp"],
            "circuit_deg": (M.get("circuit_deg") or {}).get(req.grand_prix),
            "note": "LightGBM features: " + ", ".join(M["gbm_cols"])}


@app.post("/api/pace/stint")
def pace_stint(req: PaceRequest):
    v, M, _ = _set(req.model_version)
    predictor = M["predictor"]
    race_laps = ds.CIRCUITS[req.grand_prix]["race_laps"]
    if req.start_lap + req.n_laps - 1 > race_laps:
        raise ValueError(f"Stint extends beyond the {race_laps}-lap race distance.")
    w = req.weather.model_dump() if req.weather else ds.weather_profile(req.grand_prix, req.year)
    qgap, qsrc = _team_qgap(req.grand_prix, req.year, req.team)
    pole = _pole(req.grand_prix, req.year)
    fresh = req.start_tyre_age <= req.start_lap
    # predict_stint(**context) writes each key as a model input column.
    ctx = {"TeamQGap": qgap, "Weather_AirTemp": w["air_temp"], "Weather_TrackTemp": w["track_temp"],
           "Weather_Humidity": w["humidity"], "Weather_Pressure": w["pressure"], "Weather_WindSpeed": w["wind_speed"]}
    if qgap is None:
        ctx.pop("TeamQGap")  # LapTimePredictor falls back to its qgap_median
    out, warns = {}, []
    for c in COMPOUNDS:
        times, wn = _captured(predictor.predict_stint, pole_time=pole, compound=c, n_laps=int(req.n_laps),
                              start_lap=req.start_lap, race_laps=race_laps, stint=req.stint,
                              start_tyre_age=req.start_tyre_age, fresh_tyre=fresh, **ctx)
        warns += wn
        out[c] = [float(t) for t in times]
    return {"model_version": v, "pole_time": pole, "race_laps": race_laps, "weather": _weather_dict(w),
            "weather_checks": _weather_checks(w, predictor.state),
            "team_qgap": qgap if qgap is not None else predictor.state["qgap_median"],
            "team_qgap_source": qsrc, "fresh_tyre": fresh,
            "lap_numbers": list(range(req.start_lap, req.start_lap + req.n_laps)),
            "tyre_age": list(range(req.start_tyre_age, req.start_tyre_age + req.n_laps)),
            "selected": req.compound, "predictions": out, "warnings": sorted(set(warns))}


class LapRequest(Versioned):
    grand_prix: GrandPrix
    year: Year = 2023
    compound: Compound = "MEDIUM"
    tyre_age: int = Field(default=10, ge=1, le=60)
    lap_number: int = Field(default=20, ge=1)
    team: str | None = None
    weather: Weather | None = None


def _wx_kwargs(w):
    return {"air_temp": w["air_temp"], "track_temp": w["track_temp"], "humidity": w["humidity"],
            "pressure": w["pressure"], "wind_speed": w["wind_speed"]}


@app.post("/api/pace/lap")
def pace_lap(req: LapRequest):
    """Single-lap prediction with the selected XGBoost (predict_lap). Out-of-range inputs are reported, never altered."""
    v, M, _ = _set(req.model_version)
    predictor = M["predictor"]
    race_laps = ds.CIRCUITS[req.grand_prix]["race_laps"]
    if req.lap_number > race_laps:
        raise ValueError(f"Lap {req.lap_number} is beyond the {race_laps}-lap race distance.")
    w = _weather_dict(req.weather.model_dump() if req.weather else ds.weather_profile(req.grand_prix, req.year))
    qgap, qsrc = _team_qgap(req.grand_prix, req.year, req.team)
    pole = _pole(req.grand_prix, req.year)
    fresh = req.tyre_age <= req.lap_number
    t, warns = _captured(predictor.predict_lap, pole_time=pole, compound=req.compound, tyre_age=req.tyre_age,
                         lap_number=req.lap_number, race_laps=race_laps, team_qgap=qgap, fresh_tyre=fresh, **_wx_kwargs(w))
    max_age = predictor.state["max_age"].get(req.compound)
    return {"model_version": v, "lap_time": t, "gap_to_pole": t - pole, "pole_time": pole, "compound": req.compound,
            "tyre_age": req.tyre_age, "lap_number": req.lap_number, "fresh_tyre": fresh,
            "team_qgap": qgap if qgap is not None else predictor.state["qgap_median"], "team_qgap_source": qsrc,
            "weather_checks": _weather_checks(w, predictor.state),
            "tyre_age_check": {"value": req.tyre_age, "max_seen_in_training": max_age,
                               "within": bool(max_age is None or req.tyre_age <= max_age)},
            "warnings": warns}


class AgeResponseRequest(LapRequest):
    max_age: int = Field(default=30, ge=2, le=50)


@app.post("/api/pace/age-response")
def pace_age_response(req: AgeResponseRequest):
    """Lap time vs tyre age at a FIXED lap, for the original XGBoost and X1 (same inputs)."""
    race_laps = ds.CIRCUITS[req.grand_prix]["race_laps"]
    w = _weather_dict(req.weather.model_dump() if req.weather else ds.weather_profile(req.grand_prix, req.year))
    qgap, _ = _team_qgap(req.grand_prix, req.year, req.team)
    pole = _pole(req.grand_prix, req.year)
    ages = list(range(1, req.max_age + 1))
    frame = pd.DataFrame([{"PoleTime": pole, "Compound": req.compound, "TyreLife": a, "LapNumber": req.lap_number,
                           "RaceLaps": race_laps, "Stint": 2, "FreshTyre": False, "TeamQGap": qgap,
                           "Weather_AirTemp": w["air_temp"], "Weather_TrackTemp": w["track_temp"],
                           "Weather_Humidity": w["humidity"], "Weather_Pressure": w["pressure"],
                           "Weather_WindSpeed": w["wind_speed"]} for a in ages])
    out = {}
    for v in ("v1", "x1"):
        p, wn = _captured(SETS[v]["predictor"].predict_batch, frame)
        p = np.asarray(p, dtype=float)
        out[v] = {"lap_times": p.tolist(), "delta_vs_age1": (p - p[0]).tolist(),
                  "monotone": bool(np.all(np.diff(p) >= -1e-9)), "warnings": wn}
    return {"ages": ages, "lap_number": req.lap_number, "compound": req.compound, "results": out}


@app.get("/api/pace/actual-vs-predicted")
def actual_vs_predicted(grand_prix: GrandPrix, year: Year = 2023, driver: str | None = None,
                        model_version: Version | None = None):
    v, M, _ = _set(model_version)
    laps = ds.clean_race_laps(grand_prix, year)
    if laps.empty:
        raise HTTPException(404, "No clean dry race laps for this race.")
    preds, warns = _captured(M["predictor"].predict_batch, laps)
    laps = laps.assign(Predicted=np.asarray(preds, dtype=float))
    laps["Error"] = laps["Predicted"] - laps["LapSec"]
    field = {"mae": float(laps["Error"].abs().mean()), "bias": float(laps["Error"].mean()), "n": int(len(laps)),
             "drivers": int(laps["Driver"].nunique())}
    by_driver = (laps.groupby(["Driver", "Team"]).agg(n=("Error", "size"), mae=("Error", lambda e: float(e.abs().mean())),
                                                     actual_median=("LapSec", "median"),
                                                     predicted_median=("Predicted", "median"))
                 .reset_index().sort_values("actual_median"))
    xm = M["xgb_meta"]
    in_train = grand_prix in (xm.get("training_circuits") or []) and year in (xm.get("training_years") or [2023, 2024, 2025])
    resp = {"model_version": v, "grand_prix": grand_prix, "year": year, "field": field,
            "by_driver": by_driver.to_dict(orient="records"), "warnings": warns,
            "filter": "Race session, lap time recorded, IsAccurate, green flag, no pit-in/out, dry compound, not wet",
            "is_training_data": bool(in_train),
            "speeds": ds.race_speeds(grand_prix, year)}          # field median speed-trap data per lap (FastF1)
    if driver:
        d = laps[laps["Driver"] == driver].sort_values("LapNumber")
        if d.empty:
            raise HTTPException(404, f"No clean laps for driver {driver}.")
        resp["driver"] = {
            "driver": driver, "team": str(d["Team"].iloc[0]), "mae": float(d["Error"].abs().mean()),
            "laps": [{"lap": int(r.LapNumber), "actual": float(r.LapSec), "predicted": float(r.Predicted),
                      "compound": r.Compound, "tyre_life": int(r.TyreLife), "stint": int(r.Stint)}
                     for r in d.itertuples()],
            "actual_strategy": ds.actual_stints(grand_prix, year, driver),
            "speeds": ds.race_speeds(grand_prix, year, driver),   # this driver's speed-trap data per lap (FastF1)
        }
    return resp


@app.post("/api/strategy/evaluate")
def strategy_evaluate(req: EvaluateRequest):
    ctx, info, E = _context(req)
    results = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for s in req.strategies:
            strat = [(x.compound, int(x.laps)) for x in s]
            ok, msg = E.validate_strategy(strat, ctx.race_laps, ctx.compounds)
            if not ok:
                results.append({"strategy": _strategy_json(strat), "label": _label(strat), "valid": False, "message": msg})
                continue
            results.append({"valid": True, **_eval_json(strat, E.evaluate_strategy_race_time(strat, ctx))})
    return {"context": info, "results": results, "warnings": sorted({str(w.message) for w in caught})}


@app.post("/api/strategy/optimise")
def strategy_optimise(req: OptimiseRequest):
    ctx, info, E = _context(req)
    cfg = {"population_size": req.population_size, "generations": req.generations,
           "crossover_rate": req.crossover_rate, "mutation_rate": req.mutation_rate}
    t0 = time.perf_counter()
    res = E.optimise(ctx, cfg, seed=req.seed)
    elapsed = time.perf_counter() - t0

    best = res["best_strategy"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best_ev = E.evaluate_strategy_race_time(best, ctx)
        seen, alts = set(), []
        for s, f in sorted(zip(res["population"], res["fitness"]), key=lambda t: t[1]):
            k = tuple(s)
            if k in seen or not np.isfinite(f):
                continue
            seen.add(k)
            alts.append({"strategy": _strategy_json(s), "label": _label(s), "pit_laps": _pit_laps(s),
                         "pit_stops": len(s) - 1, "estimated_race_time": f, "gap_to_best": f - res["best_fitness"]})
        baseline = None
        fb = FIXED_BASELINE_STRATEGIES[ctx.grand_prix]
        if sum(n for _, n in fb) == ctx.race_laps and E.validate_strategy(fb, ctx.race_laps, ctx.compounds)[0]:
            b_ev = E.evaluate_strategy_race_time(fb, ctx)
            baseline = {"label": _label(fb), "strategy": _strategy_json(fb),
                        "estimated_race_time": b_ev["EstimatedRaceTime"],
                        "gap_to_best": b_ev["EstimatedRaceTime"] - res["best_fitness"]}
        penalty_sensitivity = [{"penalty": p, "estimated_race_time":
                                E.evaluate_strategy_race_time(best, ctx, pit_stop_penalty=p)["EstimatedRaceTime"]}
                               for p in PIT_STOP_PENALTY_SCENARIOS]

    return {
        "context": info,
        "best": {**_eval_json(best, best_ev), "fitness": res["best_fitness"]},
        "initial_best_fitness": res["initial_best_fitness"],
        "improvement": res["initial_best_fitness"] - res["best_fitness"],
        "history": [{"generation": h["Generation"], "best": h["BestFitness"], "mean": h["MeanFitness"],
                     "best_label": _label(h["BestStrategy"])} for h in res["history"]],
        "alternatives": alts[:10], "population_unique": len(seen), "baseline": baseline,
        "penalty_sensitivity": penalty_sensitivity, "config": res["config"], "seed": res["seed"],
        "elapsed_seconds": elapsed, "warnings": res["warnings"],
        "assumptions": _assumptions(info, res["config"], SETS[info["model_version"]]),
    }


def _assumptions(info, config, M):
    """Everything the fitness function assumes, as used in this run (Objective 3 notebook §6.11–6.36, §17)."""
    return {
        "models": {"tyre_degradation": "Original LightGBM — degradation_curve()",
                   "lap_time": M["label"] + " — predict_batch() at tyre age 1",
                   "optimiser": "Genetic Algorithm (Objective 3 notebook §6.36)"},
        "lap_time_formula": "lap = XGBoost(lap, compound, weather, TyreLife=1) + [LightGBM DegDelta(age) − DegDelta(1)] × degradation multiplier",
        "double_counting": "XGBoost is queried at tyre age 1 only, so tyre ageing comes from LightGBM alone.",
        "race_time_formula": "estimated race time = Σ predicted laps + pit stops × pit-stop loss",
        "pit_stop_loss_s": info["pit_stop_penalty"],
        "degradation_multiplier": info["deg_multiplier"],
        "lightgbm_position_start": info["position_start"],
        "lightgbm_race_progress": "mean race progress of each stint (scalar input of degradation_curve)",
        "fp_long_run_deg": info["fp_long_run_deg"],
        "team_qgap": info["team_qgap"], "team_qgap_source": info["team_qgap_source"],
        "pole_time": info["pole_time"], "weather": info["weather"], "race_laps": info["race_laps"],
        "constraints": {"stints": f"{MIN_STINTS}–{MAX_STINTS}", "min_stint_laps": MIN_STINT_LENGTH,
                        "max_tyre_age": MAX_TYRE_AGE, "distinct_compounds": "at least 2",
                        "allowed_compounds": info["compounds"]},
        "ga_config": config,
        "not_modelled": ["safety cars / VSC", "traffic and overtaking", "wet conditions", "tyre-set allocation limits",
                         "fuel load other than XGBoost's lap-number effect"],
    }


# ---------------------------------------------------------------- frontend
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def home():
    """Homepage (landing page with the entry to the pit wall)."""
    return FileResponse(FRONTEND_DIR / "landing.html")


@app.get("/dashboard")
def dashboard():
    """The pit-wall dashboard."""
    return FileResponse(FRONTEND_DIR / "index.html")
