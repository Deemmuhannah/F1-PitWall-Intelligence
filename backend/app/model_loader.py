"""Load the three original model packages exactly as the GA notebook does.

Objective 1 (LightGBM)  -> model_packages/remas  (Remas_Integration.zip, unmodified)
Objective 2 (XGBoost)   -> model_packages/layan  (F1_LapTime_Final_Model-6.zip, unmodified)

The original prediction code (degradation_function.py, f1_laptime_core.py) is
imported from those folders; nothing is re-implemented or retrained here.
"""

from __future__ import annotations

import json
import pickle
import sys
import tempfile
import warnings
from pathlib import Path

import ctypes

# LightGBM's native library needs the OpenMP runtime (libgomp.so.1). Serverless Linux hosts such
# as Vercel don't ship it, so a copy is bundled in backend/lib and loaded first when the system
# has none (GNU libgomp from Ubuntu 22.04; requires glibc >= 2.34).
if sys.platform.startswith("linux"):
    try:
        ctypes.CDLL("libgomp.so.1", mode=ctypes.RTLD_GLOBAL)
    except OSError:
        ctypes.CDLL(str(Path(__file__).resolve().parents[1] / "lib" / "libgomp.so.1"), mode=ctypes.RTLD_GLOBAL)

import lightgbm  # noqa: E402
import pandas as pd
import xgboost

from . import ubjson

BACKEND_DIR = Path(__file__).resolve().parents[1]
PKG_DIR = BACKEND_DIR / "model_packages"
REMAS_DIR = PKG_DIR / "remas"
LAYAN_DIR = PKG_DIR / "layan"

for _p in (REMAS_DIR, LAYAN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from degradation_function import GBM_COLS, degradation_curve  # noqa: E402  (original Objective 1 code)
from f1_laptime_core import LapTimePredictor  # noqa: E402  (original Objective 2 code)

EXPECTED_LIGHTGBM = "4.6.0"


def _check_versions(xgb_meta: dict) -> None:
    """Same runtime checks as GA notebook cell 5.4."""
    expected_xgb = str(xgb_meta.get("xgboost_version", ""))
    if expected_xgb and xgboost.__version__ != expected_xgb:
        raise RuntimeError(
            f"XGBoost version mismatch: model metadata expects {expected_xgb}, "
            f"runtime has {xgboost.__version__}. Install requirements.txt."
        )
    if lightgbm.__version__ != EXPECTED_LIGHTGBM:
        raise RuntimeError(
            f"LightGBM version mismatch: expected {EXPECTED_LIGHTGBM}, found {lightgbm.__version__}."
        )


class _BoosterState:
    """Placeholder that captures a pickled xgboost.core.Booster's state."""

    def __setstate__(self, state):
        self.state = state


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "xgboost.core" and name == "Booster":
            return _BoosterState
        return super().find_class(module, name)


def _rebuild_booster(raw: bytes) -> xgboost.Booster:
    """Rebuild a Booster from its own serialized Model + Config sections."""
    doc = ubjson.loads(raw)
    booster = xgboost.Booster()
    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "model.json"
        model_path.write_text(json.dumps(doc["Model"]), encoding="utf-8")
        booster.load_model(str(model_path))
    # Only the Model section is loaded. It contains the objective, base_score,
    # feature names/types and all trees, which is everything prediction uses.
    # The Config section is skipped: it holds training-only settings, and its
    # std::mt19937 rng_state text (written by Linux libstdc++) cannot be parsed
    # by MSVC, which is what raises "input stream corrupted" on Windows.
    return booster


def load_lap_time_predictor(path: Path | None = None) -> tuple[LapTimePredictor, str]:
    """Load Objective 2 through its own LapTimePredictor.load().

    Some XGBoost 3.4.1 Windows builds reject the raw booster buffer written on
    Linux/Colab ("input stream corrupted"). In that case the identical booster
    is rebuilt from the bundle's own Model/Config sections and the original
    LapTimePredictor is constructed from the unchanged bundle.
    """
    path = path or (LAYAN_DIR / "xgb_laptime_improved.joblib")
    try:
        return LapTimePredictor.load(str(path)), "LapTimePredictor.load (native)"
    except xgboost.core.XGBoostError:
        with open(path, "rb") as fh:
            bundle = _CompatUnpickler(fh).load()
        model = bundle["model"]
        model._Booster = _rebuild_booster(bytes(model._Booster.state["handle"]))
        predictor = LapTimePredictor(model, bundle["state"], bundle.get("meta"))
        return predictor, "booster rebuilt from the bundle's own Model section (Windows compatibility path)"


def load_all() -> dict:
    meta = json.loads((LAYAN_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    _check_versions(meta)

    with open(REMAS_DIR / "model_lightgbm.pkl", "rb") as fh:
        gbm = pickle.load(fh)

    predictor, xgb_load_path = load_lap_time_predictor()

    # Same warning filters as GA notebook cell 5.4.
    warnings.filterwarnings("once", message=r"Weather_Pressure is outside its training range.*", category=UserWarning)
    warnings.filterwarnings("once", message=r"Some tyre ages exceed the training range.*", category=UserWarning)

    def deg_curve(compound, fp, position_start, race_progress, fresh_tyre, max_tyre_life, weather=None, grand_prix=None):
        # Original Objective 1 function; it has no weather or circuit inputs.
        return degradation_curve(gbm=gbm, fp_long_run_deg=fp, compound=compound, position_start=position_start,
                                 race_progress=race_progress, fresh_tyre=fresh_tyre, max_tyre_life=max_tyre_life)

    return {
        "version": "v1",
        "label": "Original · submitted models",
        "gbm": gbm,
        "gbm_cols": list(GBM_COLS),
        "degradation_curve": degradation_curve,
        "deg_curve": deg_curve,
        "deg_uses_weather": False,
        "predictor": predictor,
        "xgb_meta": meta,
        "xgb_load_path": xgb_load_path,
        "fp_values": pd.read_csv(REMAS_DIR / "circuit_fp_values.csv"),
        "pole_times": pd.read_csv(LAYAN_DIR / "pole_times.csv"),
        "ga_readiness": pd.read_csv(LAYAN_DIR / "ga_readiness.csv"),
        "lgbm_config": json.loads((REMAS_DIR / "objective1_config.json").read_text(encoding="utf-8")),
    }


X1_DIR = PKG_DIR / "x1"


def load_x1(v1: dict) -> dict | None:
    """X1 = original LightGBM + monotone-constrained XGBoost trained in the Objective 2 notebook (§17), installed by training/x1_integration.py.
    Trained only on Jeddah + Silverstone; the original files are not modified."""
    if not (X1_DIR / "xgb_laptime_x1.joblib").exists():
        return None
    predictor, path = load_lap_time_predictor(X1_DIR / "xgb_laptime_x1.joblib")
    return {**v1, "version": "x1", "label": "X1 · monotone XGBoost", "predictor": predictor, "xgb_load_path": path,
            "xgb_meta": json.loads((X1_DIR / "model_metadata_x1.json").read_text(encoding="utf-8")),
            "metrics": json.loads((X1_DIR / "metrics_x1.json").read_text(encoding="utf-8"))}
