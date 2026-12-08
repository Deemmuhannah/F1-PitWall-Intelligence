"""Check that the dashboard backend reproduces the final GA notebook's printed results.

Run from the project root:
    .venv\\Scripts\\python.exe -m pytest tests -q
or directly:
    .venv\\Scripts\\python.exe tests\\test_reproduce_notebook.py
"""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app import data_service as ds  # noqa: E402
from app.ga_engine import GA_CONFIG, RaceContext, StrategyEngine  # noqa: E402
from app.model_loader import load_all  # noqa: E402

MODELS = load_all()
ENGINE = StrategyEngine(MODELS)


def ctx_for(gp, year=2023, penalty=20):
    pole = MODELS["pole_times"]
    pole_time = float(pole.loc[(pole.Year == year) & (pole.GrandPrix == gp), "PoleTime"].iloc[0])
    return RaceContext(grand_prix=gp, year=year, race_laps=ds.CIRCUITS[gp]["race_laps"],
                       pole_time=pole_time, weather=ds.weather_profile(gp, year), pit_stop_penalty=penalty)


def test_lightgbm_degradation_curve():
    # Notebook 4.3: Jeddah 2023, MEDIUM, position 9, progress 0.5
    fp = ENGINE.get_fp_long_run_deg("Saudi_Arabian_Grand_Prix", 2023)
    s = MODELS["degradation_curve"](MODELS["gbm"], fp, "MEDIUM", 9, 0.50, 1, 45)
    assert np.allclose(s.head(6).values, [0.090252, 0.090252, 0.090252, 0.092926, 0.108328, 0.158907], atol=1e-6)


def test_xgboost_predict_lap():
    # Notebook 5.5
    v = MODELS["predictor"].predict_lap(pole_time=90.0, compound="MEDIUM", tyre_age=5, lap_number=10,
                                        race_laps=50, stint=1, team_qgap=0.0, air_temp=30, track_temp=35,
                                        humidity=50, pressure=1013, wind_speed=2, fresh_tyre=True)
    assert abs(v - 96.57807922363281) < 1e-9


def test_weather_profiles():
    # Notebook 6.9 / 6.41 / 6.47
    j = ds.weather_profile("Saudi_Arabian_Grand_Prix", 2023)
    assert abs(j["air_temp"] - 26.147826) < 1e-5 and abs(j["pressure"] - 1011.071050) < 1e-5
    s = ds.weather_profile("British_Grand_Prix", 2023)
    assert abs(s["track_temp"] - 29.817) < 1e-3 and abs(s["wind_speed"] - 2.528) < 1e-3
    a = ds.weather_profile("Abu_Dhabi_Grand_Prix", 2023)
    assert abs(a["pressure"] - 1015.157) < 1e-3


def test_hybrid_evaluator():
    # Notebook 6.26 and 6.27.2
    ctx = ctx_for("Saudi_Arabian_Grand_Prix", penalty=20)
    r = ENGINE.evaluate_strategy_race_time([("MEDIUM", 11), ("HARD", 11), ("MEDIUM", 12), ("SOFT", 16)], ctx)
    assert abs(r["EstimatedRaceTime"] - 4831.83) < 0.01
    h = ENGINE.predict_hybrid_stint("MEDIUM", 10, 1, 50, 1, ctx.pole_time, ctx.weather,
                                    ENGINE.get_fp_long_run_deg("Saudi_Arabian_Grand_Prix", 2023))
    assert abs(h["XGBoostAgeOneLapTimes"].sum() - 961.9465) < 1e-3
    assert abs(h["LightGBMDegIncrement"].sum() - 0.6779) < 1e-3


def test_fixed_baselines():
    # Notebook 11.1
    expected = {"Saudi_Arabian_Grand_Prix": 4797.2004, "British_Grand_Prix": 4861.0842,
                "Abu_Dhabi_Grand_Prix": 5292.5122}
    from app.ga_engine import FIXED_BASELINE_STRATEGIES
    for gp, t in expected.items():
        r = ENGINE.evaluate_strategy_race_time(FIXED_BASELINE_STRATEGIES[gp], ctx_for(gp))
        assert abs(r["EstimatedRaceTime"] - t) < 1e-3, (gp, r["EstimatedRaceTime"])


def test_ga_jeddah():
    # Notebook 6.33 + 6.37: seed, population, reseed, run
    ctx = ctx_for("Saudi_Arabian_Grand_Prix")
    random.seed(42); np.random.seed(42)
    pop = [ENGINE.generate_random_strategy(50) for _ in range(GA_CONFIG["population_size"])]
    random.seed(42); np.random.seed(42)
    best, fit, *_ = ENGINE.run_genetic_algorithm(pop, ctx, GA_CONFIG)
    assert best == [("MEDIUM", 19), ("HARD", 31)], best
    assert abs(fit - 4794.556866) < 1e-5, fit


def test_ga_silverstone_and_abu_dhabi():
    # Notebook 6.43 / 6.49: seed, population, run  (== StrategyEngine.optimise)
    s = ENGINE.optimise(ctx_for("British_Grand_Prix"), seed=42)
    assert s["best_strategy"] == [("MEDIUM", 19), ("HARD", 33)], s["best_strategy"]
    assert abs(s["best_fitness"] - 4860.419339) < 1e-5
    a = ENGINE.optimise(ctx_for("Abu_Dhabi_Grand_Prix"), seed=42)
    assert a["best_strategy"] == [("SOFT", 23), ("HARD", 35)], a["best_strategy"]
    assert abs(a["best_fitness"] - 5289.955114) < 1e-5


def test_original_files_untouched():
    import hashlib
    import zipfile
    for z, d in [(Path.home() / "Downloads" / "Telegram Desktop" / "F1_LapTime_Final_Model-6.zip", "layan"),
                 (Path.home() / "Downloads" / "Remas_Integration.zip", "remas")]:
        if not z.exists():
            return  # source ZIPs only exist on the development PC
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            if n.endswith("/") or "__pycache__" in n:
                continue
            p = Path(__file__).resolve().parents[1] / "backend" / "model_packages" / d / Path(n).name
            assert hashlib.sha256(zf.read(n)).hexdigest() == hashlib.sha256(p.read_bytes()).hexdigest(), p


def test_x1_model():
    from app.model_loader import load_x1
    x1 = load_x1(MODELS)
    assert x1 is not None, "X1 not installed: run training/x1_integration.py"
    m = x1["metrics"]
    assert all(m["sanity_checks"].values())
    assert m["transfer_score"]["difference"] <= 0.03
    assert x1["predictor"].state["features"] == MODELS["predictor"].state["features"]
    assert "Abu_Dhabi_Grand_Prix" not in x1["xgb_meta"]["training_circuits"]
    eng = StrategyEngine(x1)
    expected = {r["Circuit"]: r for r in m["three_circuit"] if r["Model"] == "X1"}
    names = {"Saudi_Arabian_Grand_Prix": "Jeddah", "British_Grand_Prix": "Silverstone", "Abu_Dhabi_Grand_Prix": "Abu Dhabi"}
    for gp in ds.CIRCUITS:
        r = eng.optimise(ctx_for(gp), seed=42)
        assert abs(r["best_fitness"] - expected[names[gp]]["EstimatedRaceTime"]) < 1e-6


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print(f"PASS {name}  ({time.time() - t:.1f}s)")
