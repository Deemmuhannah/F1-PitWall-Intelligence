"""Final-platform test suite (the 10 test areas requested for submission).

Run:  .venv\\Scripts\\python.exe tests\\test_platform.py
Each test prints PASS / FAIL / SKIP with the reason; nothing is reported as passing unless it ran.
The notebook-regression tests are in tests/test_reproduce_notebook.py and are run from here too.
"""

import json
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app import data_service as ds  # noqa: E402
from app.main import ENGINES, SETS, app  # noqa: E402
from app.ga_engine import GA_CONFIG, MAX_TYRE_AGE, RaceContext  # noqa: E402

CLIENT = TestClient(app)
X1_METRICS = SETS["x1"]["metrics"]
NAMES = {"Saudi_Arabian_Grand_Prix": "Jeddah", "British_Grand_Prix": "Silverstone", "Abu_Dhabi_Grand_Prix": "Abu Dhabi"}


class Skip(Exception):
    pass


def ctx(gp, version="x1"):
    pt = SETS["v1"]["pole_times"]
    pole = float(pt.loc[(pt.Year == 2023) & (pt.GrandPrix == gp), "PoleTime"].iloc[0])
    return RaceContext(grand_prix=gp, year=2023, race_laps=ds.CIRCUITS[gp]["race_laps"], pole_time=pole,
                       weather=ds.weather_profile(gp, 2023), pit_stop_penalty=20)


# 1 ------------------------------------------------------------------------------------------------
def test_01_model_loading():
    assert set(SETS) == {"v1", "x1"}, SETS.keys()
    v1, x1 = SETS["v1"], SETS["x1"]
    assert type(v1["gbm"]).__name__ == "LGBMRegressor"
    assert x1["gbm"] is v1["gbm"], "X1 set must reuse the ORIGINAL LightGBM object"
    assert list(v1["gbm"].feature_name_) == v1["gbm_cols"], "LightGBM feature order changed"
    assert x1["predictor"].state["features"] == v1["predictor"].state["features"], "XGBoost feature order differs"
    assert x1["predictor"] is not v1["predictor"], "original XGBoost baseline must stay a separate model"
    assert x1["xgb_meta"]["monotone_constraints"] == {"TyreLife": 1, "LapNumber": -1}
    assert "Abu_Dhabi_Grand_Prix" not in x1["xgb_meta"]["training_circuits"]
    assert ENGINES["x1"].predictor is x1["predictor"], "GA engine for the platform must use X1"
    meta = CLIENT.get("/api/meta").json()
    assert meta["default_version"] == "x1"


# 2 ------------------------------------------------------------------------------------------------
def test_02_lightgbm_predictions():
    M = SETS["x1"]
    fp = ENGINES["x1"].get_fp_long_run_deg("Saudi_Arabian_Grand_Prix", 2023)
    s = M["deg_curve"](compound="MEDIUM", fp=fp, position_start=9, race_progress=0.5, fresh_tyre=1, max_tyre_life=45)
    assert np.allclose(s.head(6).values, [0.090252, 0.090252, 0.090252, 0.092926, 0.108328, 0.158907], atol=1e-6)
    r = CLIENT.post("/api/degradation", json={"grand_prix": "Abu_Dhabi_Grand_Prix", "year": 2025}).json()
    for c in ("SOFT", "MEDIUM", "HARD"):
        v = np.array(r["curves"][c]["deg_delta"])
        assert len(v) == 45 and np.isfinite(v).all()
        assert abs(r["curves"][c]["increment"][0]) < 1e-12
    assert r["uses_weather"] is False


# 3 ------------------------------------------------------------------------------------------------
def test_03_x1_predictions():
    x1 = SETS["x1"]["predictor"]
    v = x1.predict_lap(pole_time=90.0, compound="MEDIUM", tyre_age=5, lap_number=10, race_laps=50, team_qgap=0.0,
                       air_temp=30, track_temp=35, humidity=50, pressure=1013, wind_speed=2)
    assert np.isfinite(v) and 90 < v < 110
    r = CLIENT.post("/api/pace/lap", json={"grand_prix": "Jeddah" if False else "Saudi_Arabian_Grand_Prix",
                                            "compound": "SOFT", "tyre_age": 12, "lap_number": 30}).json()
    assert r["model_version"] == "x1" and 85 < r["lap_time"] < 110
    a = CLIENT.post("/api/pace/age-response", json={"grand_prix": "Saudi_Arabian_Grand_Prix", "lap_number": 30}).json()
    assert a["results"]["x1"]["monotone"] is True
    assert a["results"]["v1"]["monotone"] is False, "documented original behaviour (non-monotonic) should still be visible"
    # out-of-range inputs produce warnings and are NOT modified
    r = CLIENT.post("/api/pace/lap", json={"grand_prix": "Abu_Dhabi_Grand_Prix", "compound": "SOFT", "tyre_age": 35,
                                            "lap_number": 40, "weather": {"air_temp": 26.7, "track_temp": 32.0, "humidity": 51.9,
                                                                         "pressure": 1015.2, "wind_speed": 1.7}}).json()
    p = [w for w in r["weather_checks"] if w["variable"] == "pressure"][0]
    assert p["within"] is False and p["value"] == 1015.2
    assert r["tyre_age_check"]["within"] is False
    assert any("Weather_Pressure" in w for w in r["warnings"]) and any("tyre ages exceed" in w for w in r["warnings"])


# 4 ------------------------------------------------------------------------------------------------
def test_04_hybrid_fitness_no_double_counting():
    for gp in ds.CIRCUITS:
        c = ctx(gp)
        e = ENGINES["x1"]
        h = e.predict_hybrid_stint("MEDIUM", 20, 5, c.race_laps, 2, c.pole_time, c.weather, e.get_fp_long_run_deg(gp, 2023))
        assert np.allclose(h["HybridLapTimes"] - h["XGBoostAgeOneLapTimes"], h["LightGBMDegIncrement"])
        assert abs(h["LightGBMDegIncrement"][0]) < 1e-12
        # the XGBoost part equals X1 queried at TyreLife = 1 for every lap
        table = e._xgb_age_one_table("MEDIUM", c.race_laps, c.pole_time, c.weather, e.predictor.state["qgap_median"])
        assert np.allclose(table[4:24], h["XGBoostAgeOneLapTimes"])
    # notebook regression: original set reproduces §6.26 (4831.83)
    ev = ENGINES["v1"].evaluate_strategy_race_time([("MEDIUM", 11), ("HARD", 11), ("MEDIUM", 12), ("SOFT", 16)],
                                                   ctx("Saudi_Arabian_Grand_Prix"))
    assert abs(ev["EstimatedRaceTime"] - 4831.83) < 0.01


# 5 ------------------------------------------------------------------------------------------------
def test_05_ga_strategy_validation():
    e = ENGINES["x1"]
    ok = e.validate_strategy
    assert ok([("MEDIUM", 25), ("HARD", 25)], 50)[0]
    for bad in ([("MEDIUM", 25), ("HARD", 24)], [("SOFT", 45), ("HARD", 5)], [("MEDIUM", 50)],
                [("MEDIUM", 25), ("MEDIUM", 25)], [("SOFT", 4), ("HARD", 46)]):
        assert not ok(bad, 50)[0], bad
    assert GA_CONFIG == {"population_size": 30, "generations": 50, "crossover_rate": 0.8, "mutation_rate": 0.2,
                         "tournament_size": 3, "elite_count": 2}, "validated GA settings changed"
    r = e.optimise(ctx("British_Grand_Prix"), seed=42)
    assert all(ok(s, 52)[0] for s in r["population"])
    for c, n in r["best_strategy"]:
        assert n <= MAX_TYRE_AGE[c]


# 6 ------------------------------------------------------------------------------------------------
def test_06_api_endpoints():
    assert CLIENT.get("/api/health").json()["status"] == "ok"
    m = CLIENT.get("/api/meta").json()
    assert len(m["circuits"]) == 3 and m["comparison"] is not None
    for gp in ds.CIRCUITS:
        r = CLIENT.get(f"/api/race?grand_prix={gp}&year=2024").json()
        assert r["race_laps"] == ds.CIRCUITS[gp]["race_laps"] and len(r["drivers"]) > 10
    s = CLIENT.post("/api/pace/stint", json={"grand_prix": "British_Grand_Prix", "n_laps": 10}).json()
    assert s["model_version"] == "x1" and all(len(v) == 10 for v in s["predictions"].values())
    a = CLIENT.get("/api/pace/actual-vs-predicted?grand_prix=Abu_Dhabi_Grand_Prix&year=2023&driver=VER").json()
    assert a["model_version"] == "x1" and a["field"]["n"] > 500 and a["is_training_data"] is False
    assert len(a["speeds"]) > 40 and len(a["driver"]["speeds"]) > 40, "speed-trap data per lap (car panel)"
    assert all(set(r) >= {"lap", "st", "fl", "i1", "i2"} for r in a["speeds"]) and "pos" in a["driver"]["speeds"][0]
    ev = CLIENT.post("/api/strategy/evaluate", json={"grand_prix": "Saudi_Arabian_Grand_Prix",
                     "strategies": [[{"compound": "MEDIUM", "laps": 25}, {"compound": "HARD", "laps": 25}], [{"compound": "SOFT", "laps": 50}]]}).json()
    assert ev["results"][0]["valid"] and not ev["results"][1]["valid"]
    o = CLIENT.post("/api/strategy/optimise", json={"grand_prix": "Saudi_Arabian_Grand_Prix"}).json()
    assert o["context"]["model_version"] == "x1" and "assumptions" in o and o["assumptions"]["pit_stop_loss_s"] == 20
    # team-specific mode: inputs from the team's / driver's historical data; team-neutral stays the notebook path
    ts = CLIENT.post("/api/strategy/optimise", json={"grand_prix": "Saudi_Arabian_Grand_Prix", "driver": "LEC", "team": "Ferrari", "team_specific": True}).json()
    f = ts["context"]["team_factors"]
    assert ts["context"]["team_specific"] is True and f["team"] == "Ferrari" and f["wear_stints"] > 10 and 15 < f["pit_loss"] < 30
    assert ts["context"]["pit_stop_penalty"] == f["pit_loss"] and ts["context"]["position_start"] == f["grid"]
    assert o["context"]["team_specific"] is False and o["context"]["team_factors"] is None and o["context"]["pit_stop_penalty"] == 20
    assert CLIENT.get("/api/team-factors?grand_prix=British_Grand_Prix&year=2024&driver=HAM").json()["team"] == "Mercedes"
    ob = CLIENT.post("/api/strategy/optimise", json={"grand_prix": "Saudi_Arabian_Grand_Prix", "model_version": "v1"}).json()
    assert ob["context"]["model_version"] == "v1"
    # invalid inputs -> clean 422, never a crash
    for bad in ({"grand_prix": "Monaco"}, {"grand_prix": "British_Grand_Prix", "compounds": ["SOFT"]},
                {"grand_prix": "British_Grand_Prix", "year": 2019}):
        assert CLIENT.post("/api/strategy/optimise", json=bad).status_code == 422, bad
    assert CLIENT.post("/api/pace/lap", json={"grand_prix": "British_Grand_Prix", "lap_number": 99}).status_code == 422


# 7 ------------------------------------------------------------------------------------------------
def test_07_frontend_backend_integration():
    home, r = CLIENT.get("/"), CLIENT.get("/dashboard")
    assert home.status_code == 200 and "Enter the pit wall" in home.text and 'href="/dashboard"' in home.text, "homepage"
    assert r.status_code == 200 and "F1 Pit Wall Intelligence" in r.text and "pit-banner" in r.text, "dashboard"
    for page in (home, r):
        for asset in re.findall(r'(?:src|href)="(/static/[^"?]+)', page.text):
            assert CLIENT.get(asset).status_code == 200, asset
    js = "\n".join((ROOT / "frontend" / f).read_text(encoding="utf-8") for f in ("app.js", "race.js", "landing.js"))
    routes = {getattr(rt, "path", "") for rt in app.routes}
    used = set(re.findall(r'"(/api/[a-z\-/]+)', js)) | {p.split("?")[0] for p in re.findall(r'`(/api/[a-z\-/]+)\?', js)}
    missing = sorted(u for u in used if u not in routes)
    assert not missing, f"app.js calls endpoints that do not exist: {missing}"
    sys.path.insert(0, str(ROOT / "tests"))
    import check_html
    h = check_html.check()
    assert not h["unclosed"] and not h["mismatched"] and not h["buttons_without_tab"] and not h["ids_missing_for_app_js"], h
    assert h["tabs"] == ["tab-overview", "tab-tyres", "tab-pace", "tab-strategy", "tab-sim", "tab-track"], h["tabs"]
    import shutil
    import subprocess
    node = shutil.which("node")
    if node:  # JavaScript syntax check (a syntax error stops the whole dashboard from running)
        for f in ("app.js", "race.js", "landing.js", "assistant.js", "theme.js"):
            chk = subprocess.run([node, "--check", str(ROOT / "frontend" / f)], capture_output=True, text=True)
            assert chk.returncode == 0, f"{f} syntax error: {chk.stderr}"
    else:
        print("      node not installed: app.js syntax check skipped")


# 8 ------------------------------------------------------------------------------------------------
def test_08_full_startup():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--port", str(port)],
                         cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3).read())
                break
            except Exception:
                if p.poll() is not None:
                    raise AssertionError("server exited: " + p.stderr.read().decode()[-800:])
                time.sleep(1)
        else:
            raise AssertionError("server did not start within 90 s")
        assert h["default"] == "x1"
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/dashboard", timeout=10).read().decode()
        assert "app.js" in page and "race.js" in page and "assistant.js" in page and "theme.js" in page
        assert "/dashboard" in urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10).read().decode()
        print(f"      server started in {time.time() - t0:.1f} s")
    finally:
        p.terminate(); p.wait(timeout=20)


# 9 ------------------------------------------------------------------------------------------------
def test_09_docker_build():
    if not shutil.which("docker"):
        raise Skip("Docker is not installed on this machine — Docker build NOT tested. "
                   "Equivalent Linux check (Python 3.12, pinned requirements, same commands) is done in WSL instead.")
    r = subprocess.run(["docker", "build", "-t", "f1-pitwall-test", "."], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]


# 10 -----------------------------------------------------------------------------------------------
def test_10_regression_vs_final_notebook():
    exp = {(r["Circuit"], r["Model"]): r for r in X1_METRICS["three_circuit"]}
    for gp in ds.CIRCUITS:
        for model, key in (("original", "v1"), ("X1", "x1")):
            r = ENGINES[key].optimise(ctx(gp), seed=42)
            e = exp[(NAMES[gp], model)]
            got = " -> ".join(f"{c}{n}" for c, n in r["best_strategy"])
            assert got == e["Strategy"] and abs(r["best_fitness"] - e["EstimatedRaceTime"]) < 1e-6, (gp, model, got, r["best_fitness"])
    nb = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "tests" / "test_reproduce_notebook.py")],
                        cwd=ROOT, capture_output=True, text=True)
    passed = re.findall(r"PASS (\w+)", nb.stdout)
    print("      notebook regression tests passed:", len(passed), passed)
    assert nb.returncode == 0 and len(passed) == 9, nb.stdout[-1500:] + nb.stderr[-1500:]


if __name__ == "__main__":
    results = []
    for name, fn in [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]:
        t = time.time()
        try:
            fn(); status = "PASS"; info = ""
        except Skip as s:
            status, info = "SKIP", str(s)
        except Exception as e:  # noqa: BLE001
            status, info = "FAIL", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        results.append((name, status, info))
        print(f"{status} {name} ({time.time() - t:.1f}s) {info}")
    print("\nSUMMARY:", {s: sum(1 for _, x, _ in results if x == s) for s in ("PASS", "FAIL", "SKIP")})
    sys.exit(1 if any(x == "FAIL" for _, x, _ in results) else 0)
