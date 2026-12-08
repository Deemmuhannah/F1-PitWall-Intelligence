# F1 Pit Wall Intelligence — Dashboard

An interactive race-strategy platform built on the project's three objectives. Every number on
screen comes from a trained model and the final GA notebook's algorithm.

- **Homepage:** `/` — F1 car hero, recommended strategies, how the models connect.
- **Pit wall:** `/dashboard` — race simulation with live-style strategy calls (**PIT NOW** when the simulated lap
  reaches the GA's pit lap, pit-window and tyre-wear warnings, strategy-change alerts), Strategy Lab, Tyre
  Intelligence, Race Pace, Strategy Simulator, Track & Weather. The race is a **simulation on historical
  2023–2025 inputs**, not a live feed; see `docs/FINAL_PLATFORM.md` for exactly how each call is computed.
- **Team-specific strategy:** select a driver and the GA uses that team's and driver's historical data (qualifying
  pace and position, tyre wear vs the field, measured pit-stop loss) as inputs to the unchanged models; with no
  driver it is the notebook's team-neutral strategy. Details and limitations: `docs/FINAL_PLATFORM.md`.

**Final model stack**

| Objective | Final model | Files (`backend/model_packages/`) |
|---|---|---|
| 1 · Tyre degradation | **Original LightGBM** (unchanged) | `remas/`: byte-identical to `Remas_Integration.zip` |
| 2 · Lap time | **X1 · monotonic XGBoost**, trained in the Objective 2 notebook (§17) | `x1/`: model and booster JSON byte-identical to `training/notebook_exports/F1_LapTime_X1_Model.zip`, plus metadata and evaluation results |
| 2 · baseline | Original XGBoost (unchanged; not shown in the dashboard; available through the API as `model_version=v1` and used by the tests) | `layan/`: byte-identical to `F1_LapTime_Final_Model-6.zip` |
| 3 · Strategy | **Genetic Algorithm** using LightGBM + X1 (Objective 3 notebook §6.11–6.36 and §17; settings unchanged) | `backend/app/ga_engine.py` |
| Data | FastF1 2023–2025, Jeddah / Silverstone / Abu Dhabi | `backend/data/laps_with_weather/` (45 CSVs) |

**Development notebooks** (in this folder, next to this README; one per objective, all outputs saved):

| Notebook | What it contains |
|---|---|
| `Objective1_Tyre_Degradation_LightGBM_FINAL.ipynb` | The original LightGBM notebook, unchanged except for a setup note, a pinned `lightgbm==4.6.0` install and a more robust data-ZIP selection |
| `Objective2_LapTime_XGBoost_X1_FINAL.ipynb` | The original XGBoost notebook (baseline), plus **§17: X1 development, training, evaluation, comparison and export** (`F1_LapTime_X1_Model.zip`) |
| `Objective3_GA_Strategy_LightGBM_X1_FINAL.ipynb` | The original GA notebook (original results preserved), plus **§17: the GA fitness function switched to LightGBM + X1**, three-circuit and five-seed X1 GA runs, and original-vs-final comparison (`F1_PitWall_Final_GA_X1_Outputs.zip`) |

Each notebook runs on its own in Google Colab; the uploads it needs are listed in its first cell.
Changes to the original notebooks are tagged `f1-final-added` / `f1-final-modified` in the cell
metadata. `training/build_final_notebooks.py` builds them from the original notebooks.

**Documentation:** start with `docs/TECHNICAL_HANDOVER.md`, which covers the architecture, models,
data, GA, results, installation and limitations. Then:
- `docs/FINAL_TEST_REPORT.md`: acceptance tests; raw logs in `docs/test_logs/`.
- `docs/architecture.png`: architecture diagram.
- `docs/screenshots/`: screenshots of the dashboard.
- `docs/FINAL_PLATFORM.md`: dashboard sections and change log.
- `docs/PHASE1_AUDIT.md`, `docs/PHASE2_3_RESULTS.md`, `docs/PHASE5_X1_INTEGRATION.md`: model work.

## Package contents (`F1_PitWall_Dashboard.zip`)

| Path | Contents |
|---|---|
| `Objective1_…_FINAL.ipynb`, `Objective2_…_FINAL.ipynb`, `Objective3_…_FINAL.ipynb` | The three development notebooks |
| `README.md`, `requirements*.txt`, `start.bat` / `start.ps1`, `Dockerfile`, `index.py` (Vercel entry point) | Setup and running |
| `backend/` | FastAPI app, model packages (`remas/` LightGBM, `x1/` X1, `layan/` original XGBoost baseline), race data (45 CSVs) |
| `frontend/` | Homepage (`landing.*`) and pit-wall dashboard (`index.html`, `app.js`, `race.js`, `assistant.js`, `styles.css`) |
| `model_comparison/` | Final model comparison and evaluation notebook for the three objectives, and its exported result tables (`F1_Model_Comparison_Results.zip`, 15 CSVs) |
| `training/` | Audit / phase / integration scripts, `results/`, `notebook_exports/` (X1 model ZIP and GA results ZIP exported by the notebooks), `build_final_notebooks.py` |
| `tests/` | Platform, consistency, notebook-regression, HTML and live-site tests |
| `docs/` | Technical handover, final test report (QA) and logs, phase reports, architecture diagram, screenshots |
| `presentation/` | Final defense slides (`F1 PitWall Intelligence - FINAL DEFENSE.pptx`) |

Not in the package (kept as backups on the development PC): the original notebooks before the
updates, the superseded merged notebooks, and the previously separately trained X1.

## Installation and running

**Requirements:** Python 3.12, plus the packages pinned in `requirements.txt` (LightGBM 4.6.0 and
XGBoost 3.4.1, the versions the models were built with). The browser needs internet access for the
Chart.js and font CDNs.

| Method | How | Then open |
|---|---|---|
| Windows (one click) | double-click `start.bat` (or run `.\start.ps1`) | http://localhost:8000 (pit wall: /dashboard) |
| Any OS | `python -m venv .venv`, `pip install -r requirements.txt`, `python -m uvicorn app.main:app --app-dir backend --port 8000` | http://localhost:8000 |
| Docker (tested with Docker Engine in WSL Ubuntu) | `docker build -t f1-pitwall .` then `docker run -p 7860:7860 f1-pitwall` | http://localhost:7860 |
| Live (already deployed) | — | https://f1-pitwall-intelligence.vercel.app |

The first request after the server has been idle takes a few seconds while the models load.

## Testing

```powershell
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe tests\test_platform.py          # 10 acceptance areas, incl. notebook regression
.\.venv\Scripts\python.exe tests\verify_consistency.py     # dashboard vs the three notebooks (31 checks)
.\.venv\Scripts\python.exe tests\live_check.py             # against the live site (17 checks)
```

**Status (29 Nov 2026)** — details in `docs/FINAL_TEST_REPORT.md`:

| Check | Result |
|---|---|
| Three notebooks, fresh top-to-bottom run (Colab-like Linux environment) | 0 errors; original outputs reproduced |
| Platform tests, Windows and Linux (run from this ZIP) | 9 PASS, 0 FAIL (Docker item tested separately) |
| Consistency with the notebooks | 31/31 PASS (Windows) |
| Live site | 17/17 PASS |
| Docker image built from this ZIP and run | PASS (17/17 API checks against the container) |
| Browser user journey, all 3 circuits, local, live and Docker | PASS |

**Not tested:**
- **Running the notebooks in Google Colab itself:** they ran end-to-end in a Colab-like environment.
- **Firefox, Safari and real mobile devices:** Chromium was tested.

## The development notebooks reproduce these results

`tests/test_reproduce_notebook.py` and `tests/verify_consistency.py` check the backend against the
Objective 3 notebook's saved results and exports:

| Check | GA notebook | Backend |
|---|---|---|
| LightGBM `degradation_curve`, Jeddah 2023 Medium | 0.090252, …, 0.158907 | identical |
| Original XGBoost `predict_lap` (§5.5) | 96.57807922363281 | identical (bit-exact) |
| Hybrid evaluator, test strategy (§6.26) | 4831.83 s | identical |
| Fixed baselines (§11.1) | 4797.2004 / 4861.0842 / 5292.5122 | identical |
| Original GA (LightGBM + original XGBoost), seed 42 | Jeddah M19 → H31 4794.557 · Silverstone M19 → H33 4860.419 · Abu Dhabi S23 → H35 5289.955 | identical |
| **Final GA (LightGBM + X1)**, seed 42 (§17.4) | Jeddah M20 → H30 4792.915 · Silverstone M22 → H30 4860.671 · Abu Dhabi S23 → H35 5286.428 | identical |
| Final GA, five seeds 11/23/37/51/73 (§17.5) | Jeddah M19 → H31 (5/5) · Silverstone M21 → H31 (4/5) · Abu Dhabi S26 → H32 (2/5; spread 0.05 s) | identical (15/15 runs) |

Race-time totals from different lap-time models are each model's own estimate, not a measure of
which model is better. The earlier table in the project brief (e.g. Jeddah "Medium 34 / Soft 16,
4783.36 s") came from an older GA version.

## Architecture

![Architecture](docs/architecture.png)

```
frontend/ (HTML + Chart.js)  ──HTTP/JSON──▶  backend/app/main.py (FastAPI)
                                               ├─ model_loader.py   loads original LightGBM, X1 and the original XGBoost baseline
                                               ├─ ga_engine.py      notebook GA + hybrid evaluator (uses X1)
                                               └─ data_service.py   weather profiles, pole/qualifying gaps, clean laps
```

| Endpoint | What runs |
|---|---|
| `GET /api/health`, `GET /api/meta` | Status; model metadata, features, GA config, circuits, X1 comparison results |
| `GET /api/race` | Historical race context (weather profile, pole, drivers, team qualifying gaps) |
| `POST /api/degradation` | LightGBM `degradation_curve()` |
| `POST /api/pace/lap` | X1 `predict_lap()` with out-of-range warnings |
| `POST /api/pace/stint` | X1 `predict_stint()` for each compound |
| `POST /api/pace/age-response` | Original XGBoost vs X1 at a fixed lap (comparison) |
| `GET /api/pace/actual-vs-predicted` | X1 `predict_batch()` on clean race laps |
| `POST /api/strategy/evaluate` | Hybrid evaluator on user-built strategies |
| `POST /api/strategy/optimise` | Full GA run (seeded, as in the notebook) plus the fitness assumptions used |

Every model endpoint uses X1 by default, and the dashboard uses only X1. `model_version=v1` selects
the original XGBoost baseline through the API (used by the tests to check the original results).

**How the objectives connect (notebook §6.25):**
- Each lap time is X1's prediction at TyreLife = 1, plus the LightGBM increment
  `DegDelta(age) − DegDelta(1)`. Tyre wear is therefore counted once.
- Race time = sum of the laps + stops × pit loss (default 20 s).

## Integration decisions to be aware of

1. **The LightGBM model has no weather inputs.** The exported `degradation_curve()` uses
   TyreLife, compound, FP_LongRunDeg, FreshTyre, RaceProgress and Position_start.
   Weather only affects the lap-time model, and the dashboard says so.
2. **Loading the original XGBoost on Windows.** XGBoost 3.4.1 on Windows can't read the original
   booster saved in Colab ("input stream corrupted"), because of the training random-number state
   Linux writes. `model_loader.py` rebuilds the booster from the bundle's own `Model` section, and
   its predictions are bit-identical to the notebook. On Linux the normal `LapTimePredictor.load()`
   path is used.
3. **GA speed-up without changing results.** Fitness values and per-race lap-time tables are
   cached. They are deterministic and use no random numbers, so the GA follows the same path as the
   notebook; a run takes a few seconds.
4. **Notebook defaults kept:**
   - pit loss 20 s;
   - LightGBM grid position 9;
   - team-neutral qualifying gap (model median);
   - degradation multiplier 1.0 (1.5 / 2.0 are scenario options from notebook §13);
   - all three compounds allowed.
5. **Model limitations shown in the UI:**
   - LightGBM under-predicts tyre wear at the unseen Abu Dhabi circuit.
   - X1's tyre-age effect points the right way but is weak; compound effects are close to zero.
   - Abu Dhabi air pressure is outside the training range, which raises a warning; values are
     never changed.
   - The pit loss is an assumption (measured values are about 20–23 s;
     `training/results/pit_loss_per_circuit.csv`).
   - Dry races only.

An earlier experiment trained on all three circuits, including Abu Dhabi, was **retired** and is not
in this package, because Abu Dhabi would then no longer be an unseen test.

This is a model-driven simulation and analysis tool, not a live telemetry feed.
