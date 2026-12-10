# Formula One PitWall Intelligence

An interactive Formula One race-strategy dashboard. It predicts tyre degradation and lap times with
machine-learning models, and finds the best pit-stop strategy with a genetic algorithm.

**Live site:** https://f1-pitwall-intelligence.vercel.app

![Homepage](screenshots/00_homepage.png)

## Features

- **Homepage** (`/`): recommended strategies and how the models connect.
- **Pit wall** (`/dashboard`):
  - **Race Control:** a race simulation with pit-stop calls and tyre-wear warnings.
  - **Strategy Lab**, **Tyre Intelligence** and **Race Pace** pages.
  - **Strategy Simulator:** build your own strategies and compare their race times.
  - **Track & Weather.**
- **Team-specific strategy:** pick a driver, and the strategy uses that team's and driver's
  historical data.

The race is a simulation on historical 2023–2025 data, not a live feed.

## Screenshots

| Race Control | PIT NOW alert |
|---|---|
| ![Race Control](screenshots/01_race_control.png) | ![PIT NOW alert](screenshots/01_race_control_pit_now.png) |

| Strategy Lab | Tyre Intelligence |
|---|---|
| ![Strategy Lab](screenshots/02_strategy_lab.png) | ![Tyre Intelligence](screenshots/03_tyre_intelligence.png) |

| Race Pace | Strategy Simulator |
|---|---|
| ![Race Pace](screenshots/04_race_pace.png) | ![Strategy Simulator](screenshots/05_strategy_simulator.png) |

| Track & Weather | Mobile |
|---|---|
| ![Track & Weather](screenshots/06_track_weather.png) | <img src="screenshots/07_mobile_homepage.png" alt="Mobile homepage" width="200"> |

## Models

| Objective | Model |
|---|---|
| 1 · Tyre degradation | LightGBM |
| 2 · Lap time | Monotonic XGBoost (X1) |
| 3 · Pit-stop strategy | Genetic algorithm using both models |
| Data | FastF1 2023–2025: Jeddah, Silverstone and Abu Dhabi |

Each lap time is X1's prediction for a fresh tyre plus the LightGBM tyre-wear increase. Race time
is the sum of the laps plus the pit-stop time loss (20 s by default).

The three notebooks in the root folder (`Objective1_…`, `Objective2_…`, `Objective3_…`) train and
evaluate the models. Each one runs in Google Colab.

## Project structure

| Path | Contents |
|---|---|
| `backend/` | FastAPI app, trained models and race data |
| `frontend/` | Homepage and dashboard (HTML, CSS, JavaScript, Chart.js) |
| `training/` | Training and integration scripts, results and notebook exports |
| `screenshots/` | Screenshots of the website |
| `tests/` | Platform, consistency and live-site tests |
| `Objective*_FINAL.ipynb` | The three development notebooks |
| `index.py` | Vercel entry point |

## Running locally

Requirements: Python 3.12.

**Windows:** double-click `start.bat`, then open http://localhost:8000.

**Any OS:**

```bash
python -m venv .venv
pip install -r requirements.txt
python -m uvicorn app.main:app --app-dir backend --port 8000
```

Then open http://localhost:8000 (dashboard at `/dashboard`).

**Docker:**

```bash
docker build -t f1-pitwall .
docker run -p 7860:7860 f1-pitwall
```

Then open http://localhost:7860.

## Tests

```bash
pip install httpx nbformat nbconvert ipykernel matplotlib
python tests/test_platform.py
python tests/verify_consistency.py
python tests/live_check.py
```

## API

| Endpoint | Description |
|---|---|
| `GET /api/health`, `GET /api/meta` | Status and model information |
| `GET /api/race` | Race data: weather, pole time, drivers |
| `POST /api/degradation` | Tyre degradation curve (LightGBM) |
| `POST /api/pace/lap`, `POST /api/pace/stint` | Lap-time predictions (X1) |
| `POST /api/strategy/evaluate` | Race time for user-built strategies |
| `POST /api/strategy/optimise` | Best strategy from the genetic algorithm |

## License

© 2026 Deem Almuhanna. All rights reserved.

This code is shared for viewing only. You may not copy, modify, distribute or sell it without written permission.
