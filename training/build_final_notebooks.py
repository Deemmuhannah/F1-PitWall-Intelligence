"""Build the three final development notebooks (one per objective) from the original notebooks.

The originals (backed up in backups/original_notebooks_2026-11-29/) are read, never written. Every original
cell is kept with its code, Markdown and saved outputs. Changes are limited to:

* cells tagged ``f1-final-added``    - new cells (final-configuration notes, setup checks, X1 sections);
* cells tagged ``f1-final-modified`` - original setup cells changed only to pin package versions / pick the
  right uploaded ZIP (listed in MODIFIED below, with the reason).

Run:  python training/build_final_notebooks.py            -> writes the three *_FINAL.ipynb into the project root (new cells unexecuted)
      python training/build_final_notebooks.py --merge DIR -> copies the outputs of the added/modified cells from
                                                              the executed copies in DIR (verification run)
"""

import copy
import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "backups" / "original_notebooks_2026-11-29"
OUT = ROOT                      # final notebooks sit in the project root (next to README.md)
ORIG = {
    1: SRC / "Objective1_Tyre_Degradation_Complete_last_.ipynb",
    2: SRC / "F1_LapTime_XGBoost_FINAL_Submission-4.ipynb",
    3: SRC / "F1_PitWall_Intelligence_FINAL_FINAL_FINAL.ipynb",
}
FINAL = {
    1: OUT / "Objective1_Tyre_Degradation_LightGBM_FINAL.ipynb",
    2: OUT / "Objective2_LapTime_XGBoost_X1_FINAL.ipynb",
    3: OUT / "Objective3_GA_Strategy_LightGBM_X1_FINAL.ipynb",
}
ADDED, MODIFIED = "f1-final-added", "f1-final-modified"


def _cell(kind, text, tag):
    c = {"cell_type": kind, "id": "f1final-" + uuid.uuid4().hex[:10], "metadata": {"tags": [tag]}, "source": text}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def md(text):
    return _cell("markdown", text.strip("\n"), ADDED)


def code(text):
    return _cell("code", text.strip("\n"), ADDED)


def modify(cell, new_source, reason):
    c = copy.deepcopy(cell)
    c["source"] = new_source.strip("\n")
    c.setdefault("metadata", {}).setdefault("tags", []).append(MODIFIED)
    c["metadata"]["f1_final_change"] = reason
    c["outputs"], c["execution_count"] = [], None
    return c


def patch(cell, old, new, reason):
    """Minimal in-place fix of an original cell (exact substring replacement)."""
    text = src(cell)
    assert text.count(old) == 1, f"patch target not found exactly once: {old!r}"
    return modify(cell, text.replace(old, new), reason)


def src(cell):
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def load(n):
    nb = json.loads(ORIG[n].read_text(encoding="utf-8"))
    for c in nb["cells"]:
        c.setdefault("id", "orig-" + uuid.uuid4().hex[:10])
        # nbformat 4.5: 'stream' outputs may not carry 'metadata' (10 such outputs in the GA notebook, empty tags)
        for o in c.get("outputs", []) if c["cell_type"] == "code" else []:
            if o.get("output_type") == "stream":
                o.pop("metadata", None)
    return nb


FINAL_CONFIG_TABLE = """
| Objective | Final model | Notebook |
|---|---|---|
| 1 · Tyre degradation | **Original LightGBM** (unchanged) | `Objective1_Tyre_Degradation_LightGBM_FINAL.ipynb` |
| 2 · Lap time | **X1 · Monotonic XGBoost** (selected); regular XGBoost kept as the **baseline** | `Objective2_LapTime_XGBoost_X1_FINAL.ipynb` |
| 3 · Strategy | **Original Genetic Algorithm** (settings unchanged) using **LightGBM + X1** | `Objective3_GA_Strategy_LightGBM_X1_FINAL.ipynb` |
"""

OUTPUTS_NOTE = (
    "**About the saved outputs.** Cells from the original notebook keep the outputs of the original Google Colab "
    "run. Cells tagged `f1-final-added` / `f1-final-modified` were executed in the end-to-end verification run "
    "(fresh Linux environment, Python 3.12, `lightgbm==4.6.0`, `xgboost==3.4.1`; the whole notebook was run top to "
    "bottom), and their outputs come from that run."
)


# =====================================================================================================
# Notebook 1 — LightGBM tyre degradation (model unchanged; setup only)
# =====================================================================================================
def build_nb1():
    nb = load(1)
    cells = nb["cells"]
    assert src(cells[2]).startswith("import zipfile, glob"), "unexpected Objective 1 setup cell"
    note = md(f"""
## Final project configuration (update, 2026-11-29)

{FINAL_CONFIG_TABLE}
**This notebook is the original Objective 1 notebook. The LightGBM model, its target, features, tuning, Abu Dhabi
evaluation and exports are unchanged.** Only the setup was updated so the notebook reproduces independently:

1. a package cell pins `lightgbm==4.6.0` (the version the saved model and the GA notebook use);
2. the dataset-extraction cell now picks the dataset ZIP by name (`F1_Pitwall_Clean_2023_2025.zip`) instead of the
   first ZIP found in `/content`.

**How to run (Google Colab):** upload `F1_Pitwall_Clean_2023_2025.zip` to `/content`, then *Runtime → Run all*.
The LightGBM model exported here is the one loaded by the Objective 3 GA notebook (`Remas_Integration.zip`).

{OUTPUTS_NOTE}
""")
    pip = code("""
# Package versions used by the final platform (installed before LightGBM is imported).
%pip -q install lightgbm==4.6.0

import importlib.metadata as package_metadata
print("LightGBM:", package_metadata.version("lightgbm"))
""")
    extract = modify(cells[2], """
import zipfile, glob
zips = glob.glob("/content/*.zip")
print("Zip files found:", zips)
# Prefer the project dataset archive if several ZIPs were uploaded.
data_zips = [z for z in zips if "pitwall_clean" in z.lower()] or [z for z in zips if "pitwall" in z.lower()] or zips
assert data_zips, "Upload F1_Pitwall_Clean_2023_2025.zip to /content first."
zipfile.ZipFile(sorted(data_zips)[0]).extractall("/content/data")
print(glob.glob("/content/data/**/laps_with_weather", recursive=True))
""", "Select the dataset ZIP by name instead of zips[0] (several ZIPs may be uploaded).")
    nb["cells"] = [cells[0], note, cells[1], pip, extract, *cells[3:]]
    return nb


# =====================================================================================================
# Notebook 2 — XGBoost lap time + X1 Monotonic XGBoost
# =====================================================================================================
NB2_X1 = [
    md("""
---

# 17. Final Model Update — X1 Monotonic XGBoost (selected final lap-time model)

Sections 1–16 above are the **original regular XGBoost** development, unchanged with their original outputs. That
model is **kept as the baseline**. Sections 11.5 and 12.3 showed its weakness for strategy use: the tyre-age response
is weak and not physically consistent (an older tyre can be predicted *faster*).

**X1 changes one thing.** It uses the same data, the same split, the same 11 features, the same preprocessing
(`core.fit_state` / `core.build_features`), the same Delta-to-pole target and the **same selected hyper-parameters**
(`SELECTED_PARAMS`), and adds XGBoost **monotonic constraints**:

| Feature | Constraint | Meaning |
|---|---|---|
| `TyreLife` | `+1` | an older tyre is never predicted faster (all else equal) |
| `LapNumber` | `−1` | a later lap (less fuel) is never predicted slower (all else equal) |
| all other features | `0` | unconstrained |

**Protocol (no leakage).** Selection evidence uses the development circuits only (17.2: cross-circuit transfer score
and the 2025 validation season). Yas Marina (Abu Dhabi) is not used to choose X1; it is evaluated **once** (17.4), as
for the regular model. **X1 is selected for physical consistency, not because it is claimed to be more accurate.**

Every cell below trains or evaluates a model in this notebook — nothing is loaded from a pre-trained X1 file.
"""),
    code("""
# ============================================================
# 17.1 — Define X1 (selected configuration + monotonic constraints)
# ============================================================
assert "final_state" in globals() and "SELECTED_PARAMS" in globals(), "Run Sections 1-13 first."

X1_MONOTONE = {"TyreLife": 1, "LapNumber": -1}
X1_FEATURES = list(final_state["features"])
assert set(X1_MONOTONE).issubset(X1_FEATURES), "Constrained features missing from the feature set."

# XGBoost expects one constraint per feature, in feature order.
X1_CONSTRAINTS = "(" + ",".join(str(X1_MONOTONE.get(f, 0)) for f in X1_FEATURES) + ")"
X1_PARAMS = {**SELECTED_PARAMS, "monotone_constraints": X1_CONSTRAINTS}


def make_x1():
    \"\"\"The selected regular XGBoost (make_xgb + SELECTED_PARAMS) plus monotonic constraints.\"\"\"
    return make_xgb(**X1_PARAMS)


_regular_params = make_xgb(**SELECTED_PARAMS).get_params()
_x1_params = make_x1().get_params()
assert {k: v for k, v in _x1_params.items() if k != "monotone_constraints"} == {
    k: v for k, v in _regular_params.items() if k != "monotone_constraints"
}, "X1 must differ from the regular model only by its monotonic constraints."

print("X1 MONOTONIC XGBOOST — DEFINITION")
print("=" * 60)
display(pd.DataFrame({
    "Feature": X1_FEATURES,
    "MonotoneConstraint": [X1_MONOTONE.get(f, 0) for f in X1_FEATURES],
}))
print("monotone_constraints =", X1_CONSTRAINTS)
print("Hyper-parameters identical to the regular selected XGBoost:", True)
"""),
    code("""
# ============================================================
# 17.2 — Development evidence (no Yas Marina): transfer score and 2025 validation
# ============================================================
# Same selection folds as Sections 8-9 (leave-one-circuit-out + leave-one-event-out, 2023-2024 only).
x1_summary, x1_folds = evaluate_config(
    target=SELECTED_TARGET,
    team_mode=SELECTED_TEAM_MODE,
    drop=SELECTED_DROP,
    params=X1_PARAMS,
    return_folds=True,
)
transfer_comparison = pd.DataFrame([
    {"Model": "Regular XGBoost (baseline)", **{k: selected_summary[k] for k in ["LOCO_MAE", "LOEO_MAE", "TransferScore"]}},
    {"Model": "X1 Monotonic XGBoost", **{k: x1_summary[k] for k in ["LOCO_MAE", "LOEO_MAE", "TransferScore"]}},
])
transfer_diff = x1_summary["TransferScore"] - selected_summary["TransferScore"]
x1_within_tolerance = bool(transfer_diff <= SELECTION_TOL)

print("DEVELOPMENT CROSS-VALIDATION (2023-2024, Jeddah + Silverstone)")
display(x1_folds.round(4))
display(transfer_comparison.round(4))
print(f"Transfer-score difference (X1 - regular): {transfer_diff:+.4f} s "
      f"(tolerance {SELECTION_TOL} s) -> within tolerance: {x1_within_tolerance}")

# Protocol A: train 2023-2024, validate on the 2025 season (development circuits only).
train_dry_x1 = rows_for("train", scope="dry")
val_dry_x1 = rows_for("val", scope="dry")
x1_model_a, x1_state_a = fit_config(
    train_dry_x1, scope="dry", team_mode=SELECTED_TEAM_MODE,
    model_factory=make_x1, target=SELECTED_TARGET, drop=SELECTED_DROP,
)
regular_model_a, regular_state_a = protocol_a_models["XGBoost"]
protocol_a_x1 = pd.DataFrame([
    {"Split": split, "Model": name, **score_df(m, s, frame)}
    for split, frame in [("Train", train_dry_x1), ("Validation 2025", val_dry_x1)]
    for name, (m, s) in [("Regular XGBoost (baseline)", (regular_model_a, regular_state_a)),
                         ("X1 Monotonic XGBoost", (x1_model_a, x1_state_a))]
])
print("\\nPROTOCOL A — TRAIN 2023-2024, VALIDATE 2025")
display(protocol_a_x1[["Split", "Model", "MAE", "RMSE", "R2", "Bias", "n"]].round(4))
print("No Yas Marina data used in 17.2.")
"""),
    code("""
# ============================================================
# 17.3 — Train the final X1 model (Protocol B: all development data 2023-2025)
# ============================================================
# Same training set as the final regular model (Section 10, Protocol B): Jeddah + Silverstone dry laps 2023-2025.
dev_dry_x1 = pd.concat([rows_for("train", scope="dry"), rows_for("val", scope="dry")], ignore_index=True)
test_dry_x1 = rows_for("test", scope="dry")
assert TEST_CIRCUIT not in set(dev_dry_x1["GrandPrix"]), "Yas Marina must not be in the X1 training data."
assert set(test_dry_x1["GrandPrix"]) == {TEST_CIRCUIT}

x1_model, x1_state = fit_config(
    dev_dry_x1, scope="dry", team_mode=SELECTED_TEAM_MODE,
    model_factory=make_x1, target=SELECTED_TARGET, drop=SELECTED_DROP,
)
assert list(x1_state["features"]) == list(final_state["features"]), "X1 feature set differs from the regular model."
assert x1_model.get_params()["monotone_constraints"] == X1_CONSTRAINTS

print("FINAL X1 MODEL TRAINED")
print("Training laps:", len(dev_dry_x1), "| circuits:", sorted(dev_dry_x1["GrandPrix"].unique()),
      "| seasons:", sorted(dev_dry_x1["Year"].unique()))
print("Features:", len(x1_state["features"]), "| target:", x1_state["target"], "| team mode:", x1_state["team_mode"])
print("Same training laps as the final regular XGBoost:", len(dev_dry_x1) == len(dev_dry))
"""),
    code("""
# ============================================================
# 17.4 — Historical test on the unseen circuit (Yas Marina), evaluated once
# ============================================================
x1_test_metrics = evaluate_predictions(test_dry_x1["LapSec"], predict_sec(x1_model, x1_state, test_dry_x1))
x1_dev_metrics = evaluate_predictions(dev_dry_x1["LapSec"], predict_sec(x1_model, x1_state, dev_dry_x1))

regular_b = protocol_b_results.set_index(["Split", "Model"])
x1_vs_regular = pd.DataFrame([
    {"Split": "Development", "Model": "Regular XGBoost (baseline)", **regular_b.loc[("Development", "XGBoost")].to_dict()},
    {"Split": "Development", "Model": "X1 Monotonic XGBoost", **x1_dev_metrics},
    {"Split": "Historical Test (Yas Marina)", "Model": "Regular XGBoost (baseline)",
     **regular_b.loc[("Historical Test", "XGBoost")].to_dict()},
    {"Split": "Historical Test (Yas Marina)", "Model": "X1 Monotonic XGBoost", **x1_test_metrics},
    {"Split": "Historical Test (Yas Marina)", "Model": "Linear Regression",
     **regular_b.loc[("Historical Test", "Linear Regression")].to_dict()},
    {"Split": "Historical Test (Yas Marina)", "Model": "Naive Baseline",
     **regular_b.loc[("Historical Test", "Naive Baseline")].to_dict()},
])
print("REGULAR XGBOOST vs X1 — PROTOCOL B")
display(x1_vs_regular[["Split", "Model", "MAE", "RMSE", "R2", "Bias", "n"]].round(4))
mae_change = x1_test_metrics["MAE"] - regular_b.loc[("Historical Test", "XGBoost"), "MAE"]
print(f"Yas Marina MAE change (X1 - regular): {mae_change:+.4f} s")
print("Yas Marina was not used to define, tune or select X1.")
"""),
    code("""
# ============================================================
# 17.5 — Physical-consistency check (the reason for X1)
# ============================================================
# For 1,000 development laps, change ONE input and keep all others fixed:
#   (a) TyreLife + 5 laps  -> an older tyre should never be predicted faster
#   (b) LapNumber + 5 laps -> a later lap (less fuel) should never be predicted slower
consistency_sample = dev_dry_x1.sample(n=min(1000, len(dev_dry_x1)), random_state=RANDOM_STATE)


def response_violations(model, state, frame, column, step, sign):
    import warnings
    shifted = frame.copy()
    shifted[column] = shifted[column] + step
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # range warnings for shifted inputs are expected here
        base = predict_sec(model, state, frame)
        moved = predict_sec(model, state, shifted)
    change = moved - base
    violating = (change < -1e-9) if sign > 0 else (change > 1e-9)
    return int(violating.sum()), float(np.mean(change))


consistency_rows = []
for name, (m, s) in [("Regular XGBoost (baseline)", (final_model, final_state)),
                     ("X1 Monotonic XGBoost", (x1_model, x1_state))]:
    tyre_bad, tyre_mean = response_violations(m, s, consistency_sample, "TyreLife", 5, +1)
    lap_bad, lap_mean = response_violations(m, s, consistency_sample, "LapNumber", 5, -1)
    consistency_rows.append({
        "Model": name,
        "Rows": len(consistency_sample),
        "Older tyre predicted faster": tyre_bad,
        "Mean effect TyreLife+5 (s)": tyre_mean,
        "Later lap predicted slower": lap_bad,
        "Mean effect LapNumber+5 (s)": lap_mean,
    })
physical_consistency = pd.DataFrame(consistency_rows)
display(physical_consistency.round(4))

x1_row = physical_consistency.iloc[1]
assert x1_row["Older tyre predicted faster"] == 0, "X1 violates the TyreLife constraint."
assert x1_row["Later lap predicted slower"] == 0, "X1 violates the LapNumber constraint."
print("X1 respects both monotonic constraints on every sampled lap.")
"""),
    code("""
# ============================================================
# 17.6 — Tyre-age response: regular XGBoost vs X1
# ============================================================
# fresh_tyre=False lets the tyre age exceed the race lap (a used set); FreshTyre is not a model feature.
import warnings

regular_predictor_obj = core.LapTimePredictor(final_model, final_state)
x1_predictor_obj = core.LapTimePredictor(x1_model, x1_state)
ages = np.arange(1, 31)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for ax, (title, pred) in zip(axes, [("Regular XGBoost (baseline)", regular_predictor_obj),
                                    ("X1 Monotonic XGBoost (selected)", x1_predictor_obj)]):
    for compound in ["SOFT", "MEDIUM", "HARD"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            times = [float(pred.predict_lap(**{**base_kw, "compound": compound, "tyre_age": int(a), "fresh_tyre": False})) for a in ages]
        ax.plot(ages, np.array(times) - base_kw["pole_time"], label=compound, lw=2)
    ax.set_title(title)
    ax.set_xlabel("Tyre age (laps)")
    ax.legend()
axes[0].set_ylabel("Predicted gap to pole (s)")
fig.suptitle(f"Tyre-age response, race lap {base_kw['lap_number']} (Section 12 demonstration scenario)")
plt.tight_layout()
plt.show()
"""),
    code("""
# ============================================================
# 17.7 — Save the X1 model package and verify the reload
# ============================================================
import json
import shutil
import joblib
from datetime import datetime, timezone

X1_OUT_DIR = Path("/content/F1_LapTime_X1_Model") if Path("/content").exists() else Path.cwd() / "F1_LapTime_X1_Model"
X1_OUT_DIR.mkdir(parents=True, exist_ok=True)
X1_MODEL_PATH = X1_OUT_DIR / "xgb_laptime_x1.joblib"

x1_metadata = {
    "project": "F1 Pit Wall Intelligence Platform",
    "objective": "Lap-Time Prediction",
    "algorithm": "XGBoost",
    "version": "X1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "xgboost_version": xgb.__version__,
    "target": x1_state.get("target"),
    "scope": x1_state.get("scope"),
    "team_mode": x1_state.get("team_mode"),
    "features": list(x1_state["features"]),
    "number_of_features": len(x1_state["features"]),
    "monotone_constraints": X1_MONOTONE,
    "hyperparameters": {k: v for k, v in SELECTED_PARAMS.items()},
    "training_circuits": DEV_CIRCUITS,
    "training_years": sorted(int(y) for y in dev_dry_x1["Year"].unique()),
    "training_laps": int(len(dev_dry_x1)),
    "historical_holdout": TEST_CIRCUIT,
    "baseline_model": "xgb_laptime_improved.joblib (regular XGBoost, Sections 1-13)",
    "selection_reason": "Physically consistent tyre-age and fuel response with comparable accuracy; "
                        "not claimed to be more accurate than the regular model.",
}
x1_metrics = {
    "transfer_score": {"regular": float(selected_summary["TransferScore"]),
                       "X1": float(x1_summary["TransferScore"]),
                       "difference": float(transfer_diff), "tolerance": SELECTION_TOL,
                       "within_tolerance": x1_within_tolerance},
    "protocol_a": protocol_a_x1.to_dict(orient="records"),
    "protocol_b": x1_vs_regular.to_dict(orient="records"),
    "physical_consistency": physical_consistency.to_dict(orient="records"),
}

joblib.dump({"model": x1_model, "state": x1_state, "meta": x1_metadata}, X1_MODEL_PATH)
x1_model.get_booster().save_model(str(X1_OUT_DIR / "xgb_booster_x1.json"))
shutil.copy2(Path(core.__file__), X1_OUT_DIR / "f1_laptime_core.py")
(X1_OUT_DIR / "model_metadata_x1.json").write_text(json.dumps(x1_metadata, indent=2, default=str), encoding="utf-8")
(X1_OUT_DIR / "metrics_x1.json").write_text(json.dumps(x1_metrics, indent=2, default=float), encoding="utf-8")
if "pole_table" in globals():
    pole_table.to_csv(X1_OUT_DIR / "pole_times.csv", index=False)

# Reload through the same predictor interface the GA notebook uses.
x1_reloaded = core.LapTimePredictor.load(X1_MODEL_PATH)
same = np.array_equal(predict_sec(x1_reloaded.model, x1_reloaded.state, test_dry_x1),
                      predict_sec(x1_model, x1_state, test_dry_x1))
lap_now = float(x1_predictor_obj.predict_lap(**base_kw))
lap_reloaded = float(x1_reloaded.predict_lap(**base_kw))
assert same and lap_now == lap_reloaded, "Reloaded X1 predictions differ."

print("X1 MODEL PACKAGE")
print("=" * 60)
for f in sorted(X1_OUT_DIR.iterdir()):
    print(f"{f.name:<26} {f.stat().st_size / 1024:8.2f} KB")
print(f"\\nReloaded X1 prediction (demo lap): {lap_reloaded:.6f} s — identical to the in-memory model: True")
print("Reloaded X1 predictions on all Yas Marina laps identical:", same)
"""),
    code("""
# ============================================================
# 17.8 — Package X1 for the GA notebook (Objective 3)
# ============================================================
x1_cache = X1_OUT_DIR / "__pycache__"
if x1_cache.exists():
    shutil.rmtree(x1_cache)
x1_zip_path = shutil.make_archive(str(X1_OUT_DIR), "zip", root_dir=X1_OUT_DIR)
print("X1 package:", x1_zip_path)
print("Upload this ZIP (F1_LapTime_X1_Model.zip) to the Objective 3 GA notebook.")
try:
    from google.colab import files
    files.download(x1_zip_path)
except ImportError:
    print("(Not running in Colab: download skipped; the ZIP is in the folder shown above.)")
"""),
    md("""
## 17.9 Final model selection

* **Selected lap-time model: X1 Monotonic XGBoost** — trained above (17.3) on the same development data, features and
  hyper-parameters as the regular model, with monotonic constraints on `TyreLife` (+1) and `LapNumber` (−1).
* **Regular XGBoost (Sections 1–13) is retained as the baseline** and its package
  (`F1_LapTime_Final_Model.zip`) is unchanged.
* **Why X1:** 17.5 shows that the regular model's tyre-age and fuel responses contradict physics on a share of laps,
  while X1 has no violations by construction. 17.2 and 17.4 show that its accuracy stays comparable (transfer score
  within the 0.03 s selection tolerance; Yas Marina MAE in the table above).
* **What is not claimed:** X1 is **not** claimed to be more accurate overall; the small metric differences are within
  the selection tolerance.
* **Hand-over to Objective 3:** `F1_LapTime_X1_Model.zip` (17.8) is loaded by the GA notebook, whose hybrid fitness
  function uses X1 together with the original LightGBM.
"""),
]


def build_nb2():
    nb = load(2)
    cells = nb["cells"]
    assert src(cells[3]).strip() == '%pip install -q -U "xgboost>=2.1.4"', "unexpected Objective 2 install cell"
    assert src(cells[75]).startswith("# 16. Conclusion")
    note = md(f"""
## Final project configuration (update, 2026-11-29)

{FINAL_CONFIG_TABLE}
**Sections 1–16 are the original Objective 2 notebook** (regular XGBoost), unchanged with their original outputs; that
model remains the **baseline**. **Section 17 (new)** trains, evaluates, compares and saves the **X1 Monotonic
XGBoost**, the selected final lap-time model.

**Changes to the original:** the install cell now pins `xgboost==3.4.1` (instead of `-U "xgboost>=2.1.4"`), so the
saved packages load in the GA notebook, which requires 3.4.1; and one line in §12.2 (strategy-simulation chart) now uses
`to_numpy(copy=True)`, because pandas 3 returns a read-only array and the original in-place addition fails there. No
other original cell was changed.

**How to run (Google Colab):** upload `F1_Pitwall_Clean_2023_2025.zip` to `/content`, then *Runtime → Run all*.
Outputs: `F1_LapTime_Final_Model.zip` (regular baseline, Section 13) and `F1_LapTime_X1_Model.zip` (X1, Section 17).

{OUTPUTS_NOTE}
""")
    pin = modify(cells[3], """
# Pinned to the version used by the final platform and required by the GA notebook (Objective 3).
%pip install -q "xgboost==3.4.1"
""", "Pin xgboost==3.4.1 (was -U \"xgboost>=2.1.4\", which installs whatever is newest).")
    fixes = {
        63: ('cumulative = lap_df["PredictedLapTime"].cumsum().to_numpy()',
             'cumulative = lap_df["PredictedLapTime"].cumsum().to_numpy(copy=True)',
             "pandas >= 3 returns a read-only array from to_numpy(); the in-place pit-loss addition needs a copy."),
    }
    for i, (old, new, reason) in fixes.items():
        cells[i] = patch(cells[i], old, new, reason)
    nb["cells"] = [cells[0], note, *cells[1:3], pin, *cells[4:], *NB2_X1]
    return nb


# =====================================================================================================
# Notebook 3 — GA with LightGBM + X1
# =====================================================================================================
NB3_X1 = [
    md("""
---

# 17. Final Configuration — Genetic Algorithm with LightGBM + X1 Monotonic XGBoost

Sections 2–16 above are the **original GA notebook**, unchanged with their original outputs: the GA was developed
and evaluated there with **LightGBM + the regular XGBoost** (now the baseline). Those results are kept and labelled
**"Original GA (LightGBM + regular XGBoost)"** below.

This section runs the **same GA code** — `generate_random_strategy`, `validate_strategy`, `fitness_function`,
`evaluate_strategy_race_time`, `predict_hybrid_stint`, `run_genetic_algorithm` — with the **same `GA_CONFIG`**, the
same pit-stop penalty, seeds, race inputs and the **same original LightGBM**. The only change is the lap-time model:
the hybrid fitness function's XGBoost component is now **X1**, exported by the Objective 2 notebook
(`F1_LapTime_X1_Model.zip`).

How X1 enters the fitness function: `fitness_function()` → `evaluate_strategy_race_time()` →
`predict_hybrid_stint()`, which calls `predictor.predict_batch(...)` (lap time at TyreLife = 1) and adds LightGBM's
`degradation_curve(gbm=gbm, ...)` increment. Section 17.3 points `predictor` at X1 and proves the switch.
"""),
    code("""
# ============================================================
# 17.1 — Preserve the original GA results (LightGBM + regular XGBoost)
# ============================================================
assert "circuit_results" in globals() and "reproducibility_runs" in globals(), "Run Sections 2-15 first."

ORIGINAL_XGB_PREDICTOR = predictor          # the regular XGBoost used in Sections 5-15
ORIGINAL_CONFIG_LABEL = "Original GA (LightGBM + regular XGBoost)"
X1_CONFIG_LABEL = "Final GA (LightGBM + X1)"

original_ga_three_circuit = circuit_results[
    ["Circuit", "BestStrategy", "NumberOfPitStops", "InitialBestTime", "OptimizedRaceTime", "ImprovementSeconds"]
].copy()
original_ga_three_circuit.insert(0, "Configuration", ORIGINAL_CONFIG_LABEL)
# Same circuit labels as Section 14 / 17 ("Jeddah Corniche Circuit" in 6.40 -> "Jeddah").
assert [c.split()[0] for c in original_ga_three_circuit["Circuit"]] == ["Jeddah", "Silverstone", "Abu"]
original_ga_three_circuit["Circuit"] = ["Jeddah", "Silverstone", "Abu Dhabi"]
original_five_seed_runs = reproducibility_runs.copy()
original_five_seed_runs.insert(0, "Configuration", ORIGINAL_CONFIG_LABEL)

print("ORIGINAL GA RESULTS (preserved copies; Sections 6.37-6.49 and 14)")
display(original_ga_three_circuit.round(3))
display(original_five_seed_runs[["Configuration", "Circuit", "Seed", "BestStrategy", "BestEstimatedRaceTime"]].round(4))
"""),
    code("""
# ============================================================
# 17.2 — Load the X1 Monotonic XGBoost package (exported by the Objective 2 notebook)
# ============================================================
import json
import zipfile
import xgboost

X1_ZIP = find_uploaded_zip("F1_LapTime_X1_Model")
X1_DIR = "/content/x1_model"
os.makedirs(X1_DIR, exist_ok=True)
with zipfile.ZipFile(X1_ZIP, "r") as zip_ref:
    zip_ref.extractall(X1_DIR)

# Same predictor interface as the regular model (f1_laptime_core.LapTimePredictor, Section 5.4).
x1_predictor = LapTimePredictor.load(f"{X1_DIR}/xgb_laptime_x1.joblib")
with open(f"{X1_DIR}/model_metadata_x1.json", "r", encoding="utf-8") as fh:
    x1_metadata = json.load(fh)

if xgboost.__version__ != str(x1_metadata["xgboost_version"]):
    raise RuntimeError(f"XGBoost version mismatch: X1 expects {x1_metadata['xgboost_version']}, "
                       f"runtime has {xgboost.__version__}. Re-run the environment setup cell.")

x1_constraints = x1_predictor.model.get_params()["monotone_constraints"]
checks = {
    "X1 version tag": x1_metadata.get("version") == "X1",
    "Monotone constraints present": bool(x1_constraints) and x1_constraints != "()",
    "Same features as regular XGBoost": list(x1_predictor.state["features"]) == list(ORIGINAL_XGB_PREDICTOR.state["features"]),
    "Same target / scope / team mode": all(x1_predictor.state[k] == ORIGINAL_XGB_PREDICTOR.state[k]
                                           for k in ("target", "scope", "team_mode")),
    "Yas Marina not in X1 training": "Abu_Dhabi_Grand_Prix" not in x1_metadata["training_circuits"],
    "Different model object from regular XGBoost": x1_predictor.model is not ORIGINAL_XGB_PREDICTOR.model,
}
print("X1 PACKAGE:", Path(X1_ZIP).name)
print("Files:", sorted(os.listdir(X1_DIR)))
print("monotone_constraints:", x1_constraints, "| features:", x1_predictor.state["features"])
display(pd.DataFrame({"Check": list(checks), "Result": list(checks.values())}))
assert all(checks.values()), "X1 package checks failed."
"""),
    code("""
# ============================================================
# 17.3 — Switch the GA fitness function's lap-time model to X1 (LightGBM unchanged)
# ============================================================
demo_strategy = [("MEDIUM", 25), ("HARD", 25)]          # valid 50-lap Jeddah strategy (Section 6.27.1)
demo_args = dict(race_laps=test_race_laps, pole_time=test_pole_time, weather=test_weather,
                 pit_stop_penalty=BASELINE_PIT_STOP_PENALTY)


def _first_stint(model):
    global predictor
    predictor = model
    return predict_hybrid_stint("MEDIUM", 25, 1, test_race_laps, 1, test_pole_time, test_weather,
                                get_fp_long_run_deg(test_race_laps))


regular_stint = _first_stint(ORIGINAL_XGB_PREDICTOR)
regular_fitness = fitness_function(demo_strategy, **demo_args)
x1_stint = _first_stint(x1_predictor)

# From here on the global `predictor` read by predict_hybrid_stint() is X1.
predictor = x1_predictor
x1_fitness = fitness_function(demo_strategy, **demo_args)
assert predictor is x1_predictor and predictor is not ORIGINAL_XGB_PREDICTOR

# The hybrid's XGBoost component must be exactly X1's own prediction at TyreLife = 1.
reference_frame = pd.DataFrame({
    "PoleTime": float(test_pole_time), "Compound": "MEDIUM", "TyreLife": 1,
    "LapNumber": np.arange(1, 26), "RaceLaps": int(test_race_laps), "Stint": 1, "FreshTyre": True,
    "TeamQGap": x1_predictor.state["qgap_median"],
    "Weather_AirTemp": test_weather["air_temp"], "Weather_TrackTemp": test_weather["track_temp"],
    "Weather_Humidity": test_weather["humidity"], "Weather_Pressure": test_weather["pressure"],
    "Weather_WindSpeed": test_weather["wind_speed"],
})
direct_x1 = np.asarray(x1_predictor.predict_batch(reference_frame), dtype=float)
assert np.allclose(x1_stint["XGBoostAgeOneLapTimes"], direct_x1, atol=1e-9), "Fitness path is not using X1."
assert not np.allclose(regular_stint["XGBoostAgeOneLapTimes"], direct_x1), "X1 and regular predictions coincide."
assert np.allclose(x1_stint["LightGBMDegIncrement"], regular_stint["LightGBMDegIncrement"]), "LightGBM part changed."

print("GA FITNESS FUNCTION — LAP-TIME MODEL SWITCH")
print("=" * 65)
print("Demo strategy:", demo_strategy, "(Jeddah 2023, 20 s pit loss)")
print(f"Fitness with LightGBM + regular XGBoost: {regular_fitness:.3f} s")
print(f"Fitness with LightGBM + X1            : {x1_fitness:.3f} s")
print("Hybrid XGBoost component == X1.predict_batch at TyreLife=1:", True)
print("LightGBM degradation increment unchanged:", True)
print("Active predictor:", type(predictor).__name__, "| version:", x1_metadata["version"],
      "| monotone_constraints:", predictor.model.get_params()["monotone_constraints"])
"""),
    code("""
# ============================================================
# 17.4 — Three-circuit GA with LightGBM + X1 (same seeds, inputs and GA_CONFIG as Sections 6.37-6.49)
# ============================================================
import time

assert predictor is x1_predictor
X1_GA_SEED = 42
x1_three_circuit_configs = {
    # Jeddah (6.33/6.37): seed -> population, then seed again before the GA run.
    "Jeddah": dict(race_laps=test_race_laps, pole_time=test_pole_time, weather=test_weather, reseed=True),
    # Silverstone (6.43) and Abu Dhabi (6.49): seed -> population -> GA run.
    "Silverstone": dict(race_laps=SILVERSTONE_CONFIG["race_laps"], pole_time=silverstone_pole_time,
                        weather=silverstone_weather, reseed=False),
    "Abu Dhabi": dict(race_laps=ABU_DHABI_CONFIG["race_laps"], pole_time=abu_dhabi_pole_time,
                      weather=abu_dhabi_weather, reseed=False),
}
x1_ga_runs = {}
x1_rows = []
for circuit, cfg in x1_three_circuit_configs.items():
    start = time.perf_counter()
    random.seed(X1_GA_SEED)
    np.random.seed(X1_GA_SEED)
    population = [generate_random_strategy(cfg["race_laps"]) for _ in range(GA_CONFIG["population_size"])]
    if cfg["reseed"]:
        random.seed(X1_GA_SEED)
        np.random.seed(X1_GA_SEED)
    initial_best = min(fitness_function(s, cfg["race_laps"], cfg["pole_time"], cfg["weather"],
                                        BASELINE_PIT_STOP_PENALTY) for s in population)
    best_strategy, best_fitness, final_population, history = run_genetic_algorithm(
        initial_population=population, race_laps=cfg["race_laps"], pole_time=cfg["pole_time"],
        weather=cfg["weather"], pit_stop_penalty=BASELINE_PIT_STOP_PENALTY, config=GA_CONFIG)
    valid = sum(validate_strategy(s, cfg["race_laps"])[0] for s in final_population)
    assert valid == GA_CONFIG["population_size"] and np.isfinite(best_fitness)
    x1_ga_runs[circuit] = dict(best_strategy=best_strategy, best_fitness=best_fitness,
                               final_population=final_population, history=history)
    x1_rows.append({
        "Configuration": X1_CONFIG_LABEL, "Circuit": circuit, "BestStrategy": best_strategy,
        "NumberOfPitStops": len(best_strategy) - 1, "InitialBestTime": float(initial_best),
        "OptimizedRaceTime": float(best_fitness), "ImprovementSeconds": float(initial_best - best_fitness),
        "ValidFinalCandidates": valid, "RunMinutes": (time.perf_counter() - start) / 60,
    })
    print(f"{circuit}: {best_strategy} | {best_fitness:.3f} s | "
          f"{(time.perf_counter() - start) / 60:.1f} min", flush=True)

x1_circuit_results = pd.DataFrame(x1_rows)
print("\\nGA WITH LIGHTGBM + X1 — THREE-CIRCUIT RESULTS (seed 42, GA_CONFIG unchanged)")
display(x1_circuit_results.round(3))
"""),
    code("""
# ============================================================
# 17.5 — Five-seed GA reproducibility with LightGBM + X1 (same design as Section 14)
# ============================================================
assert predictor is x1_predictor
x1_seed_rows = []
x1_total_runs = len(reproducibility_configs) * len(REPRODUCIBILITY_SEEDS)
x1_experiment_start = time.perf_counter()
print(f"FIVE-SEED GA WITH LIGHTGBM + X1 — {x1_total_runs} runs, seeds {REPRODUCIBILITY_SEEDS}, "
      f"population {GA_CONFIG['population_size']}, generations {GA_CONFIG['generations']}", flush=True)

for circuit, cfg in reproducibility_configs.items():          # same race inputs as Section 14
    for seed in REPRODUCIBILITY_SEEDS:
        run_start = time.perf_counter()
        random.seed(seed)
        np.random.seed(seed)
        seed_population = [generate_random_strategy(cfg["race_laps"]) for _ in range(GA_CONFIG["population_size"])]
        initial_best = float(min(fitness_function(s, cfg["race_laps"], cfg["pole_time"], cfg["weather"],
                                                  REPRODUCIBILITY_PENALTY) for s in seed_population))
        best_strategy, best_fitness, final_population, history = run_genetic_algorithm(
            initial_population=seed_population, race_laps=cfg["race_laps"], pole_time=cfg["pole_time"],
            weather=cfg["weather"], pit_stop_penalty=REPRODUCIBILITY_PENALTY, config=GA_CONFIG)
        valid_count = sum(validate_strategy(s, cfg["race_laps"])[0] for s in final_population)
        best_time = float(best_fitness)
        if not np.isfinite(best_time) or not validate_strategy(best_strategy, cfg["race_laps"])[0]:
            raise RuntimeError(f"Invalid GA result for {circuit}, seed {seed}.")
        x1_seed_rows.append({
            "Configuration": X1_CONFIG_LABEL, "Circuit": circuit, "Seed": seed,
            "BestStrategy": " -> ".join(f"{c}{n}" for c, n in best_strategy),
            "BestEstimatedRaceTime": best_time, "InitialBestEstimatedRaceTime": initial_best,
            "Improvement": initial_best - best_time, "PitStops": len(best_strategy) - 1,
            "ValidFinalCandidates": valid_count,
            "FinalUniqueStrategies": len({tuple((c, int(n)) for c, n in s) for s in final_population}),
        })
        pd.DataFrame(x1_seed_rows).to_csv("/content/f1_pitwall_x1_reproducibility_partial.csv", index=False)
        print(f"[{len(x1_seed_rows)}/{x1_total_runs}] {circuit} | seed {seed} | {best_time:.4f} s | "
              f"{x1_seed_rows[-1]['BestStrategy']} | run {(time.perf_counter() - run_start) / 60:.1f} min | "
              f"total {(time.perf_counter() - x1_experiment_start) / 60:.1f} min", flush=True)

x1_reproducibility_runs = pd.DataFrame(x1_seed_rows)


def seed_summary(runs):
    return runs.groupby("Circuit", sort=False).agg(
        Runs=("Seed", "count"),
        UniqueBestStrategies=("BestStrategy", "nunique"),
        MostCommonStrategy=("BestStrategy", lambda s: s.mode().iloc[0]),
        MeanBestTime=("BestEstimatedRaceTime", "mean"),
        StdBestTime=("BestEstimatedRaceTime", "std"),
        MinBestTime=("BestEstimatedRaceTime", "min"),
        MaxBestTime=("BestEstimatedRaceTime", "max"),
        AllFinalCandidatesValid=("ValidFinalCandidates", lambda v: bool((v == GA_CONFIG["population_size"]).all())),
    ).reset_index()


x1_reproducibility_summary = seed_summary(x1_reproducibility_runs)
assert len(x1_reproducibility_runs) == 15 and x1_reproducibility_summary["AllFinalCandidatesValid"].all()
print("\\nFIVE-SEED GA WITH LIGHTGBM + X1 — INDIVIDUAL RUNS")
display(x1_reproducibility_runs.round(4))
print("\\nFIVE-SEED GA WITH LIGHTGBM + X1 — SUMMARY")
display(x1_reproducibility_summary.round(4))
"""),
    code("""
# ============================================================
# 17.6 — Original GA vs final GA (LightGBM + X1): side-by-side
# ============================================================
three_circuit_comparison = pd.concat(
    [original_ga_three_circuit, x1_circuit_results[original_ga_three_circuit.columns]], ignore_index=True)
three_circuit_comparison["BestStrategy"] = three_circuit_comparison["BestStrategy"].map(
    lambda st: " -> ".join(f"{c}{n}" for c, n in st))
print("THREE-CIRCUIT GA (seed 42) — ORIGINAL vs FINAL")
display(three_circuit_comparison.round(3))

five_seed_comparison = pd.concat(
    [seed_summary(original_five_seed_runs).assign(Configuration=ORIGINAL_CONFIG_LABEL),
     x1_reproducibility_summary.assign(Configuration=X1_CONFIG_LABEL)], ignore_index=True)
five_seed_comparison = five_seed_comparison[["Configuration", *[c for c in five_seed_comparison if c != "Configuration"]]]
print("\\nFIVE-SEED GA — ORIGINAL vs FINAL")
display(five_seed_comparison.round(4))

fig, ax = plt.subplots(figsize=(9, 4.5))
width = 0.38
x = np.arange(3)
for i, (label, frame) in enumerate([(ORIGINAL_CONFIG_LABEL, original_ga_three_circuit),
                                    (X1_CONFIG_LABEL, x1_circuit_results)]):
    ax.bar(x + (i - 0.5) * width, frame["OptimizedRaceTime"] - original_ga_three_circuit["OptimizedRaceTime"].values,
           width, label=label)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x, original_ga_three_circuit["Circuit"])
ax.set_ylabel("Best estimated race time vs original GA (s)")
ax.set_title("GA best race time: final (LightGBM + X1) relative to original (LightGBM + regular XGBoost)")
ax.legend()
plt.tight_layout()
plt.show()
print("Race-time differences reflect the lap-time model change; they are model estimates, not measured gains.")
"""),
    code("""
# ============================================================
# 17.7 — Export the final (LightGBM + X1) GA results separately from the original outputs
# ============================================================
X1_OUTPUT_DIR = Path("/content/f1_pitwall_outputs_x1")
X1_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
x1_tables = {
    "x1_three_circuit_ga_results.csv": x1_circuit_results,
    "x1_five_seed_ga_runs.csv": x1_reproducibility_runs,
    "x1_five_seed_ga_summary.csv": x1_reproducibility_summary,
    "original_vs_x1_three_circuit.csv": three_circuit_comparison,
    "original_vs_x1_five_seed.csv": five_seed_comparison,
}
for filename, table in x1_tables.items():
    table.to_csv(X1_OUTPUT_DIR / filename, index=False)
(X1_OUTPUT_DIR / "x1_ga_configuration.json").write_text(json.dumps({
    "lap_time_model": "X1 Monotonic XGBoost (F1_LapTime_X1_Model.zip)",
    "tyre_degradation_model": "Original LightGBM (Remas_Integration.zip)",
    "monotone_constraints": x1_predictor.model.get_params()["monotone_constraints"],
    "ga_config": GA_CONFIG, "pit_stop_penalty_seconds": BASELINE_PIT_STOP_PENALTY,
    "three_circuit_seed": X1_GA_SEED, "five_seed_set": REPRODUCIBILITY_SEEDS,
    "original_results_folder": "/content/f1_pitwall_outputs (Section 15.1, unchanged)",
}, indent=2), encoding="utf-8")
x1_archive = Path("/content/F1_PitWall_Final_GA_X1_Outputs.zip")
with zipfile.ZipFile(x1_archive, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for file_path in sorted(X1_OUTPUT_DIR.iterdir()):
        archive.write(file_path, arcname=file_path.name)
print("Final GA (LightGBM + X1) outputs:", sorted(p.name for p in X1_OUTPUT_DIR.iterdir()))
print("Archive:", x1_archive)
print("Original GA outputs left unchanged in /content/f1_pitwall_outputs.")
"""),
    md("""
## 17.8 Final conclusion (final configuration)

* The **final platform** runs the original GA (unchanged algorithm, `GA_CONFIG`, constraints and pit-loss
  assumption) with the **original LightGBM** degradation model and the **X1 Monotonic XGBoost** lap-time model.
* Sections 17.4–17.5 are the GA results of that final configuration (three circuits, seed 42; five seeds per circuit).
  Sections 6.37–6.49 and 14 keep the **original GA results (LightGBM + regular XGBoost)**; 17.6 compares them.
* Differences between the two sets of race times come from the lap-time model change. They are model estimates under
  the same assumptions, **not** evidence that one strategy is faster in reality; the limitations of Section 16 apply
  unchanged.
"""),
]


def build_nb3():
    nb = load(3)
    cells = nb["cells"]
    assert src(cells[3]).lstrip().startswith("# ====") and "find_uploaded_zip" in src(cells[3])
    assert src(cells[227]).startswith("# 16. Final Conclusion")
    note = md(f"""
## Final project configuration (update, 2026-11-29)

{FINAL_CONFIG_TABLE}
**Sections 2–16 are the original GA notebook**, unchanged with their original outputs. The GA there was developed
with LightGBM + the regular XGBoost (now the baseline); those are the **original GA results**.
**Section 17 (new)** loads the **X1 Monotonic XGBoost** exported by the Objective 2 notebook, makes it the lap-time
model inside the GA's hybrid fitness function (LightGBM unchanged), and re-runs the three-circuit and five-seed GA
evaluations with the unchanged `GA_CONFIG`.

**Inputs (upload to `/content` before *Run all*):**
1. `F1_Pitwall_Clean_2023_2025.zip` — dataset
2. `F1_LapTime_Final_Model-6.zip` — regular XGBoost (baseline) package
3. `Remas_Integration.zip` — LightGBM package
4. `F1_LapTime_X1_Model.zip` — **X1 package (new; produced by the Objective 2 notebook, Section 17.8)**

**Runtime:** each full GA run (population 30 × 50 generations) takes several minutes; the notebook runs 3 + 9 + 15
GA runs in the original sections and 3 + 15 in Section 17, so *Run all* takes several hours.

{OUTPUTS_NOTE}
""")
    x1_check = code("""
# Final configuration: the X1 package must also be uploaded (used in Section 17).
X1_ZIP = find_uploaded_zip("F1_LapTime_X1_Model")
print(f"[FOUND] X1 Monotonic XGBoost package: {Path(X1_ZIP).name}")
""")
    fixes = {
        61: ("# Generate five initial candidate strategies\nINITIAL_POPULATION_SIZE = 5",
             "# Generate five initial candidate strategies\n"
             "import random  # added (with the two seeds): this first generator version was unseeded and could fail at random\n"
             "random.seed(42)\n"
             "np.random.seed(42)\n"
             "INITIAL_POPULATION_SIZE = 5",
             "Seed added: the unseeded first version of generate_random_strategy (replaced in 6.14) raised "
             "'a cannot be empty' at random during Run all; seeding also makes the later demo cells (6.14-6.35) reproducible. Every GA run re-seeds, so GA results are unaffected."),
    }
    for i, (old, new, reason) in fixes.items():
        cells[i] = patch(cells[i], old, new, reason)
    nb["cells"] = [cells[0], note, *cells[1:4], x1_check, *cells[4:], *NB3_X1]
    return nb


def write(nb, path):
    # deterministic ids for added cells (so executed verification copies can be matched by id)
    k = 0
    for c in nb["cells"]:
        if ADDED in c.get("metadata", {}).get("tags", []):
            k += 1
            c["id"] = f"f1final-{path.stem[:10].lower()}-{k:02d}"
    nb.setdefault("metadata", {})["f1_pitwall_final"] = {
        "built_by": "training/build_final_notebooks.py",
        "added_cell_tag": ADDED,
        "modified_cell_tag": MODIFIED,
    }
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids)), "duplicate cell ids"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


MAX_STREAM_LINES = 5000   # same limit Colab applies to the original cells' saved output


WARNING_RE = re.compile(r"[^\n]*:\d+: \w*Warning: [^\n]*\n(?:  [^\n]*\n)?")


def truncate_streams(outputs):
    """Make the saved outputs of the added cells a sensible size.

    * Repeated identical stderr warnings (the original f1_laptime_core.py warns 'Weather_Pressure is outside its
      training range' for every Abu Dhabi prediction, i.e. ~160,000 times in the GA cells) are printed once,
      with the repeat count. stdout is kept intact.
    * Any stream longer than MAX_STREAM_LINES keeps its last lines, as Colab does for the original cells
      ("Streaming output truncated to the last 5000 lines.").
    The complete GA results are in the exported CSV files."""
    counts, deduped = {}, []
    for o in outputs:
        if o.get("output_type") == "stream" and o.get("name") == "stderr":
            text = "".join(o["text"]) if isinstance(o["text"], list) else o["text"]
            rest = text
            for w in WARNING_RE.findall(text):
                counts[w] = counts.get(w, 0) + 1
                rest = rest.replace(w, "", 1)
            if rest.strip():
                deduped.append({**o, "text": rest})
        else:
            deduped.append(o)
    if counts:
        summary = "".join(w if n == 1 else f"{w}  [this warning was emitted {n:,} times in total; repeats omitted]\n"
                          for w, n in counts.items())
        deduped.append({"name": "stderr", "output_type": "stream", "text": summary})
    outputs, result = deduped, []
    for o in outputs:
        if o.get("output_type") == "stream":
            text = "".join(o["text"]) if isinstance(o["text"], list) else o["text"]
            lines = text.splitlines(keepends=True)
            if len(lines) > MAX_STREAM_LINES:
                note = "\x1b[1;30;43mStreaming output truncated to the last 5000 lines.\x1b[0m\n"
                o = {**o, "text": note + "".join(lines[-MAX_STREAM_LINES:])}
        result.append(o)
    return result


def merge(executed_dir):
    """Copy the outputs of added/modified cells from the executed verification copies."""
    executed_dir = Path(executed_dir)
    for n, path in FINAL.items():
        nb = json.loads(path.read_text(encoding="utf-8"))
        ex = json.loads((executed_dir / path.name).read_text(encoding="utf-8"))
        by_id = {c["id"]: c for c in ex["cells"]}
        changed = 0
        for c in nb["cells"]:
            tags = c.get("metadata", {}).get("tags", [])
            if c["cell_type"] == "code" and (ADDED in tags or MODIFIED in tags):
                e = by_id[c["id"]]
                assert src(e) == src(c), f"source differs for {c['id']}"
                c["outputs"], c["execution_count"] = truncate_streams(e["outputs"]), e.get("execution_count")
                changed += 1
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{path.name}: outputs merged into {changed} added/modified code cells")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--merge":
        merge(sys.argv[2])
    else:
        for n, build in {1: build_nb1, 2: build_nb2, 3: build_nb3}.items():
            nb = build()
            write(nb, FINAL[n])
            tags = [t for c in nb["cells"] for t in c.get("metadata", {}).get("tags", [])]
            print(f"{FINAL[n].name}: {len(nb['cells'])} cells "
                  f"({tags.count(ADDED)} added, {tags.count(MODIFIED)} modified)")
