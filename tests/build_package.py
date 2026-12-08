"""Build the submission ZIP (F1_PitWall_Dashboard.zip next to the project folder) with portable paths.
Excludes local environments, caches, backups and editor settings; lists what is included.

The three final development notebooks sit in the project root (next to README.md). The build stops if any other
notebook would be included, or if one of the three is missing."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "F1_PitWall_Dashboard.zip"
SKIP_DIRS = {".venv", ".claude", "backups", "__pycache__", ".pytest_cache", ".vercel", ".ipynb_checkpoints",
             "Overleaf_Sections"}   # report source sections: not part of the submission package
SKIP_SUFFIX = {".zip", ".pyc"}
KEEP_ZIPS = {"training/notebook_exports", "model_comparison"}      # model / results exported by the notebooks (inputs of x1_integration.py)
FINAL_NOTEBOOKS = {
    "Objective1_Tyre_Degradation_LightGBM_FINAL.ipynb",
    "Objective2_LapTime_XGBoost_X1_FINAL.ipynb",
    "Objective3_GA_Strategy_LightGBM_X1_FINAL.ipynb",
    "model_comparison/F1_Final_Model_Comparison_and_Evaluation.ipynb",   # final comparison of the three objectives
}


def included(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if set(rel.parts) & SKIP_DIRS:
        return False
    if p.suffix == ".zip":
        return rel.parent.as_posix() in KEEP_ZIPS
    return p.suffix not in SKIP_SUFFIX


files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and included(p)]
notebooks = {p.relative_to(ROOT).as_posix() for p in files if p.suffix == ".ipynb"}
assert notebooks == FINAL_NOTEBOOKS, f"unexpected notebook set: {sorted(notebooks ^ FINAL_NOTEBOOKS)}"

OUT.unlink(missing_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, "F1_PitWall_Dashboard/" + p.relative_to(ROOT).as_posix())
tops = {}
for p in files:
    rel = p.relative_to(ROOT)
    k = rel.parts[0] if len(rel.parts) > 1 else "(root files)"
    tops[k] = tops.get(k, 0) + 1
print(f"{OUT}  {OUT.stat().st_size / 1e6:.1f} MB  {len(files)} files")
for k, n in sorted(tops.items()):
    print(f"  {k:28s} {n}")
print("notebooks (ZIP root F1_PitWall_Dashboard/):")
for n in sorted(notebooks):
    print("  ", n)
