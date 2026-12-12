#!/usr/bin/env python3
"""
Retrain the whole SoilScan stack on the full dataset with one command, then install the model for the API.

    python train_all.py data                    # data/<pattern>/<photo>.jpg, e.g. data/000/IMG_0001.jpg
    python train_all.py data --start svm        # resume from a step if a later step failed

Steps: wb -> lasso -> svm -> xgb -> hybrid -> compare -> export. Run it from this folder (the repo root):
standardized/, masks/, annotations/ and models_out/ are read and written here, and the finished
models_out/production_stack.joblib is copied to Backend/models_out/ where app.py loads it.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Photo counts per N/P/K pattern from the thesis dataset table (2084 photos, 27 patterns).
EXPECTED = {
    "000": 41, "001": 40, "002": 31, "010": 50, "011": 36, "012": 55, "020": 40, "021": 40, "022": 20,
    "100": 100, "101": 100, "102": 98, "110": 100, "111": 69, "112": 95, "120": 100, "121": 95, "122": 100,
    "200": 100, "201": 101, "202": 105, "210": 100, "211": 100, "212": 77, "220": 101, "221": 102, "222": 88,
}


def check_dataset(data):
    found = {d.name: sum(f.suffix.lower() in EXTS for f in d.iterdir())
             for d in Path(data).iterdir() if d.is_dir() and d.name in EXPECTED}
    print(f"{'pattern':>8} {'expected':>9} {'found':>6}")
    for p, n in EXPECTED.items():
        got = found.get(p, 0)
        print(f"{p:>8} {n:>9} {got:>6}{'' if got == n else '   <-- differs'}")
    total = sum(found.values())
    print(f"{'TOTAL':>8} {sum(EXPECTED.values()):>9} {total:>6}   ({len(found)}/27 patterns present)\n")
    if not found:
        raise SystemExit(f"No pattern folders (000 ... 222) found in {data}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="folder with one sub-folder per pattern (000 ... 222)")
    py = sys.executable
    steps = {
        "wb": [py, "white_balance.py", None, "--out", "standardized", "--n-per-pattern", "0"],
        "lasso": [py, "Backend/lasso.py", "auto"],
        "svm": [py, "Backend/T_SVM.py"],
        "xgb": [py, "Backend/T_XGBoost.py"],
        "hybrid": [py, "Backend/T_cnn_n88.py"],
        "compare": [py, "model_compare.py"],
        "export": [py, "export_models.py"],
    }
    ap.add_argument("--start", choices=list(steps), default="wb", help="skip the steps before this one")
    a = ap.parse_args()
    steps["wb"][2] = str(Path(a.data).resolve())

    check_dataset(a.data)
    names = list(steps)
    for name in names[names.index(a.start):]:
        print(f"\n===== [{name}] {' '.join(steps[name][1:])}", flush=True)
        if subprocess.run(steps[name], cwd=ROOT).returncode != 0:
            raise SystemExit(f"Step '{name}' failed. Fix it, then resume with:  python train_all.py {a.data} --start {name}")

    dest = ROOT / "Backend" / "models_out"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "models_out" / "production_stack.joblib", dest / "production_stack.joblib")

    import joblib
    info = joblib.load(dest / "production_stack.joblib")["info"]
    print(f"\nInstalled {dest / 'production_stack.joblib'}")
    print(f"Trained on {info['n_photos']} photos, {len(info['patterns'])} patterns: {' '.join(info['patterns'])}")
    print("Photos without a usable mask are left out; see lasso_todo.csv and run `python Backend/lasso.py manual` to add them.")
    print("Start the API:  cd Backend  &&  python app.py")


if __name__ == "__main__":
    main()
