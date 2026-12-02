"""One-command reproduction of the main results table.

python reproduce.py --quick   # short pilot: diabetes, folds 0 and 1
python reproduce.py           # full main results table (long on CPU)
python reproduce.py --with-analysis   # also runs the analysis stream
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(args):
    cmd = [sys.executable, *args]
    print("\n>>", " ".join(cmd), flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        sys.exit("Step failed: " + " ".join(args))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="pilot run on one dataset and two folds")
    p.add_argument("--with-analysis", action="store_true",
                   help="also run OOF, error analysis, cost, importance, ablation, ensemble")
    a = p.parse_args()

    if sys.version_info[:2] != (3, 12):
        print("Warning: this project was run with Python 3.12.")
    # Needed for TabPFN with more than 1,000 training rows on CPU
    os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

    run(["src/data.py"])
    run(["src/run_baselines.py"])

    if a.quick:
        run(["src/run_models.py", "--datasets", "diabetes", "--folds", "0", "1"])
        print("\nQuick pilot finished. Fold results are in results/main_results.csv")
        return

    run(["src/run_models.py"])
    run(["src/summarize_results.py", "--paper-scores", "results/paper_scores.csv"])

    if a.with_analysis:
        run(["src/run_oof_predictions.py", "--datasets", "vehicle", "segment",
             "bank-marketing", "--models", "tabpfn", "xgboost"])
        for script in ["error_analysis", "profile_cost", "feature_importance",
                       "run_ablation", "ensemble"]:
            run([f"src/{script}.py"])

    print("\nDone. Main table: results/main_summary.csv")


if __name__ == "__main__":
    main()