# tabpfn-replication

Replication of TabPFN (Hollmann et al., Nature 2025) vs XGBoost, Random Forest, Logistic Regression and k-NN on small tabular datasets.

## Setup
Python 3.12 is required.
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

## Folders
- data/: datasets (raw files not committed)
- splits/: fixed 5-fold splits
- src/: code
- results/: result tables
- figures/: plots

## How to reproduce
Run these commands from the repository root after setting up the environment:

```powershell
python src/data.py
python src/run_baselines.py
python src/run_models.py
```

The fold-level output is written to `results/main_results.csv` after each
completed fold. Re-running a model skips result folds already present. Tuning
parameters are logged in `results/tuning.csv`. Search spaces, the shared
30-trial budget, three-fold inner CV, and ROC-AUC scoring are recorded in
`config/model_search.json`.

Run a short pilot on one dataset and two outer folds with:

```powershell
python src/run_models.py --datasets diabetes --folds 0 1
```

Select models with `--models tabpfn xgboost random_forest`. The TabPFN model
uses the installed package's defaults with a fixed seed; XGBoost and random
forest preprocessing is fit inside each pipeline and each search sees only
its outer training fold. Raw data is not committed; `python src/data.py`
downloads it to the ignored `data/raw/` directory. Run `python src/make_splits.py`
only when creating folds for newly downloaded or changed datasets.

The TabPFN package may require a one-time manual model-license acceptance
before downloading weights. After that is complete, include its smoke test
with `$env:RUN_TABPFN_TESTS='1'; python -m unittest discover -s tests`.