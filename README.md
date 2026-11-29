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

The first TabPFN model download requires Prior Labs authentication and license
acceptance. Complete the login from an interactive terminal, or configure the
`TABPFN_TOKEN` environment variable locally for a non-interactive run. Never
commit the token. To run the optional smoke test after authentication, use
`$env:RUN_TABPFN_TESTS='1'; python -m unittest discover -s tests`.

After all five folds are present for each model, build the main summary and
ROC-AUC box plot with
`python src/summarize_results.py --paper-scores results/paper_scores.csv`.
The verified paper-score file records the means, standard deviations,
benchmark, and OpenML task IDs from the [official Supplementary Table 1](https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-08328-6/MediaObjects/41586_2024_8328_MOESM1_ESM.pdf)
(four-hour classification benchmark); our split and tuning protocol differs.
Learning-curve experiments use the same outer test folds and nested
stratified subsets; run them with `python src/run_learning_curves.py`, then
plot complete results with `python src/plot_learning_curves.py`.
The reduced exploratory run in `config/learning_curves_partial.json` covers
Vehicle, Segment, and bank-marketing at requested sizes 100, 500, 2,000, and
10,000 (capped by each outer training set) for XGBoost and random forest.
Without TabPFN, plot it with
`python src/plot_learning_curves.py --without-tabpfn`; the figure is interim
and does not provide the TabPFN/XGBoost crossover analysis for RQ2.

For out-of-fold ROC/PR figures, first select two models from the completed
summary and specify representative datasets. For example:

```powershell
python src/run_oof_predictions.py --datasets diabetes segment --models tabpfn xgboost
python src/plot_roc_pr.py --datasets diabetes segment --models tabpfn xgboost
```

OOF probabilities are saved per outer fold and reused on reruns. ROC curves
are direct for binary data and macro one-vs-rest for multiclass; PR-AUC is
reported only when the class-frequency ratio is at least 2:1.
The current partial OOF run compares XGBoost with random forest on
bank-marketing, Vehicle, and Segment; reselect the final best-model pair after
TabPFN results are available.