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

Full pipeline in order (TabPFN steps are fastest on a GPU; see
`notebooks/run_tabpfn_colab.ipynb`):

```powershell
python src/data.py
python src/run_baselines.py
python src/run_models.py
python src/summarize_results.py --paper-scores results/paper_scores.csv
python src/run_learning_curves.py --models tabpfn xgboost random_forest --datasets vehicle segment bank-marketing --sizes 100 500 2000 10000
python src/plot_learning_curves.py
python src/run_oof_predictions.py --models tabpfn xgboost
python src/run_oof_predictions.py --models random_forest xgboost
python src/plot_roc_pr.py --datasets vehicle segment bank-marketing --models tabpfn xgboost
python src/profile_cost.py --models majority logreg knn random_forest xgboost tabpfn
python src/run_ablation.py --models logreg knn random_forest xgboost tabpfn
python src/feature_importance.py --model xgboost
python src/error_analysis.py
python src/ensemble.py
python -m unittest discover -s tests
```

Every step saves after each fold and skips work already saved, so the
committed `results/` files are reused unless they are deleted first.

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

TabPFN is pinned to **v2**, the model evaluated in Hollmann et al. (Nature,
2025), through `TabPFNClassifier.create_default_for_version(ModelVersion.V2)`
in `src/models.py`; the installed package (tabpfn 10.3.0) would otherwise
default to the newer TabPFN-3.5. The v2 weights download from Hugging Face on
first use and need no Prior Labs login or license token. On a CPU-only machine,
set `$env:TABPFN_ALLOW_CPU_LARGE_DATASET="1"` to allow more than 1,000
training rows. To run the optional smoke test after authentication, use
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
10,000 (capped by each outer training set) for TabPFN v2, XGBoost and random
forest. TabPFN learning curves were run on a Colab T4 GPU. Plot all three
models with `python src/plot_learning_curves.py`.

For out-of-fold ROC/PR figures, first select two models from the completed
summary and specify representative datasets. For example:

```powershell
python src/run_oof_predictions.py --datasets diabetes segment --models tabpfn xgboost
python src/plot_roc_pr.py --datasets diabetes segment --models tabpfn xgboost
```

OOF probabilities are saved per outer fold and reused on reruns. ROC curves
are direct for binary data and macro one-vs-rest for multiclass; PR-AUC is
reported only when the class-frequency ratio is at least 2:1.
Out-of-fold predictions are saved for TabPFN v2, XGBoost and random forest on
all six datasets. The ROC/PR figures compare TabPFN with XGBoost, the best
model and the strongest tuned baseline in the main table.

## Analysis stream: cost, ablation, errors and improvement

These scripts reuse the saved splits and the tuned hyperparameters in
`results/tuning.csv` (via `src/final_models.py`), so nothing is re-searched.
Each one skips work already saved in its results file, so an interrupted run
can simply be started again. Run them from the repository root:

```powershell
python src/error_analysis.py      # seconds
python src/profile_cost.py        # about 5-10 min
python src/feature_importance.py  # about 2 min
python src/run_ablation.py        # about 10 min
python src/ensemble.py            # seconds, needs OOF predictions for both models
```

| Script | What it does | Outputs |
|---|---|---|
| `src/error_analysis.py` | Confusion matrices, most frequent class confusions and the most confident wrong predictions (with their feature values) from `results/oof_predictions.csv` | `figures/confusion_matrix_<dataset>.pdf`, `results/confusion_pairs.csv`, `results/error_examples.csv` |
| `src/profile_cost.py` | Fit time, predict time and peak memory of every final model; each job runs in a fresh process. Search time comes from `results/main_results.csv` | `results/cost.csv`, `results/cost_summary.csv`, `figures/cost.pdf` |
| `src/feature_importance.py` | Permutation importance (ROC-AUC drop) of a tuned model on the outer test folds | `results/feature_importance_<model>.csv`, `figures/feature_importance_<model>.pdf` |
| `src/run_ablation.py` | One change at a time against the main-table model: no tuning, no scaling, ordinal encoding, diabetes zeros as missing, dropping bank-marketing call duration (V12), single-estimator TabPFN | `results/ablation.csv`, `results/ablation_summary.csv`, `figures/ablation.pdf` |
| `src/ensemble.py` | Equal-weight average of two models' out-of-fold probabilities (default TabPFN + XGBoost) | `results/ensemble.csv`, `results/ensemble_summary.csv`, `figures/ensemble.pdf` |

Ablation and ensemble changes are judged with the same rule as the main
comparison: a change counts only when the mean paired ROC-AUC change is larger
than the standard deviation of the paired fold differences.

To add TabPFN (v2) to the analysis:

```powershell
$env:TABPFN_ALLOW_CPU_LARGE_DATASET="1"   # only when running on CPU
python src/run_oof_predictions.py --datasets vehicle segment bank-marketing --models tabpfn xgboost
python src/profile_cost.py --models tabpfn
python src/run_ablation.py --models tabpfn --ablations single_tabpfn zeros_as_missing drop_duration
python src/ensemble.py
python src/error_analysis.py
```

Measured environment for the cost results: Intel Core i7-8650U @ 1.90GHz (4 cores), 8 GB RAM, Windows,
Python 3.12.10, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, numpy 2.5.5.
Random forest and XGBoost run single-threaded (`n_jobs=1`), so timings are
comparable across models.
