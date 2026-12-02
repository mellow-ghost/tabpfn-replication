"""Permutation feature importance of a tuned model on the outer test folds.

For each outer fold the final model (tuned hyperparameters from
results/tuning.csv) is fitted on the training fold; each original input column
is then shuffled in the held-out test fold and the drop in ROC-AUC is recorded
(n_repeats shuffles). Working on the original columns keeps one-hot encoded
categories together as one feature. Permutation importance works for any
model, so the same script can be run for TabPFN, which has no built-in
importances.

Outputs: results/feature_importance_<model>.csv,
         figures/feature_importance_<model>.pdf
Run:     python src/feature_importance.py                  (tuned XGBoost)
         python src/feature_importance.py --model tabpfn
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import LabelEncoder

from data import DATASETS, SEED, load
from final_models import MODEL_NAMES, final_model


RESULTS_DIR = Path("results")
FIGURE_DIR = Path("figures")


def fold_importance(model_name, dataset, fold, split, X, y, n_repeats):
    train, test = split["train"], split["test"]
    model = final_model(model_name, dataset, fold)
    model.fit(X.iloc[train], y[train])
    scoring = "roc_auc" if len(np.unique(y)) == 2 else "roc_auc_ovr"
    result = permutation_importance(
        model, X.iloc[test], y[test], scoring=scoring,
        n_repeats=n_repeats, random_state=SEED, n_jobs=-1,
    )
    return pd.DataFrame({
        "dataset": dataset, "model": model_name, "fold": fold,
        "feature": X.columns,
        "importance": result.importances_mean,
        "importance_repeat_std": result.importances_std,
    })


def run_importance(model_name, datasets, n_repeats):
    frames = []
    for dataset in datasets:
        X, y = load(dataset)
        y = LabelEncoder().fit_transform(y)
        with Path(f"splits/{dataset}.json").open(encoding="utf-8") as split_file:
            splits = json.load(split_file)
        for fold, split in enumerate(splits):
            frames.append(fold_importance(
                model_name, dataset, fold, split, X, y, n_repeats))
            print(f"{dataset} {model_name} fold {fold} done")
    return pd.concat(frames, ignore_index=True)


def summarise(per_fold):
    return (
        per_fold.groupby(["dataset", "model", "feature"])["importance"]
        .agg(importance_mean="mean", importance_std="std")
        .reset_index()
        .sort_values(["dataset", "importance_mean"], ascending=[True, False])
    )


def plot_importance(summary, model_name, top_k):
    datasets = sorted(summary["dataset"].unique())
    columns = 3
    rows = int(np.ceil(len(datasets) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.3 * rows),
                                squeeze=False)
    for axis, dataset in zip(axes.flat, datasets):
        top = summary[summary["dataset"] == dataset].head(top_k).iloc[::-1]
        axis.barh(top["feature"], top["importance_mean"],
                  xerr=top["importance_std"], color="tab:blue", alpha=0.85)
        axis.axvline(0, color="grey", linewidth=0.8)
        axis.set_title(dataset)
        axis.set_xlabel("ROC-AUC drop when shuffled")
        axis.tick_params(axis="y", labelsize=8)
    for axis in axes.flat[len(datasets):]:
        axis.set_visible(False)
    figure.suptitle(
        f"Permutation importance of tuned {model_name} on the outer test folds "
        f"(top {top_k}; mean ± std over 5 folds)", fontsize=11)
    figure.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"feature_importance_{model_name}.pdf"
    figure.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(figure)
    print("saved", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xgboost",
                        choices=[m for m in MODEL_NAMES if m != "majority"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS,
                        default=list(DATASETS))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    path = RESULTS_DIR / f"feature_importance_{args.model}.csv"
    if args.plot_only:
        per_fold = pd.read_csv(path)
    else:
        per_fold = run_importance(args.model, args.datasets, args.repeats)
        per_fold.to_csv(path, index=False)
        print("saved", path)
    plot_importance(summarise(per_fold), args.model, args.top)


if __name__ == "__main__":
    main()
