"""Improvement attempt: average the probabilities of two models (Section 8).

Uses the out-of-fold predictions in results/oof_predictions.csv, so nothing
is refit and both members are exactly the models from the main experiment.
For every outer fold the ensemble probability is

    p_ensemble = w * p_a + (1 - w) * p_b      (default w = 0.5)

The weight is fixed in advance rather than tuned on the test folds, so the
comparison stays fair. The ensemble is compared fold by fold with each member
and with the better member, using the same "mean paired lead > fold std" rule
as the main comparison.

Outputs: results/ensemble.csv (per fold), results/ensemble_summary.csv,
         figures/ensemble.pdf
Run:     python src/ensemble.py                         (tabpfn + xgboost)
         python src/ensemble.py --models random_forest xgboost
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import calculate_metrics


PREDICTIONS_PATH = Path("results/oof_predictions.csv")
RESULTS_PATH = Path("results/ensemble.csv")
SUMMARY_PATH = Path("results/ensemble_summary.csv")
FIGURE_PATH = Path("figures/ensemble.pdf")
METRICS = ("roc_auc", "accuracy", "f1_macro")


def fold_probabilities(predictions, dataset, model, fold):
    rows = predictions[(predictions["dataset"] == dataset)
                       & (predictions["model"] == model)
                       & (predictions["fold"] == fold)]
    if rows.empty:
        raise ValueError(f"No OOF predictions for {dataset}/{model}/fold {fold}")
    probabilities = rows.pivot(index="row_index", columns="class_label",
                               values="probability").sort_index()
    labels = (rows.drop_duplicates("row_index").set_index("row_index")
              .loc[probabilities.index, "true_label"])
    return probabilities, labels


def score_ensemble(predictions, dataset, model_a, model_b, weight):
    rows = []
    folds = sorted(predictions.loc[predictions["dataset"] == dataset, "fold"].unique())
    for fold in folds:
        p_a, y = fold_probabilities(predictions, dataset, model_a, fold)
        p_b, y_b = fold_probabilities(predictions, dataset, model_b, fold)
        if not (p_a.index.equals(p_b.index) and p_a.columns.equals(p_b.columns)
                and y.equals(y_b)):
            raise ValueError(f"{model_a} and {model_b} disagree on rows or "
                             f"classes for {dataset} fold {fold}")
        classes = p_a.columns.to_numpy()
        members = {
            model_a: p_a.to_numpy(),
            model_b: p_b.to_numpy(),
            "ensemble": weight * p_a.to_numpy() + (1 - weight) * p_b.to_numpy(),
        }
        for name, probabilities in members.items():
            rows.append({"dataset": dataset, "fold": int(fold), "model": name,
                         **calculate_metrics(y.to_numpy(), probabilities, classes)})
    return rows


def paired(scores, a, b):
    difference = (scores[a] - scores[b]).to_numpy()
    lead, spread = difference.mean(), difference.std(ddof=1)
    if lead > spread:
        decision = "ensemble better"
    elif lead < -spread:
        decision = "ensemble worse"
    else:
        decision = "no clear difference"
    return lead, spread, decision


def summarise(results, model_a, model_b):
    rows = []
    for dataset, group in results.groupby("dataset"):
        scores = group.pivot(index="fold", columns="model", values="roc_auc")
        best_member = scores[[model_a, model_b]].mean().idxmax()
        row = {"dataset": dataset, "members": f"{model_a} + {model_b}",
               "best_member": best_member, "folds": len(scores)}
        for metric in METRICS:
            means = group.groupby("model")[metric].agg(["mean", "std"])
            for model in (model_a, model_b, "ensemble"):
                row[f"{metric}_{model}_mean"] = means.loc[model, "mean"]
                row[f"{metric}_{model}_std"] = means.loc[model, "std"]
        for label, other in (("vs_best_member", best_member),
                             (f"vs_{model_a}", model_a), (f"vs_{model_b}", model_b)):
            lead, spread, decision = paired(scores, "ensemble", other)
            row[f"auc_lead_{label}"] = lead
            row[f"auc_lead_std_{label}"] = spread
            row[f"decision_{label}"] = decision
        rows.append(row)
    return pd.DataFrame(rows)


def plot_ensemble(results, model_a, model_b):
    datasets = sorted(results["dataset"].unique())
    order = [model_a, model_b, "ensemble"]
    colours = dict(zip(order, ("tab:blue", "tab:orange", "tab:green")))
    figure, axes = plt.subplots(1, len(datasets), figsize=(3.6 * len(datasets), 3.6),
                                squeeze=False)
    for axis, dataset in zip(axes[0], datasets):
        scores = results[results["dataset"] == dataset].pivot(
            index="fold", columns="model", values="roc_auc")[order]
        for fold, values in scores.iterrows():
            axis.plot(range(3), values, color="grey", alpha=0.4, linewidth=0.8)
        axis.errorbar(range(3), scores.mean(), yerr=scores.std(ddof=1), fmt="none",
                      ecolor="black", capsize=4)
        axis.scatter(range(3), scores.mean(), c=[colours[m] for m in order],
                     s=60, zorder=3, edgecolor="black")
        axis.set_xticks(range(3), order, rotation=20)
        axis.set_title(dataset)
        axis.set_ylabel("ROC-AUC")
    figure.suptitle(f"Equal-weight ensemble of {model_a} and {model_b}: "
                    "mean ± std over 5 outer folds (grey lines = single folds)",
                    fontsize=10)
    figure.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, format="pdf", bbox_inches="tight")
    plt.close(figure)
    print("saved", FIGURE_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs=2, default=["tabpfn", "xgboost"],
                        metavar=("MODEL_A", "MODEL_B"))
    parser.add_argument("--weight", type=float, default=0.5,
                        help="Weight of MODEL_A (fixed in advance, not tuned)")
    parser.add_argument("--datasets", nargs="+")
    args = parser.parse_args()
    model_a, model_b = args.models

    predictions = pd.read_csv(PREDICTIONS_PATH)
    available = predictions.groupby("dataset")["model"].apply(set)
    datasets = args.datasets or sorted(
        d for d, models in available.items() if {model_a, model_b} <= models)
    if not datasets:
        raise SystemExit(
            f"No dataset has OOF predictions for both {model_a} and {model_b}. "
            f"Run: python src/run_oof_predictions.py --models {model_a} {model_b}")

    rows = []
    for dataset in datasets:
        rows += score_ensemble(predictions, dataset, model_a, model_b, args.weight)
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_PATH, index=False)
    summary = summarise(results, model_a, model_b)
    summary.to_csv(SUMMARY_PATH, index=False)
    print(f"saved {RESULTS_PATH} and {SUMMARY_PATH}")
    plot_ensemble(results, model_a, model_b)


if __name__ == "__main__":
    main()
