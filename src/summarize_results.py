import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import DATASETS


RESULTS_PATH = Path("results/main_results.csv")
SUMMARY_PATH = Path("results/main_summary.csv")
COMPARISONS_PATH = Path("results/pairwise_comparisons.csv")
FIGURE_PATH = Path("figures/roc_auc_fold_boxplots.pdf")
METRICS = ("roc_auc", "accuracy", "f1_macro")
REQUIRED_MODELS = (
    "majority", "logreg", "knn", "tabpfn", "xgboost", "random_forest"
)


def build_summary(
    results,
    paper_scores=None,
    expected_folds=5,
    expected_models=None,
    expected_datasets=None,
):
    required = {"dataset", "model", "fold", *METRICS}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Results CSV is missing columns: {sorted(missing)}")

    incomplete = []
    for (dataset, model), group in results.groupby(["dataset", "model"]):
        folds = set(group["fold"].astype(int))
        if len(group) != expected_folds or folds != set(range(expected_folds)):
            incomplete.append(f"{dataset}/{model} ({len(folds)} folds)")
    if incomplete:
        raise ValueError(
            f"Expected folds 0-{expected_folds - 1}; incomplete results: "
            + ", ".join(incomplete)
        )
    expected_models = set(expected_models or results["model"].unique())
    expected_datasets = set(expected_datasets or results["dataset"].unique())
    missing_groups = [
        f"{dataset}/{model}"
        for dataset in sorted(expected_datasets)
        for model in sorted(expected_models)
        if not (
            (results["dataset"] == dataset) & (results["model"] == model)
        ).any()
    ]
    if missing_groups:
        raise ValueError(
            "Missing dataset/model results: " + ", ".join(missing_groups)
        )

    summary = (
        results.groupby(["dataset", "model"], as_index=False)[list(METRICS)]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    summary = summary.drop(columns=["group_index"], errors="ignore")
    summary = summary.rename(columns={"dataset_": "dataset", "model_": "model"})

    ranks = summary.pivot(index="dataset", columns="model", values="roc_auc_mean")
    average_ranks = ranks.rank(axis=1, ascending=False).mean(axis=0)
    summary["average_roc_auc_rank"] = summary["model"].map(average_ranks)

    if paper_scores is None:
        summary["paper_roc_auc"] = np.nan
        summary["paper_roc_auc_std"] = np.nan
        summary["paper_roc_auc_mean_std"] = ""
    else:
        paper_columns = {"dataset", "model", "roc_auc"}
        missing_paper = paper_columns.difference(paper_scores.columns)
        if missing_paper:
            raise ValueError(
                f"Paper scores CSV is missing columns: {sorted(missing_paper)}"
            )
        if paper_scores.duplicated(["dataset", "model"]).any():
            raise ValueError("Paper scores must have at most one row per dataset/model")
        summary = summary.merge(
            paper_scores.rename(columns={
                "roc_auc": "paper_roc_auc",
                "roc_auc_std": "paper_roc_auc_std",
            }),
            on=["dataset", "model"],
            how="left",
            validate="one_to_one",
        )
        if "paper_roc_auc_std" not in summary:
            summary["paper_roc_auc_std"] = np.nan
        summary["paper_roc_auc_mean_std"] = summary.apply(
            lambda row: (
                f"{row['paper_roc_auc']:.4f} ± {row['paper_roc_auc_std']:.4f}"
                if pd.notna(row["paper_roc_auc"])
                and pd.notna(row["paper_roc_auc_std"])
                else ""
            ),
            axis=1,
        )

    for metric in METRICS:
        summary[f"{metric}_mean_std"] = summary.apply(
            lambda row: f"{row[f'{metric}_mean']:.3f} ± "
            f"{row[f'{metric}_std']:.3f}",
            axis=1,
        )

    comparisons = []
    for dataset, group in results.groupby("dataset"):
        models = sorted(group["model"].unique())
        fold_scores = {
            model: group[group["model"] == model]
            .set_index("fold")["roc_auc"]
            .sort_index()
            for model in models
        }
        for model_a, model_b in combinations(models, 2):
            differences = fold_scores[model_a] - fold_scores[model_b]
            lead = float(differences.mean())
            fold_std = float(differences.std(ddof=1))
            if lead > fold_std:
                decision = "clear win"
            elif lead < -fold_std:
                decision = "loss"
            else:
                decision = "tie"
            comparisons.append({
                "dataset": dataset,
                "model_a": model_a,
                "model_b": model_b,
                "mean_paired_auc_lead": lead,
                "paired_fold_std": fold_std,
                "decision": decision,
            })

    return summary, pd.DataFrame(comparisons)


def plot_fold_boxplots(results, output_path=FIGURE_PATH):
    datasets = sorted(results["dataset"].unique())
    models = sorted(results["model"].unique())
    ncols = min(3, len(datasets))
    nrows = int(np.ceil(len(datasets) / ncols))
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False
    )
    for ax, dataset in zip(axes.flat, datasets):
        dataset_results = results[results["dataset"] == dataset]
        values = [
            dataset_results[dataset_results["model"] == model]["roc_auc"].tolist()
            for model in models
        ]
        ax.boxplot(values, tick_labels=models)
        ax.set_title(dataset)
        ax.set_ylim(0, 1)
        ax.set_ylabel("ROC-AUC")
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    figure.suptitle(
        "ROC-AUC across five fixed outer test folds; each box shows one model "
        "on one dataset."
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-scores", type=Path)
    args = parser.parse_args()

    results = pd.read_csv(RESULTS_PATH)
    paper_scores = (
        pd.read_csv(args.paper_scores) if args.paper_scores is not None else None
    )
    summary, comparisons = build_summary(
        results,
        paper_scores,
        expected_models=REQUIRED_MODELS,
        expected_datasets=DATASETS,
    )
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False)
    comparisons.to_csv(COMPARISONS_PATH, index=False)
    plot_fold_boxplots(results)
    print(f"Saved {SUMMARY_PATH}, {COMPARISONS_PATH}, and {FIGURE_PATH}")


if __name__ == "__main__":
    main()
