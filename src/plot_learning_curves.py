import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_PATH = Path("results/learning_curves.csv")
FIGURE_PATH = Path("figures/learning_curves.pdf")
GAPS_PATH = Path("results/learning_curve_gaps.csv")
CROSSOVERS_PATH = Path("results/learning_curve_crossovers.csv")


def _align_capped_sizes(results):
    aligned = results.copy()
    fold_maximum = aligned.groupby(
        ["dataset", "model", "fold"]
    )["train_size"].transform("max")
    aligned["_fold_maximum"] = fold_maximum
    common_maximum = aligned.groupby(
        ["dataset", "model"]
    )["_fold_maximum"].transform("min")
    aligned["plot_train_size"] = np.where(
        aligned["train_size"] == aligned["_fold_maximum"],
        common_maximum,
        aligned["train_size"],
    ).astype(int)
    return aligned.drop(columns="_fold_maximum")


def _common_dataset_sizes(dataset_means):
    sizes_by_dataset = [
        set(group["plot_train_size"].astype(int))
        for _, group in dataset_means.groupby("dataset")
    ]
    return (
        set.intersection(*sizes_by_dataset)
        if sizes_by_dataset else set()
    )


def learning_curve_gap_tables(results):
    models = set(results["model"].unique())
    if not {"tabpfn", "xgboost"}.issubset(models):
        raise ValueError("Crossover analysis requires TabPFN and XGBoost results")

    results = _align_capped_sizes(results)
    gaps = []
    crossovers = []
    for dataset, dataset_results in results.groupby("dataset"):
        size_gaps = []
        for train_size, size_results in dataset_results.groupby("plot_train_size"):
            fold_scores = size_results.pivot(
                index="fold", columns="model", values="roc_auc"
            )
            if fold_scores[["tabpfn", "xgboost"]].isna().any().any():
                raise ValueError(
                    f"Missing paired model scores for {dataset}/{train_size}"
                )
            differences = fold_scores["tabpfn"] - fold_scores["xgboost"]
            mean_gap = float(differences.mean())
            fold_std = float(differences.std(ddof=1))
            if mean_gap > fold_std:
                status = "TabPFN leads"
            elif mean_gap < -fold_std:
                status = "XGBoost leads"
            else:
                status = "tie within fold std"
            row = {
                "dataset": dataset,
                "train_size": int(train_size),
                "mean_paired_gap": mean_gap,
                "paired_fold_std": fold_std,
                "status": status,
            }
            gaps.append(row)
            size_gaps.append(row)

        size_gaps.sort(key=lambda row: row["train_size"])
        crossings_found = False
        for low, high in zip(size_gaps, size_gaps[1:]):
            low_gap, high_gap = low["mean_paired_gap"], high["mean_paired_gap"]
            if low_gap == 0:
                estimate = float(low["train_size"])
            elif high_gap == 0:
                estimate = float(high["train_size"])
            elif low_gap * high_gap < 0:
                log_low = np.log10(low["train_size"])
                log_high = np.log10(high["train_size"])
                fraction = -low_gap / (high_gap - low_gap)
                estimate = float(10 ** (log_low + fraction * (log_high - log_low)))
            else:
                continue
            crossings_found = True
            crossovers.append({
                "dataset": dataset,
                "status": "observed crossover",
                "lower_size": low["train_size"],
                "upper_size": high["train_size"],
                "estimated_size": estimate,
                "uncertainty_bracket": (
                    f"{low['train_size']} to {high['train_size']} rows"
                ),
            })
        if not crossings_found:
            crossovers.append({
                "dataset": dataset,
                "status": "no observed crossover",
                "lower_size": np.nan,
                "upper_size": np.nan,
                "estimated_size": np.nan,
                "uncertainty_bracket": "",
            })
    return pd.DataFrame(gaps), pd.DataFrame(crossovers)


def plot_learning_curves(results, output_path=FIGURE_PATH, expected_folds=5):
    required = {"dataset", "model", "fold", "train_size", "roc_auc"}
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Learning-curve CSV is missing columns: {sorted(missing)}")
    incomplete = []
    for (dataset, model), group in results.groupby(["dataset", "model"]):
        folds = set(group["fold"].astype(int))
        if folds != set(range(expected_folds)):
            incomplete.append(f"{dataset}/{model} ({len(folds)} folds)")
    if incomplete:
        raise ValueError(
            "Learning curves need complete outer folds; incomplete groups: "
            + ", ".join(incomplete)
        )

    aligned = _align_capped_sizes(results)
    incomplete_sizes = []
    for (dataset, model, size), group in aligned.groupby(
        ["dataset", "model", "plot_train_size"]
    ):
        folds = set(group["fold"].astype(int))
        if len(group) != expected_folds or folds != set(range(expected_folds)):
            incomplete_sizes.append(f"{dataset}/{model}/{size}")
    if incomplete_sizes:
        raise ValueError(
            "Learning curves need paired folds at each plotted size; incomplete "
            "groups: " + ", ".join(incomplete_sizes)
        )

    datasets = sorted(aligned["dataset"].unique())
    models = sorted(aligned["model"].unique())
    panel_count = len(datasets) + 1
    ncols = min(3, panel_count)
    nrows = (panel_count + ncols - 1) // ncols
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False
    )

    for ax, dataset in zip(axes.flat, datasets):
        subset = aligned[aligned["dataset"] == dataset]
        for model in models:
            model_results = subset[subset["model"] == model]
            grouped = model_results.groupby("plot_train_size")["roc_auc"]
            sizes = grouped.mean().index.to_numpy()
            mean = grouped.mean().to_numpy()
            std = grouped.std().fillna(0).to_numpy()
            ax.plot(sizes, mean, marker="o", label=model)
            ax.fill_between(
                sizes,
                (mean - std).clip(0, 1),
                (mean + std).clip(0, 1),
                alpha=0.18,
            )
        ax.set_title(dataset)
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Training rows (capped across folds)")
        ax.set_ylabel("ROC-AUC")
        ax.grid(alpha=0.25)

    average_axis = axes.flat[len(datasets)]
    dataset_means = (
        aligned.groupby(["dataset", "model", "plot_train_size"], as_index=False)
        ["roc_auc"]
        .mean()
    )
    common_sizes = _common_dataset_sizes(dataset_means)
    if not common_sizes:
        raise ValueError(
            "The cross-dataset average requires at least one shared "
            "training size"
        )
    for model in models:
        model_means = dataset_means[
            (dataset_means["model"] == model)
            & dataset_means["plot_train_size"].isin(common_sizes)
        ]
        grouped = model_means.groupby("plot_train_size")["roc_auc"]
        sizes = grouped.mean().index.to_numpy()
        mean = grouped.mean().to_numpy()
        std = grouped.std().fillna(0).to_numpy()
        average_axis.plot(sizes, mean, marker="o", label=model)
        average_axis.fill_between(
            sizes,
            (mean - std).clip(0, 1),
            (mean + std).clip(0, 1),
            alpha=0.18,
        )
    average_axis.set_title("Dataset average (common sizes only)")
    average_axis.set_xscale("log")
    average_axis.set_ylim(0, 1)
    average_axis.set_xlabel("Training rows (shared across datasets)")
    average_axis.set_ylabel("ROC-AUC")
    average_axis.grid(alpha=0.25)
    average_axis.legend(title="Model")

    for ax in axes.flat[panel_count:]:
        ax.set_visible(False)
    figure.suptitle(
        "ROC-AUC versus training size; dataset panels show fold mean +/- std, "
        "and the average panel shows mean +/- std across datasets."
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--without-tabpfn",
        action="store_true",
        help="Save available-model curves only; no TabPFN crossover analysis",
    )
    args = parser.parse_args()
    results = pd.read_csv(RESULTS_PATH)
    if "tabpfn" not in set(results["model"].unique()):
        if not args.without_tabpfn:
            parser.error(
                "TabPFN results are missing; use --without-tabpfn for an "
                "explicit partial plot"
            )
        output_path = FIGURE_PATH.with_name(
            "learning_curves_without_tabpfn.pdf"
        )
        plot_learning_curves(results, output_path)
        print(
            f"Saved {output_path}; TabPFN gap/crossover analysis remains pending"
        )
        return

    plot_learning_curves(results)
    gaps, crossovers = learning_curve_gap_tables(results)
    gaps.to_csv(GAPS_PATH, index=False)
    crossovers.to_csv(CROSSOVERS_PATH, index=False)
    print(f"Saved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
