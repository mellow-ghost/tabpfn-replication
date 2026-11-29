import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)


PREDICTIONS_PATH = Path("results/oof_predictions.csv")
METRICS_PATH = Path("results/oof_curve_metrics.csv")
FIGURE_DIR = Path("figures")


def _curves_for_model(predictions):
    targets = predictions[["row_index", "true_label"]].drop_duplicates()
    if targets["row_index"].duplicated().any():
        raise ValueError("A row has conflicting out-of-fold target labels")
    probabilities = predictions.pivot(
        index="row_index", columns="class_label", values="probability"
    ).sort_index()
    if probabilities.isna().any().any():
        raise ValueError("OOF predictions are missing class probabilities")
    targets = targets.set_index("row_index").loc[probabilities.index]
    classes = probabilities.columns.to_numpy()
    y_true = targets["true_label"].to_numpy()
    y_probability = probabilities.to_numpy()
    if not np.array_equal(np.unique(y_true), classes):
        raise ValueError("OOF probabilities and true labels have different classes")

    y_binary = np.column_stack([y_true == label for label in classes]).astype(int)
    supports = y_binary.sum(axis=0)
    imbalance_ratio = float(supports.max() / supports.min())
    imbalanced = imbalance_ratio >= 2.0
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve(y_binary[:, 1], y_probability[:, 1])
        precision, recall, _ = precision_recall_curve(
            y_binary[:, 1], y_probability[:, 1]
        )
        return {
            "classes": classes,
            "imbalanced": imbalanced,
            "roc_x": fpr,
            "roc_y": tpr,
            "roc_auc": float(auc(fpr, tpr)),
            "pr_x": recall,
            "pr_y": precision,
            "pr_auc": (
                float(average_precision_score(y_binary[:, 1], y_probability[:, 1]))
                if imbalanced else np.nan
            ),
        }

    fpr_values, tpr_values = [], []
    recall_grid = np.linspace(0, 1, 101)
    precision_values, average_precisions = [], []

    for index in range(len(classes)):
        fpr, tpr, _ = roc_curve(y_binary[:, index], y_probability[:, index])
        fpr_values.append(fpr)
        tpr_values.append(tpr)
        precision, recall, _ = precision_recall_curve(
            y_binary[:, index], y_probability[:, index]
        )
        precision_values.append(
            np.interp(recall_grid, recall[::-1], precision[::-1])
        )
        average_precisions.append(
            average_precision_score(
                y_binary[:, index], y_probability[:, index]
            )
        )

    common_fpr = np.unique(np.concatenate(fpr_values))
    mean_tpr = np.mean([
        np.interp(common_fpr, fpr, tpr)
        for fpr, tpr in zip(fpr_values, tpr_values)
    ], axis=0)
    mean_precision = np.mean(precision_values, axis=0)
    return {
        "classes": classes,
        "imbalanced": imbalanced,
        "roc_x": common_fpr,
        "roc_y": mean_tpr,
        "roc_auc": float(auc(common_fpr, mean_tpr)),
        "pr_x": recall_grid,
        "pr_y": mean_precision,
        "pr_auc": float(np.mean(average_precisions)) if imbalanced else np.nan,
    }


def plot_oof_curves(predictions, datasets, models):
    metric_rows = []
    for dataset in datasets:
        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        for model in models:
            selected = predictions[
                (predictions["dataset"] == dataset)
                & (predictions["model"] == model)
            ]
            if selected.empty:
                raise ValueError(
                    f"Missing OOF predictions for {dataset}/{model}"
                )
            curves = _curves_for_model(selected)
            label = f"{model} (ROC-AUC {curves['roc_auc']:.3f})"
            axes[0].plot(curves["roc_x"], curves["roc_y"], label=label)

            pr_label = model
            if curves["imbalanced"]:
                pr_label += f" (PR-AUC {curves['pr_auc']:.3f})"
            axes[1].plot(curves["pr_x"], curves["pr_y"], label=pr_label)
            metric_rows.append({
                "dataset": dataset,
                "model": model,
                "n_classes": len(curves["classes"]),
                "imbalanced": curves["imbalanced"],
                "roc_auc": curves["roc_auc"],
                "pr_auc": curves["pr_auc"],
            })

        axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
        axes[0].set_title("ROC (one-vs-rest macro)")
        axes[0].set_xlabel("False positive rate")
        axes[0].set_ylabel("True positive rate")
        axes[0].legend()
        axes[1].set_title("Precision-recall (one-vs-rest macro)")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend()
        figure.suptitle(
            f"{dataset}: out-of-fold ROC and precision-recall curves"
        )
        figure.tight_layout()
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            FIGURE_DIR / f"oof_roc_pr_{dataset}.pdf",
            format="pdf",
            bbox_inches="tight",
        )
        plt.close(figure)
    return pd.DataFrame(metric_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--models", nargs=2, required=True)
    args = parser.parse_args()
    predictions = pd.read_csv(PREDICTIONS_PATH)
    metrics = plot_oof_curves(predictions, args.datasets, args.models)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False)
    print(f"Saved OOF curves to {FIGURE_DIR} and metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
