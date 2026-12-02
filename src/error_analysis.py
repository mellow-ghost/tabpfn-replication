"""Confusion matrices and concrete failure examples from out-of-fold predictions.

Reads results/oof_predictions.csv (written by run_oof_predictions.py), so no
model is refit here. For every dataset/model pair it saves:

- figures/confusion_matrix_<dataset>.pdf  (row-normalised, counts annotated)
- results/confusion_pairs.csv             (most frequent true -> predicted mistakes)
- results/error_examples.csv              (most confident wrong predictions,
                                           with their raw feature values)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder

from data import load


PREDICTIONS_PATH = Path("results/oof_predictions.csv")
EXAMPLES_PATH = Path("results/error_examples.csv")
PAIRS_PATH = Path("results/confusion_pairs.csv")
FIGURE_DIR = Path("figures")


def class_names(dataset):
    """Original label names in the order LabelEncoder used for the splits."""
    _, y = load(dataset)
    return [str(name) for name in LabelEncoder().fit(y).classes_]


def oof_table(predictions):
    """One row per test sample: true label, predicted label, probabilities."""
    targets = predictions[["row_index", "fold", "true_label"]].drop_duplicates()
    if targets["row_index"].duplicated().any():
        raise ValueError("A row appears in more than one outer test fold")
    probabilities = predictions.pivot(
        index="row_index", columns="class_label", values="probability"
    ).sort_index()
    if probabilities.isna().any().any():
        raise ValueError("OOF predictions are missing class probabilities")
    table = targets.set_index("row_index").loc[probabilities.index].copy()
    classes = probabilities.columns.to_numpy()
    values = probabilities.to_numpy()
    table["predicted_label"] = classes[values.argmax(axis=1)]
    table["confidence"] = values.max(axis=1)
    true_columns = np.searchsorted(classes, table["true_label"].to_numpy())
    table["true_class_probability"] = values[
        np.arange(len(values)), true_columns
    ]
    return table, classes


def unusual_features(X, y, row_index, top_k=3):
    """Numeric features where a row sits furthest from its true class mean.

    Reported in class standard deviations, to help explain each failure.
    """
    numeric = X.select_dtypes(include="number")
    if numeric.empty:
        return ""
    same_class = numeric[y == y[row_index]]
    spread = same_class.std(ddof=0).replace(0, np.nan)
    z_scores = (numeric.loc[row_index] - same_class.mean()) / spread
    z_scores = z_scores.dropna()
    top = z_scores.reindex(z_scores.abs().sort_values(ascending=False).index)
    return "; ".join(f"{name} {value:+.1f} sd" for name, value in top.head(top_k).items())


def confusion_pairs(table, names, dataset, model):
    wrong = table[table["true_label"] != table["predicted_label"]]
    counts = (
        wrong.groupby(["true_label", "predicted_label"]).size()
        .sort_values(ascending=False)
    )
    class_totals = table["true_label"].value_counts()
    rows = []
    for (true_label, predicted_label), count in counts.items():
        rows.append({
            "dataset": dataset,
            "model": model,
            "true_class": names[int(true_label)],
            "predicted_class": names[int(predicted_label)],
            "count": int(count),
            "share_of_true_class": count / class_totals[true_label],
            "share_of_all_errors": count / len(wrong),
        })
    return rows


def error_examples(table, names, X, y, dataset, model, n_examples):
    wrong = table[table["true_label"] != table["predicted_label"]]
    wrong = wrong.sort_values("confidence", ascending=False).head(n_examples)
    rows = []
    for row_index, row in wrong.iterrows():
        features = X.loc[row_index].to_dict()
        rows.append({
            "dataset": dataset,
            "model": model,
            "row_index": int(row_index),
            "fold": int(row["fold"]),
            "true_class": names[int(row["true_label"])],
            "predicted_class": names[int(row["predicted_label"])],
            "confidence": float(row["confidence"]),
            "true_class_probability": float(row["true_class_probability"]),
            "unusual_features": unusual_features(X, y, row_index),
            "features": "; ".join(f"{key}={value}" for key, value in features.items()),
        })
    return rows


def plot_confusions(matrices, dataset, names):
    models = list(matrices)
    figure, axes = plt.subplots(
        1, len(models), figsize=(4.2 * len(models) + 0.8, 4.2), squeeze=False
    )
    for axis, model in zip(axes[0], models):
        counts = matrices[model]
        normalised = counts / counts.sum(axis=1, keepdims=True)
        image = axis.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
        for i in range(counts.shape[0]):
            for j in range(counts.shape[1]):
                axis.text(
                    j, i, f"{counts[i, j]}\n{normalised[i, j]:.0%}",
                    ha="center", va="center", fontsize=7,
                    color="white" if normalised[i, j] > 0.6 else "black",
                )
        axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
        axis.set_yticks(range(len(names)), names)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(model)
    figure.colorbar(image, ax=axes[0].tolist(), shrink=0.8, label="Share of true class")
    figure.suptitle(f"{dataset}: out-of-fold confusion matrices (all 5 test folds)")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"confusion_matrix_{dataset}.pdf"
    figure.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(figure)
    return path


def run_error_analysis(predictions, datasets=None, models=None, n_examples=10):
    datasets = datasets or sorted(predictions["dataset"].unique())
    example_rows, pair_rows = [], []
    for dataset in datasets:
        selected = predictions[predictions["dataset"] == dataset]
        dataset_models = models or sorted(selected["model"].unique())
        X, y_raw = load(dataset)
        y = LabelEncoder().fit_transform(y_raw)
        names = class_names(dataset)
        matrices = {}
        for model in dataset_models:
            model_rows = selected[selected["model"] == model]
            if model_rows.empty:
                raise ValueError(f"No OOF predictions for {dataset}/{model}")
            table, classes = oof_table(model_rows)
            matrices[model] = confusion_matrix(
                table["true_label"], table["predicted_label"], labels=classes
            )
            pair_rows += confusion_pairs(table, names, dataset, model)
            example_rows += error_examples(
                table, names, X, y, dataset, model, n_examples
            )
            n_errors = int((table["true_label"] != table["predicted_label"]).sum())
            print(f"{dataset} {model}: {n_errors} errors out of {len(table)} rows")
        print("saved", plot_confusions(matrices, dataset, names))
    return pd.DataFrame(example_rows), pd.DataFrame(pair_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--examples", type=int, default=10,
                        help="Most confident errors to keep per dataset/model")
    args = parser.parse_args()
    predictions = pd.read_csv(PREDICTIONS_PATH)
    examples, pairs = run_error_analysis(
        predictions, args.datasets, args.models, args.examples
    )
    examples.to_csv(EXAMPLES_PATH, index=False)
    pairs.to_csv(PAIRS_PATH, index=False)
    print(f"Saved {EXAMPLES_PATH} and {PAIRS_PATH}")


if __name__ == "__main__":
    main()
