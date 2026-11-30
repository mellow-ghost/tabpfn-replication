import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder

from data import DATASETS, SEED, load
from evaluate import calculate_metrics, save_rows
from models import make_random_forest, make_tabpfn, make_xgboost


RESULTS_PATH = Path("results/learning_curves.csv")
TUNING_PATH = Path("results/learning_curve_tuning.csv")
DEFAULT_SIZES = (100, 200, 500, 1000, 2000, 5000, 10000)
MODEL_FACTORIES = {
    "tabpfn": make_tabpfn,
    "xgboost": make_xgboost,
    "random_forest": make_random_forest,
}


def nested_stratified_order(y, max_size, seed):
    y = np.asarray(y)
    if max_size < 1:
        raise ValueError("max_size must be positive")
    max_size = min(max_size, len(y))
    rng = np.random.RandomState(seed)
    classes, class_counts = np.unique(y, return_counts=True)
    class_indices = [
        rng.permutation(np.flatnonzero(y == label))
        for label in classes
    ]
    proportions = class_counts / class_counts.sum()
    selected_per_class = np.zeros(len(classes), dtype=int)
    positions = np.zeros(len(classes), dtype=int)
    order = []

    for selected_size in range(1, max_size + 1):
        deficits = selected_size * proportions - selected_per_class
        available = positions < class_counts
        deficits[~available] = -np.inf
        candidates = np.flatnonzero(
            np.isclose(deficits, np.max(deficits))
        )
        class_index = int(rng.choice(candidates))
        order.append(class_indices[class_index][positions[class_index]])
        positions[class_index] += 1
        selected_per_class[class_index] += 1

    return np.asarray(order, dtype=int)


def _existing_keys(path, key_columns):
    if not path.exists():
        return set()
    frame = pd.read_csv(path)
    return {
        tuple(getattr(row, column) for column in key_columns)
        for row in frame.itertuples(index=False)
    }


def run_learning_curves(datasets, models, sizes=DEFAULT_SIZES, folds=None):
    result_keys = _existing_keys(
        RESULTS_PATH, ["dataset", "model", "fold", "train_size"]
    )
    tuning_keys = _existing_keys(
        TUNING_PATH, ["dataset", "model", "fold", "train_size"]
    )
    for dataset in datasets:
        X, y = load(dataset)
        y = LabelEncoder().fit_transform(y)
        with Path(f"splits/{dataset}.json").open(encoding="utf-8") as split_file:
            splits = json.load(split_file)

        invalid_folds = (
            set(folds).difference(range(len(splits)))
            if folds is not None else set()
        )
        if invalid_folds:
            raise ValueError(f"Unknown outer fold(s): {sorted(invalid_folds)}")
        for fold, split in enumerate(splits):
            if folds is not None and fold not in folds:
                continue
            train_indices = np.asarray(split["train"], dtype=int)
            test_indices = np.asarray(split["test"], dtype=int)
            order = nested_stratified_order(
                y[train_indices],
                len(train_indices),
                SEED + fold,
            )
            train_sizes = sorted({
                min(int(size), len(train_indices)) for size in sizes
            })

            for train_size in train_sizes:
                subset_indices = train_indices[order[:train_size]]
                for model_name in models:
                    key = (dataset, model_name, fold, train_size)
                    model = MODEL_FACTORIES[model_name]()
                    tuned = isinstance(
                        model, (GridSearchCV, RandomizedSearchCV)
                    )
                    if key in result_keys and (
                        not tuned or key in tuning_keys
                    ):
                        continue

                    start = time.time()
                    model.fit(X.iloc[subset_indices], y[subset_indices])
                    fit_time = time.time() - start
                    if tuned:
                        tuning_row = {
                            "dataset": dataset,
                            "model": model_name,
                            "fold": fold,
                            "train_size": train_size,
                            "best_params": str(model.best_params_),
                        }
                        save_rows(
                            TUNING_PATH,
                            [tuning_row],
                            ["dataset", "model", "fold", "train_size"],
                        )
                        tuning_keys.add(key)

                    start = time.time()
                    probabilities = model.predict_proba(X.iloc[test_indices])
                    predict_time = time.time() - start
                    metrics = calculate_metrics(
                        y[test_indices], probabilities, model.classes_
                    )
                    result_row = {
                        "dataset": dataset,
                        "model": model_name,
                        "fold": fold,
                        "train_size": train_size,
                        **metrics,
                        "fit_time": fit_time,
                        "predict_time": predict_time,
                    }
                    save_rows(
                        RESULTS_PATH,
                        [result_row],
                        ["dataset", "model", "fold", "train_size"],
                    )
                    result_keys.add(key)
                    print(
                        dataset, model_name, "fold", fold,
                        "train_size", train_size,
                        "ROC-AUC", round(metrics["roc_auc"], 4),
                    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(MODEL_FACTORIES),
        default=tuple(MODEL_FACTORIES),
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--folds", nargs="+", type=int)
    args = parser.parse_args()

    if any(size < 1 for size in args.sizes):
        parser.error("--sizes must contain positive integers")
    run_learning_curves(
        args.datasets or DATASETS,
        args.models,
        args.sizes,
        set(args.folds) if args.folds else None,
    )


if __name__ == "__main__":
    main()
