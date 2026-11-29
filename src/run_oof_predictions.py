import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from data import DATASETS, load
from evaluate import save_rows
from models import (
    make_random_forest_pipeline,
    make_tabpfn,
    make_xgboost_pipeline,
)


PREDICTIONS_PATH = Path("results/oof_predictions.csv")
TUNING_PATH = Path("results/tuning.csv")
MODEL_NAMES = ("tabpfn", "xgboost", "random_forest")


def _best_params(dataset, model_name, fold):
    tuning = pd.read_csv(TUNING_PATH)
    rows = tuning[
        (tuning["dataset"] == dataset)
        & (tuning["model"] == model_name)
        & (tuning["fold"] == fold)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one tuning row for {dataset}/{model_name}/fold {fold}"
        )
    return ast.literal_eval(rows.iloc[0]["best_params"])


def _make_model(model_name, dataset, fold):
    if model_name == "tabpfn":
        return make_tabpfn()
    if model_name == "xgboost":
        pipeline = make_xgboost_pipeline()
    elif model_name == "random_forest":
        pipeline = make_random_forest_pipeline()
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    pipeline.set_params(**_best_params(dataset, model_name, fold))
    return pipeline


def _existing_prediction_keys(dataset, model_name, fold):
    if not PREDICTIONS_PATH.exists():
        return set()
    predictions = pd.read_csv(PREDICTIONS_PATH)
    selected = predictions[
        (predictions["dataset"] == dataset)
        & (predictions["model"] == model_name)
        & (predictions["fold"] == fold)
    ]
    return {
        (int(row.row_index), int(row.class_label))
        for row in selected.itertuples()
    }


def run_oof_predictions(datasets, models):
    for dataset in datasets:
        X, y = load(dataset)
        y = LabelEncoder().fit_transform(y)
        with Path(f"splits/{dataset}.json").open(encoding="utf-8") as split_file:
            splits = json.load(split_file)

        for fold, split in enumerate(splits):
            test_indices = np.asarray(split["test"], dtype=int)
            classes = np.unique(y)
            expected_keys = {
                (int(row_index), int(class_label))
                for row_index in test_indices
                for class_label in classes
            }
            for model_name in models:
                existing = _existing_prediction_keys(
                    dataset, model_name, fold
                )
                if expected_keys.issubset(existing):
                    continue

                model = _make_model(model_name, dataset, fold)
                train_indices = np.asarray(split["train"], dtype=int)
                model.fit(X.iloc[train_indices], y[train_indices])
                probabilities = model.predict_proba(X.iloc[test_indices])
                if probabilities.shape != (len(test_indices), len(model.classes_)):
                    raise ValueError(
                        f"{model_name} returned probability shape "
                        f"{probabilities.shape}"
                    )

                rows = []
                for row_position, row_index in enumerate(test_indices):
                    for column, class_label in enumerate(model.classes_):
                        rows.append({
                            "dataset": dataset,
                            "model": model_name,
                            "fold": fold,
                            "row_index": int(row_index),
                            "true_label": int(y[row_index]),
                            "class_label": int(class_label),
                            "probability": float(
                                probabilities[row_position, column]
                            ),
                        })
                save_rows(
                    PREDICTIONS_PATH,
                    rows,
                    ["dataset", "model", "fold", "row_index", "class_label"],
                )
                print(dataset, model_name, "fold", fold, "saved OOF predictions")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument(
        "--models",
        nargs=2,
        choices=MODEL_NAMES,
        required=True,
        help="Best model and strongest competitor from the completed summary",
    )
    args = parser.parse_args()
    if args.models[0] == args.models[1]:
        parser.error("--models must name two different models")
    run_oof_predictions(args.datasets or DATASETS, args.models)


if __name__ == "__main__":
    main()
