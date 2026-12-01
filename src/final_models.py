"""Final (already tuned) models, rebuilt from results/tuning.csv.

Used by the cost profiling and ablation scripts so they reuse the exact
hyperparameters chosen in the main experiment instead of re-running the
search. The pipelines come from the same factories as the main runs, so the
preprocessing is identical.
"""
import ast
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier

from models import make_random_forest_pipeline, make_tabpfn, make_xgboost_pipeline
from run_baselines import make_knn, make_logreg


TUNING_PATH = Path("results/tuning.csv")
MODEL_NAMES = ("majority", "logreg", "knn", "random_forest", "xgboost", "tabpfn")
TUNED_MODELS = ("logreg", "knn", "random_forest", "xgboost")


@lru_cache(maxsize=1)
def _tuning_table():
    return pd.read_csv(TUNING_PATH)


def best_params(dataset, model_name, fold):
    tuning = _tuning_table()
    rows = tuning[
        (tuning["dataset"] == dataset)
        & (tuning["model"] == model_name)
        & (tuning["fold"] == fold)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one tuning row for {dataset}/{model_name}/fold {fold}, "
            f"found {len(rows)}"
        )
    return ast.literal_eval(rows.iloc[0]["best_params"])


def base_pipeline(model_name):
    """Untuned pipeline with library defaults (what the search starts from)."""
    if model_name == "majority":
        return DummyClassifier(strategy="prior")
    if model_name == "logreg":
        return clone(make_logreg().estimator)
    if model_name == "knn":
        return clone(make_knn().estimator)
    if model_name == "random_forest":
        return make_random_forest_pipeline()
    if model_name == "xgboost":
        return make_xgboost_pipeline()
    if model_name == "tabpfn":
        return make_tabpfn()
    raise ValueError(f"Unknown model: {model_name}")


def final_model(model_name, dataset, fold, tuned=True):
    """Model as evaluated in the main table for this dataset and outer fold."""
    model = base_pipeline(model_name)
    if tuned and model_name in TUNED_MODELS:
        model.set_params(**best_params(dataset, model_name, fold))
    return model
