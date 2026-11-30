import json, time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from data import load

OUT = Path("results/main_results.csv")
TUNE_OUT = Path("results/tuning.csv")


def calculate_metrics(y_true, probabilities, classes):
    if probabilities.shape != (len(y_true), len(classes)):
        raise ValueError(
            f"Probability shape {probabilities.shape} does not match "
            f"{(len(y_true), len(classes))}"
        )
    predictions = classes[probabilities.argmax(axis=1)]
    if len(classes) == 2:
        auc = roc_auc_score(y_true, probabilities[:, 1])
    else:
        auc = roc_auc_score(
            y_true, probabilities, multi_class="ovr", average="macro"
        )
    return {
        "roc_auc": auc,
        "accuracy": accuracy_score(y_true, predictions),
        "f1_macro": f1_score(y_true, predictions, average="macro"),
    }


def save_rows(path, rows, key_columns):
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keys = new[key_columns].drop_duplicates()
        old = old.merge(keys.assign(_replace=True), on=key_columns, how="left")
        old = old[old["_replace"].isna()].drop(columns="_replace")
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    new.to_csv(temporary_path, index=False)
    temporary_path.replace(path)

def evaluate(model_name, make_model, dataset, folds=None):
    X, y = load(dataset)
    y = LabelEncoder().fit_transform(y)
    splits = json.load(open(f"splits/{dataset}.json"))
    invalid_folds = (
        set(folds).difference(range(len(splits)))
        if folds is not None else set()
    )
    if invalid_folds:
        raise ValueError(f"Unknown outer fold(s): {sorted(invalid_folds)}")
    rows = []
    existing_results = set()
    existing_tuning = set()
    if OUT.exists():
        prior = pd.read_csv(OUT)
        existing_results = {
            (row.dataset, row.model, int(row.fold))
            for row in prior.itertuples()
        }
    if TUNE_OUT.exists():
        prior = pd.read_csv(TUNE_OUT)
        existing_tuning = {
            (row.dataset, row.model, int(row.fold))
            for row in prior.itertuples()
        }
    for k, s in enumerate(splits):
        if folds is not None and k not in folds:
            continue
        key = (dataset, model_name, k)
        model = make_model()
        is_tuned = isinstance(model, (GridSearchCV, RandomizedSearchCV))
        if key in existing_results and (not is_tuned or key in existing_tuning):
            continue
        tr, te = s["train"], s["test"]
        t0 = time.time()
        model.fit(X.iloc[tr], y[tr])
        fit_t = time.time() - t0
        if hasattr(model, "best_params_"):
            tune_row = {"dataset": dataset, "model": model_name,
                        "fold": k, "best_params": str(model.best_params_)}
            save_rows(TUNE_OUT, [tune_row], ["dataset", "model", "fold"])
            existing_tuning.add(key)
        t0 = time.time()
        proba = model.predict_proba(X.iloc[te])
        pred_t = time.time() - t0
        metrics = calculate_metrics(y[te], proba, model.classes_)
        result_row = {
            "dataset": dataset, "model": model_name, "fold": k,
            **metrics,
            "fit_time": fit_t, "predict_time": pred_t,
        }
        save_rows(OUT, [result_row], ["dataset", "model", "fold"])
        rows.append(result_row)
        existing_results.add(key)
    if rows:
        print(model_name, dataset, "AUC mean:", round(float(np.mean([r["roc_auc"] for r in rows])), 4))
    else:
        print(model_name, dataset, "already complete")

if __name__ == "__main__":
    from sklearn.dummy import DummyClassifier
    from data import DATASETS
    for d in DATASETS:
        evaluate("majority", lambda: DummyClassifier(strategy="prior"), d)