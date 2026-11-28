import json, time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from data import load

OUT = Path("results/main_results.csv")
TUNE_OUT = Path("results/tuning.csv")

def _save(new, path, dataset, model_name):
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old.dataset == dataset) & (old.model == model_name))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)

def evaluate(model_name, make_model, dataset):
    X, y = load(dataset)
    y = LabelEncoder().fit_transform(y)
    splits = json.load(open(f"splits/{dataset}.json"))
    n_classes = len(np.unique(y))
    rows, tune_rows = [], []
    for k, s in enumerate(splits):
        tr, te = s["train"], s["test"]
        model = make_model()
        t0 = time.time()
        model.fit(X.iloc[tr], y[tr])
        fit_t = time.time() - t0
        if hasattr(model, "best_params_"):
            tune_rows.append({"dataset": dataset, "model": model_name,
                              "fold": k, "best_params": str(model.best_params_)})
        t0 = time.time()
        proba = model.predict_proba(X.iloc[te])
        pred_t = time.time() - t0
        pred = model.classes_[proba.argmax(axis=1)]
        if n_classes == 2:
            auc = roc_auc_score(y[te], proba[:, 1])
        else:
            auc = roc_auc_score(y[te], proba, multi_class="ovr", average="macro")
        rows.append({
            "dataset": dataset, "model": model_name, "fold": k,
            "roc_auc": auc,
            "accuracy": accuracy_score(y[te], pred),
            "f1_macro": f1_score(y[te], pred, average="macro"),
            "fit_time": fit_t, "predict_time": pred_t,
        })
    _save(pd.DataFrame(rows), OUT, dataset, model_name)
    if tune_rows:
        _save(pd.DataFrame(tune_rows), TUNE_OUT, dataset, model_name)
    print(model_name, dataset, "AUC mean:", round(float(np.mean([r["roc_auc"] for r in rows])), 4))

if __name__ == "__main__":
    from sklearn.dummy import DummyClassifier
    from data import DATASETS
    for d in DATASETS:
        evaluate("majority", lambda: DummyClassifier(strategy="prior"), d)