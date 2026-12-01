"""Ablation study: change one component at a time and measure what it costs.

Every ablation is run on the same saved outer folds as the main experiment and
compared, fold by fold, with the reference model from the main table (tuned
hyperparameters from results/tuning.csv, same preprocessing).

Ablations
- no_tuning          tuned models -> library defaults (is the 30-trial search
                     worth it? TabPFN's claim is that it needs no tuning)
- no_scaling         StandardScaler removed for logreg and k-NN (re-tuned with
                     the same grid and inner 3-fold CV)
- ordinal_encoding   one-hot -> ordinal encoding of categorical features for
                     the tree models (credit-g, bank-marketing)
- zeros_as_missing   diabetes: physiologically impossible zeros in plas, pres,
                     skin, insu and mass treated as missing and median-imputed
                     (this one ADDS a cleaning step the main pipeline lacks)
- drop_duration      bank-marketing: remove V12 (last-call duration). It is
                     only known after the call ends, so the UCI description
                     says it should be discarded for a realistic model
- single_tabpfn      TabPFN with n_estimators=1 instead of its default
                     internal ensemble (only with --models including tabpfn)

A change is called meaningful only when the mean paired ROC-AUC change is
larger than the standard deviation of the paired fold differences, the same
rule as the main comparison.

Outputs: results/ablation.csv (per fold), results/ablation_summary.csv,
         figures/ablation.pdf
Run:     python src/run_ablation.py
         python src/run_ablation.py --models tabpfn   (after TabPFN login)
         python src/run_ablation.py --plot-only
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from data import DATASETS, SEED, load
from evaluate import calculate_metrics, save_rows
from final_models import final_model
from preprocess import make_preprocessor
from run_baselines import INNER, make_knn, make_logreg


RESULTS_PATH = Path("results/ablation.csv")
SUMMARY_PATH = Path("results/ablation_summary.csv")
FIGURE_PATH = Path("figures/ablation.pdf")
KEY = ["ablation", "dataset", "model", "fold", "variant"]
DIABETES_ZERO_COLUMNS = ["plas", "pres", "skin", "insu", "mass"]
CATEGORICAL_DATASETS = ("credit-g", "bank-marketing")
DEFAULT_MODELS = ("logreg", "knn", "random_forest", "xgboost")


# ---------------------------------------------------------------- variants
def no_tuning(model_name, dataset, fold):
    return final_model(model_name, dataset, fold, tuned=False)


def no_scaling(model_name, dataset, fold):
    factory = {"logreg": make_logreg, "knn": make_knn}[model_name]
    search = factory()
    pipeline = clone(search.estimator)
    pipeline.set_params(prep=make_preprocessor(scale=False))
    return GridSearchCV(pipeline, search.param_grid, cv=INNER,
                        scoring="roc_auc_ovr", n_jobs=-1)


def ordinal_preprocessor():
    categorical = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OrdinalEncoder(handle_unknown="use_encoded_value",
                               unknown_value=-1)),
    ])
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"),
         make_column_selector(dtype_include="number")),
        ("cat", categorical, make_column_selector(dtype_exclude="number")),
    ])


def ordinal_encoding(model_name, dataset, fold):
    model = final_model(model_name, dataset, fold)
    model.set_params(prep=ordinal_preprocessor())
    return model


def zeros_to_missing(X):
    X = X.copy()
    X[DIABETES_ZERO_COLUMNS] = X[DIABETES_ZERO_COLUMNS].replace(0, np.nan)
    return X


def drop_duration(X):
    return X.drop(columns=["V12"])


def single_tabpfn(model_name, dataset, fold):
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(n_estimators=1, random_state=SEED)


# Each ablation: which models and datasets it applies to, how to build the
# ablated model, and an optional transform of the feature table.
ABLATIONS = {
    "no_tuning": dict(models=("logreg", "knn", "random_forest", "xgboost"),
                      datasets=None, build=no_tuning),
    "no_scaling": dict(models=("logreg", "knn"), datasets=None, build=no_scaling),
    "ordinal_encoding": dict(models=("random_forest", "xgboost"),
                             datasets=CATEGORICAL_DATASETS, build=ordinal_encoding),
    "zeros_as_missing": dict(models=("logreg", "knn", "random_forest", "xgboost", "tabpfn"),
                             datasets=("diabetes",), build=None,
                             transform=zeros_to_missing),
    "drop_duration": dict(models=("logreg", "knn", "random_forest", "xgboost", "tabpfn"),
                          datasets=("bank-marketing",), build=None,
                          transform=drop_duration),
    "single_tabpfn": dict(models=("tabpfn",), datasets=None, build=single_tabpfn),
}


# ---------------------------------------------------------------- running
def load_splits(dataset):
    with Path(f"splits/{dataset}.json").open(encoding="utf-8") as split_file:
        return json.load(split_file)


def existing_keys():
    if not RESULTS_PATH.exists():
        return set()
    done = pd.read_csv(RESULTS_PATH)
    return {tuple(row) for row in done[KEY].itertuples(index=False)}


def fit_and_score(model, X, y, split):
    train, test = split["train"], split["test"]
    model.fit(X.iloc[train], y[train])
    probabilities = model.predict_proba(X.iloc[test])
    return calculate_metrics(y[test], probabilities, model.classes_)


def run_ablations(ablations, datasets, models, folds):
    done = existing_keys()
    for name in ablations:
        spec = ABLATIONS[name]
        for dataset in spec["datasets"] or datasets:
            if dataset not in datasets:
                continue
            X, y = load(dataset)
            y = LabelEncoder().fit_transform(y)
            X_ablated = spec.get("transform", lambda frame: frame)(X)
            splits = load_splits(dataset)
            for model_name in spec["models"]:
                if model_name not in models:
                    continue
                for fold in folds:
                    for variant in ("reference", "ablated"):
                        key = (name, dataset, model_name, fold, variant)
                        if key in done:
                            continue
                        if variant == "reference":
                            model = final_model(model_name, dataset, fold)
                            features = X
                        else:
                            build = spec["build"] or final_model
                            model = build(model_name, dataset, fold)
                            features = X_ablated
                        metrics = fit_and_score(model, features, y, splits[fold])
                        row = dict(zip(KEY, key), **metrics)
                        save_rows(RESULTS_PATH, [row], KEY)
                        done.add(key)
                    print(f"{name:>17} {dataset:>15} {model_name:>14} fold {fold} done")


# ---------------------------------------------------------------- summary
def summarise(results):
    reference = results[results["variant"] == "reference"]
    ablated = results[results["variant"] == "ablated"]
    paired = reference.merge(
        ablated, on=["ablation", "dataset", "model", "fold"],
        suffixes=("_reference", "_ablated"),
    )
    rows = []
    for (name, dataset, model), group in paired.groupby(
        ["ablation", "dataset", "model"]
    ):
        row = {"ablation": name, "dataset": dataset, "model": model,
               "folds": len(group)}
        for metric in ("roc_auc", "accuracy", "f1_macro"):
            change = group[f"{metric}_ablated"] - group[f"{metric}_reference"]
            row[f"{metric}_reference"] = group[f"{metric}_reference"].mean()
            row[f"{metric}_ablated"] = group[f"{metric}_ablated"].mean()
            row[f"{metric}_change"] = change.mean()
            row[f"{metric}_change_std"] = change.std(ddof=1)
        change, spread = row["roc_auc_change"], row["roc_auc_change_std"]
        if change > spread:
            row["decision"] = "ablated better"
        elif change < -spread:
            row["decision"] = "ablated worse"
        else:
            row["decision"] = "no clear change"
        rows.append(row)
    return pd.DataFrame(rows)


def plot_ablation(summary):
    summary = summary.copy()
    summary["row"] = summary["ablation"] + " | " + summary["model"]
    row_order = [r for name in ABLATIONS for r in sorted(
        summary.loc[summary["ablation"] == name, "row"].unique())]
    datasets = sorted(summary["dataset"].unique())
    change = summary.pivot(index="row", columns="dataset",
                           values="roc_auc_change").reindex(index=row_order, columns=datasets)
    spread = summary.pivot(index="row", columns="dataset",
                           values="roc_auc_change_std").reindex(index=row_order, columns=datasets)
    limit = max(float(np.nanmax(np.abs(change.to_numpy()))), 1e-3)

    figure, axis = plt.subplots(figsize=(1.5 * len(datasets) + 3.5,
                                         0.42 * len(row_order) + 1.6))
    image = axis.imshow(change.to_numpy(), cmap="RdBu", vmin=-limit, vmax=limit,
                        aspect="auto")
    for i in range(change.shape[0]):
        for j in range(change.shape[1]):
            value = change.iat[i, j]
            if np.isnan(value):
                continue
            star = "*" if abs(value) > spread.iat[i, j] else ""
            axis.text(j, i, f"{value:+.3f}{star}", ha="center", va="center",
                      fontsize=7,
                      color="white" if abs(value) > 0.6 * limit else "black")
    axis.set_xticks(range(len(datasets)), datasets, rotation=30, ha="right")
    axis.set_yticks(range(len(row_order)), row_order, fontsize=8)
    axis.set_xlabel("Dataset")
    axis.set_ylabel("Ablation | model")
    figure.colorbar(image, ax=axis, label="ROC-AUC change (ablated - reference)")
    axis.set_title("Ablation: mean paired ROC-AUC change over 5 outer folds\n"
                   "* = change larger than the fold-to-fold std; blank = not applicable",
                   fontsize=9)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, format="pdf", bbox_inches="tight")
    plt.close(figure)
    print("saved", FIGURE_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS,
                        default=list(ABLATIONS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS,
                        default=list(DATASETS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS),
                        choices=("logreg", "knn", "random_forest", "xgboost", "tabpfn"))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if not args.plot_only:
        run_ablations(args.ablations, args.datasets, args.models, args.folds)
    summary = summarise(pd.read_csv(RESULTS_PATH))
    summary.to_csv(SUMMARY_PATH, index=False)
    print("saved", SUMMARY_PATH)
    plot_ablation(summary)


if __name__ == "__main__":
    main()
