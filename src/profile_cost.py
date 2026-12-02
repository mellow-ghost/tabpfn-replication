"""Time and memory cost of every model (RQ3).

For each dataset, outer fold and model, the final model (tuned hyperparameters
from results/tuning.csv) is fitted on the outer training fold and predicts the
outer test fold. Each job runs in a fresh process so memory readings do not
leak between models:

- fit_time / predict_time: wall-clock seconds
- peak_memory_mb: peak process memory (RSS) during fit + predict, minus the
  memory already in use after loading the data
- gpu_peak_memory_mb: peak CUDA memory (TabPFN on a GPU only)

Search time for the tuned models is taken from results/main_results.csv
(its fit_time includes the 30-trial search), so the summary reports both the
cost of the final model and the full search-plus-fit cost.

Outputs: results/cost.csv, results/cost_summary.csv, figures/cost.pdf
Run:     python src/profile_cost.py                 (all models except TabPFN)
         python src/profile_cost.py --models tabpfn  (after TabPFN login)
         python src/profile_cost.py --plot-only
"""
import argparse
import json
import multiprocessing
import platform
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import DATASETS
from evaluate import save_rows


COST_PATH = Path("results/cost.csv")
SUMMARY_PATH = Path("results/cost_summary.csv")
MAIN_RESULTS_PATH = Path("results/main_results.csv")
FIGURE_PATH = Path("figures/cost.pdf")
DEFAULT_MODELS = ("majority", "logreg", "knn", "random_forest", "xgboost")
MODEL_ORDER = ("majority", "logreg", "knn", "random_forest", "xgboost", "tabpfn")
MB = 1024 ** 2


class PeakMemory:
    """Samples this process's RSS in a background thread and keeps the peak."""

    def __init__(self, interval=0.005):
        import psutil
        self._process = psutil.Process()
        self._interval = interval
        self._stop = threading.Event()
        self.peak = self.current()

    def current(self):
        return self._process.memory_info().rss

    def _watch(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.current())
            time.sleep(self._interval)

    def __enter__(self):
        self.peak = self.current()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.current())
        # On Windows psutil also reports the OS-tracked peak working set.
        peak_wset = getattr(self._process.memory_info(), "peak_wset", None)
        if peak_wset:
            self.os_peak = peak_wset


def profile_job(dataset, model_name, fold):
    """Runs in a fresh child process; returns one cost row."""
    import gc
    from sklearn.preprocessing import LabelEncoder
    from data import load
    from final_models import final_model

    X, y = load(dataset)
    y = LabelEncoder().fit_transform(y)
    with Path(f"splits/{dataset}.json").open(encoding="utf-8") as split_file:
        split = json.load(split_file)[fold]
    train, test = split["train"], split["test"]
    X_train, y_train, X_test = X.iloc[train], y[train], X.iloc[test]
    model = final_model(model_name, dataset, fold)

    gpu = None
    if model_name == "tabpfn":
        try:
            import torch
            if torch.cuda.is_available():
                gpu = torch.cuda
                gpu.reset_peak_memory_stats()
        except ImportError:
            pass

    gc.collect()
    with PeakMemory() as memory:
        baseline = memory.current()
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start
        start = time.perf_counter()
        model.predict_proba(X_test)
        predict_time = time.perf_counter() - start

    return {
        "dataset": dataset,
        "model": model_name,
        "fold": fold,
        "n_train": len(train),
        "n_test": len(test),
        "fit_time": fit_time,
        "predict_time": predict_time,
        "predict_ms_per_row": 1000 * predict_time / len(test),
        "peak_memory_mb": max(memory.peak - baseline, 0) / MB,
        "gpu_peak_memory_mb": gpu.max_memory_allocated() / MB if gpu else np.nan,
        "device": "cuda" if gpu else "cpu",
    }


def existing_keys():
    if not COST_PATH.exists():
        return set()
    done = pd.read_csv(COST_PATH)
    return {(r.dataset, r.model, int(r.fold)) for r in done.itertuples()}


def run_profiling(datasets, models, folds):
    done = existing_keys()
    jobs = [
        (dataset, model, fold)
        for dataset in datasets for model in models for fold in folds
        if (dataset, model, fold) not in done
    ]
    print(f"{len(jobs)} jobs to profile ({len(done)} already in {COST_PATH})")
    context = multiprocessing.get_context("spawn")
    # One worker, one job per process: no parallel load disturbs the timings
    # and every job starts from a clean memory state.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=context, max_tasks_per_child=1
    ) as pool:
        for job in jobs:
            row = pool.submit(profile_job, *job).result()
            save_rows(COST_PATH, [row], ["dataset", "model", "fold"])
            print(f"{job[0]:>15} {job[1]:>14} fold {job[2]}: "
                  f"fit {row['fit_time']:.2f}s  predict {row['predict_time']:.3f}s  "
                  f"peak {row['peak_memory_mb']:.0f} MB")


def summarise(cost, main_results):
    grouped = cost.groupby(["dataset", "model"])
    summary = grouped.agg(
        fit_time_mean=("fit_time", "mean"),
        fit_time_std=("fit_time", "std"),
        predict_time_mean=("predict_time", "mean"),
        predict_time_std=("predict_time", "std"),
        predict_ms_per_row=("predict_ms_per_row", "mean"),
        peak_memory_mb_mean=("peak_memory_mb", "mean"),
        peak_memory_mb_std=("peak_memory_mb", "std"),
        gpu_peak_memory_mb=("gpu_peak_memory_mb", "mean"),
        folds=("fold", "nunique"),
    ).reset_index()
    search = (
        main_results.groupby(["dataset", "model"])
        .agg(search_plus_fit_time_mean=("fit_time", "mean"),
             roc_auc_mean=("roc_auc", "mean"))
        .reset_index()
    )
    return summary.merge(search, on=["dataset", "model"], how="left")


def plot_cost(summary):
    models = [m for m in MODEL_ORDER if m in set(summary["model"])]
    datasets = sorted(summary["dataset"].unique())
    colours = dict(zip(models, plt.cm.tab10.colors))
    markers = dict(zip(datasets, "osD^vP*X"))
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    width = 0.8 / len(models)
    positions = np.arange(len(datasets))

    for k, model in enumerate(models):
        part = summary[summary["model"] == model].set_index("dataset").reindex(datasets)
        offset = positions + (k - (len(models) - 1) / 2) * width
        axes[0].bar(offset, part["fit_time_mean"], width,
                    yerr=part["fit_time_std"], color=colours[model], label=model)
        axes[1].bar(offset, part["peak_memory_mb_mean"].clip(lower=0.1), width,
                    yerr=part["peak_memory_mb_std"], color=colours[model])
    for axis, label in ((axes[0], "Final-model fit time (s, log scale)"),
                        (axes[1], "Peak extra memory (MB, log scale)")):
        axis.set_yscale("log")
        axis.set_xticks(positions, datasets, rotation=30, ha="right")
        axis.set_ylabel(label)
        axis.set_xlabel("Dataset")
    axes[0].set_title("(a) Training time of the final model")
    axes[1].set_title("(b) Peak memory during fit + predict")
    axes[0].legend(fontsize=8)

    with_auc = summary.dropna(subset=["roc_auc_mean"])
    for row in with_auc.itertuples():
        axes[2].scatter(row.search_plus_fit_time_mean, row.roc_auc_mean,
                        color=colours[row.model], marker=markers[row.dataset],
                        s=40, edgecolor="black", linewidth=0.4)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Search + fit time per fold (s, log scale)")
    axes[2].set_ylabel("Mean ROC-AUC (5 folds)")
    axes[2].set_title("(c) Accuracy vs total training cost")
    for dataset in datasets:
        axes[2].scatter([], [], color="grey", marker=markers[dataset], label=dataset)
    axes[2].legend(fontsize=7, title="Dataset", title_fontsize=7)

    figure.suptitle(
        f"Training and prediction cost per outer fold "
        f"({platform.processor() or platform.machine()}, single-threaded models)",
        fontsize=10,
    )
    figure.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, format="pdf", bbox_inches="tight")
    plt.close(figure)
    print("saved", FIGURE_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(DEFAULT_MODELS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if not args.plot_only:
        run_profiling(args.datasets, args.models, args.folds)
    cost = pd.read_csv(COST_PATH)
    summary = summarise(cost, pd.read_csv(MAIN_RESULTS_PATH))
    summary.to_csv(SUMMARY_PATH, index=False)
    print("saved", SUMMARY_PATH)
    plot_cost(summary)


if __name__ == "__main__":
    main()
