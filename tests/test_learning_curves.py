import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_learning_curves import nested_stratified_order
from plot_learning_curves import (
    _common_dataset_sizes,
    learning_curve_gap_tables,
    main as plot_learning_curves_main,
    plot_learning_curves,
)


class LearningCurveTests(unittest.TestCase):
    def test_subsets_are_deterministic_nested_and_stratified(self):
        y = np.array([0] * 80 + [1] * 20)
        order = nested_stratified_order(y, max_size=100, seed=42)
        repeated_order = nested_stratified_order(y, max_size=100, seed=42)

        self.assertTrue(np.array_equal(order, repeated_order))
        self.assertEqual(len(np.unique(order)), 100)
        for size in (10, 20, 50, 100):
            counts = np.bincount(y[order[:size]], minlength=2)
            expected = size * np.array([0.8, 0.2])
            self.assertTrue(np.all(np.abs(counts - expected) <= 1))

    def test_learning_curve_plot_is_vector_pdf(self):
        rows = [{
            "dataset": "example",
            "model": "model_a",
            "fold": fold,
            "train_size": size,
            "roc_auc": 0.7 + fold * 0.01,
        } for size in (100, 200) for fold in range(5)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learning.pdf"
            plot_learning_curves(pd.DataFrame(rows), path)
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))

    def test_partial_plot_requires_flag_and_omits_crossover_outputs(self):
        rows = [{
            "dataset": "example",
            "model": model,
            "fold": fold,
            "train_size": 100,
            "roc_auc": 0.7 + fold * 0.01,
        } for model in ("xgboost", "random_forest") for fold in range(5)]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            results_path = directory / "learning_curves.csv"
            figure_path = directory / "learning_curves.pdf"
            pd.DataFrame(rows).to_csv(results_path, index=False)
            with patch("plot_learning_curves.RESULTS_PATH", results_path):
                with patch("plot_learning_curves.FIGURE_PATH", figure_path):
                    with patch("sys.argv", [
                        "plot_learning_curves.py", "--without-tabpfn"
                    ]):
                        plot_learning_curves_main()
            partial_figure = directory / "learning_curves_without_tabpfn.pdf"
            self.assertTrue(partial_figure.read_bytes().startswith(b"%PDF"))
            self.assertFalse((directory / "learning_curve_gaps.csv").exists())

    def test_tabpfn_xgboost_crossover_is_bracketed_by_sample_sizes(self):
        rows = []
        for size, tabpfn_score, xgboost_score in (
            (100, 0.60, 0.70),
            (200, 0.71, 0.70),
            (500, 0.80, 0.69),
        ):
            for fold in range(5):
                rows.extend([
                    {
                        "dataset": "example",
                        "model": "tabpfn",
                        "fold": fold,
                        "train_size": size,
                        "roc_auc": tabpfn_score,
                    },
                    {
                        "dataset": "example",
                        "model": "xgboost",
                        "fold": fold,
                        "train_size": size,
                        "roc_auc": xgboost_score,
                    },
                ])
        gaps, crossovers = learning_curve_gap_tables(pd.DataFrame(rows))
        self.assertEqual(len(gaps), 3)
        self.assertEqual(crossovers.iloc[0]["status"], "observed crossover")
        self.assertEqual(crossovers.iloc[0]["uncertainty_bracket"], "100 to 200 rows")

    def test_fold_specific_caps_align_for_plots_and_paired_gaps(self):
        rows = []
        for fold in range(5):
            cap = 676 if fold < 3 else 677
            for model, low, high in (
                ("tabpfn", 0.65, 0.85),
                ("xgboost", 0.75, 0.80),
            ):
                for size, score in ((100, low), (cap, high)):
                    rows.append({
                        "dataset": "example",
                        "model": model,
                        "fold": fold,
                        "train_size": size,
                        "roc_auc": score + fold * 0.001,
                    })

        results = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "learning.pdf"
            plot_learning_curves(results, path)
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))
        gaps, crossovers = learning_curve_gap_tables(results)
        self.assertEqual(gaps["train_size"].tolist(), [100, 676])
        self.assertEqual(crossovers.iloc[0]["status"], "observed crossover")
        self.assertEqual(crossovers.iloc[0]["uncertainty_bracket"], "100 to 676 rows")

    def test_dataset_average_uses_only_sizes_shared_by_all_datasets(self):
        dataset_means = pd.DataFrame([
            {"dataset": dataset, "plot_train_size": size}
            for dataset, sizes in (
                ("vehicle", (100, 500, 676)),
                ("segment", (100, 500, 1848)),
                ("bank-marketing", (100, 500, 2000, 8000)),
            )
            for size in sizes
        ])

        self.assertEqual(
            _common_dataset_sizes(dataset_means),
            {100, 500},
        )


if __name__ == "__main__":
    unittest.main()
