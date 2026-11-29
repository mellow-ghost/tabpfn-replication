import sys
import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_learning_curves import nested_stratified_order
from plot_learning_curves import learning_curve_gap_tables, plot_learning_curves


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


if __name__ == "__main__":
    unittest.main()
