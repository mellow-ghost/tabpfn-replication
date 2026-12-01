import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import final_models
from profile_cost import PeakMemory, summarise


class FinalModelTests(unittest.TestCase):
    def setUp(self):
        final_models._tuning_table.cache_clear()
        self.original_path = final_models.TUNING_PATH
        final_models.TUNING_PATH = ROOT / "results" / "tuning.csv"

    def tearDown(self):
        final_models.TUNING_PATH = self.original_path
        final_models._tuning_table.cache_clear()

    def test_tuned_random_forest_uses_saved_parameters(self):
        params = final_models.best_params("vehicle", "random_forest", 0)
        model = final_models.final_model("random_forest", "vehicle", 0)
        for name, value in params.items():
            self.assertEqual(model.get_params()[name], value)

    def test_untuned_model_keeps_defaults(self):
        model = final_models.final_model("knn", "vehicle", 0, tuned=False)
        self.assertEqual(model.get_params()["clf__n_neighbors"], 5)

    def test_unknown_fold_is_an_error(self):
        with self.assertRaises(ValueError):
            final_models.best_params("vehicle", "xgboost", 99)


class CostTests(unittest.TestCase):
    def test_peak_memory_sees_a_large_allocation(self):
        with PeakMemory() as memory:
            baseline = memory.current()
            block = np.ones(50 * 1024 ** 2 // 8)  # about 50 MB
            block.sum()
        del block
        self.assertGreater(memory.peak - baseline, 30 * 1024 ** 2)

    def test_summary_joins_search_time_and_auc(self):
        cost = pd.DataFrame({
            "dataset": ["d"] * 2, "model": ["xgboost"] * 2, "fold": [0, 1],
            "fit_time": [1.0, 3.0], "predict_time": [0.1, 0.1],
            "predict_ms_per_row": [1.0, 1.0], "peak_memory_mb": [10.0, 20.0],
            "gpu_peak_memory_mb": [np.nan, np.nan],
        })
        main = pd.DataFrame({
            "dataset": ["d"] * 2, "model": ["xgboost"] * 2,
            "fit_time": [30.0, 50.0], "roc_auc": [0.8, 0.9],
        })
        row = summarise(cost, main).iloc[0]
        self.assertAlmostEqual(row["fit_time_mean"], 2.0)
        self.assertAlmostEqual(row["peak_memory_mb_mean"], 15.0)
        self.assertAlmostEqual(row["search_plus_fit_time_mean"], 40.0)
        self.assertAlmostEqual(row["roc_auc_mean"], 0.85)
        self.assertEqual(row["folds"], 2)


if __name__ == "__main__":
    unittest.main()
