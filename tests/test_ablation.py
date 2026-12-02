import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_ablation import (
    drop_duration,
    no_scaling,
    ordinal_preprocessor,
    summarise,
    zeros_to_missing,
)


class AblationTests(unittest.TestCase):
    def test_zeros_become_missing_only_in_listed_columns(self):
        X = pd.DataFrame({"preg": [0, 2], "plas": [0, 120], "pres": [70, 0],
                          "skin": [0, 20], "insu": [0, 0], "mass": [30.0, 0.0]})
        cleaned = zeros_to_missing(X)
        self.assertEqual(cleaned["preg"].tolist(), [0, 2])
        self.assertTrue(np.isnan(cleaned.loc[0, "plas"]))
        self.assertEqual(int(cleaned.isna().sum().sum()), 6)
        self.assertEqual(int(X.isna().sum().sum()), 0)

    def test_drop_duration_removes_only_v12(self):
        X = pd.DataFrame({"V11": [1], "V12": [2], "V13": [3]})
        self.assertEqual(drop_duration(X).columns.tolist(), ["V11", "V13"])

    def test_no_scaling_pipeline_has_no_scaler(self):
        search = no_scaling("logreg", "vehicle", 0)
        steps = {name: step for name, step, _ in
                 search.estimator.named_steps["prep"].transformers}
        self.assertNotIn("sc", steps["num"].named_steps)

    def test_ordinal_encoder_keeps_one_column_per_category(self):
        X = pd.DataFrame({"num": [1.0, 2.0, 3.0], "cat": ["a", "b", "c"]})
        encoded = ordinal_preprocessor().fit_transform(X)
        self.assertEqual(encoded.shape, (3, 2))

    def test_summary_applies_the_std_rule(self):
        rows = []
        for fold, (ref, abl) in enumerate([(0.90, 0.80), (0.91, 0.82), (0.89, 0.80)]):
            for variant, auc in (("reference", ref), ("ablated", abl)):
                rows.append({"ablation": "no_tuning", "dataset": "d",
                             "model": "xgboost", "fold": fold, "variant": variant,
                             "roc_auc": auc, "accuracy": auc, "f1_macro": auc})
        row = summarise(pd.DataFrame(rows)).iloc[0]
        self.assertAlmostEqual(row["roc_auc_change"], -0.28 / 3, places=6)
        self.assertEqual(row["decision"], "ablated worse")


if __name__ == "__main__":
    unittest.main()
