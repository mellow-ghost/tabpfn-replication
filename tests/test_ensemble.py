import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ensemble import score_ensemble, summarise


def _predictions():
    rng = np.random.default_rng(0)
    rows = []
    for fold in range(3):
        for row_index in range(fold * 20, fold * 20 + 20):
            label = row_index % 2
            for model, noise in (("a", 0.3), ("b", 0.6)):
                p1 = np.clip(0.5 + (label - 0.5) * 0.6 + rng.normal(0, noise), 0.01, 0.99)
                for class_label, probability in ((0, 1 - p1), (1, p1)):
                    rows.append({"dataset": "toy", "model": model, "fold": fold,
                                 "row_index": row_index, "true_label": label,
                                 "class_label": class_label, "probability": probability})
    return pd.DataFrame(rows)


class EnsembleTests(unittest.TestCase):
    def test_weight_one_reproduces_model_a(self):
        rows = pd.DataFrame(score_ensemble(_predictions(), "toy", "a", "b", 1.0))
        scores = rows.pivot(index="fold", columns="model", values="roc_auc")
        np.testing.assert_allclose(scores["ensemble"], scores["a"])

    def test_summary_has_one_row_per_dataset_and_a_decision(self):
        rows = pd.DataFrame(score_ensemble(_predictions(), "toy", "a", "b", 0.5))
        summary = summarise(rows, "a", "b")
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary.loc[0, "best_member"], "a")
        self.assertIn(summary.loc[0, "decision_vs_best_member"],
                      {"ensemble better", "ensemble worse", "no clear difference"})

    def test_mismatched_rows_are_rejected(self):
        predictions = _predictions()
        drop = (predictions["model"] == "b") & (predictions["row_index"] == 0)
        with self.assertRaises(ValueError):
            score_ensemble(predictions[~drop], "toy", "a", "b", 0.5)


if __name__ == "__main__":
    unittest.main()
