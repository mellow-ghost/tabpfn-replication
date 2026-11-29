import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plot_roc_pr import _curves_for_model


def _prediction_rows(labels, probability_rows):
    rows = []
    for row_index, (label, probabilities) in enumerate(
        zip(labels, probability_rows)
    ):
        for class_label, probability in enumerate(probabilities):
            rows.append({
                "row_index": row_index,
                "true_label": label,
                "class_label": class_label,
                "probability": probability,
            })
    return pd.DataFrame(rows)


class OofCurveTests(unittest.TestCase):
    def test_binary_roc_and_imbalanced_pr_auc(self):
        predictions = _prediction_rows(
            [0, 0, 0, 1],
            [[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.1, 0.9]],
        )
        curves = _curves_for_model(predictions)
        self.assertEqual(curves["roc_auc"], 1.0)
        self.assertTrue(curves["imbalanced"])
        self.assertAlmostEqual(curves["pr_auc"], 1.0)

    def test_multiclass_macro_curves_and_no_pr_auc_when_balanced(self):
        predictions = _prediction_rows(
            [0, 1, 2],
            [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
        )
        curves = _curves_for_model(predictions)
        self.assertEqual(len(curves["roc_x"]), len(curves["roc_y"]))
        self.assertFalse(curves["imbalanced"])
        self.assertTrue(np.isnan(curves["pr_auc"]))


if __name__ == "__main__":
    unittest.main()
