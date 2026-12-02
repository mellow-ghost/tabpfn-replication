import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from error_analysis import confusion_pairs, oof_table, unusual_features


def _predictions(labels, probability_rows):
    rows = []
    for row_index, (label, probabilities) in enumerate(
        zip(labels, probability_rows)
    ):
        for class_label, probability in enumerate(probabilities):
            rows.append({
                "row_index": row_index,
                "fold": row_index % 2,
                "true_label": label,
                "class_label": class_label,
                "probability": probability,
            })
    return pd.DataFrame(rows)


class ErrorAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.predictions = _predictions(
            [0, 1, 2, 2],
            [
                [0.8, 0.1, 0.1],
                [0.7, 0.2, 0.1],   # confident error: 1 -> 0
                [0.1, 0.1, 0.8],
                [0.2, 0.5, 0.3],   # error: 2 -> 1
            ],
        )

    def test_oof_table_predictions_and_confidence(self):
        table, classes = oof_table(self.predictions)
        np.testing.assert_array_equal(classes, [0, 1, 2])
        np.testing.assert_array_equal(table["predicted_label"], [0, 0, 2, 1])
        np.testing.assert_allclose(table["confidence"], [0.8, 0.7, 0.8, 0.5])
        np.testing.assert_allclose(
            table["true_class_probability"], [0.8, 0.2, 0.8, 0.3]
        )

    def test_rows_in_two_folds_are_rejected(self):
        duplicated = self.predictions.copy()
        duplicated.loc[duplicated["row_index"] == 0, "fold"] = [0, 1, 0]
        with self.assertRaises(ValueError):
            oof_table(duplicated)

    def test_confusion_pairs_counts_only_errors(self):
        table, _ = oof_table(self.predictions)
        pairs = confusion_pairs(table, ["a", "b", "c"], "toy", "model")
        found = {(row["true_class"], row["predicted_class"]): row for row in pairs}
        self.assertEqual(set(found), {("b", "a"), ("c", "b")})
        self.assertAlmostEqual(found[("c", "b")]["share_of_true_class"], 0.5)
        self.assertAlmostEqual(
            sum(row["share_of_all_errors"] for row in pairs), 1.0
        )

    def test_unusual_features_names_the_outlying_column(self):
        X = pd.DataFrame({"steady": [1.0, 1.1, 0.9, 1.0],
                          "wild": [0.0, 0.1, -0.1, 9.0]})
        y = np.array([0, 0, 0, 0])
        self.assertTrue(unusual_features(X, y, 3, top_k=1).startswith("wild"))


if __name__ == "__main__":
    unittest.main()
