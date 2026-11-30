import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarize_results import build_summary, plot_fold_boxplots


class SummaryTests(unittest.TestCase):
    def test_build_summary_and_apply_paired_standard_deviation_rule(self):
        rows = []
        scores_a = [0.80, 0.82, 0.81, 0.79, 0.80]
        scores_b = [0.70, 0.69, 0.71, 0.72, 0.68]
        for fold, (score_a, score_b) in enumerate(zip(scores_a, scores_b)):
            for model, score in (("model_a", score_a), ("model_b", score_b)):
                rows.append({
                    "dataset": "example",
                    "model": model,
                    "fold": fold,
                    "roc_auc": score,
                    "accuracy": score,
                    "f1_macro": score,
                })

        paper_scores = pd.DataFrame([{
            "dataset": "example",
            "model": "model_a",
            "roc_auc": 0.75,
            "roc_auc_std": 0.02,
        }])
        summary, comparisons = build_summary(
            pd.DataFrame(rows), paper_scores=paper_scores
        )

        model_a = summary[summary["model"] == "model_a"].iloc[0]
        self.assertAlmostEqual(model_a["roc_auc_mean"], 0.804)
        self.assertEqual(model_a["paper_roc_auc"], 0.75)
        self.assertEqual(model_a["paper_roc_auc_mean_std"], "0.7500 ± 0.0200")
        self.assertEqual(model_a["average_roc_auc_rank"], 1.0)
        self.assertEqual(comparisons.iloc[0]["decision"], "clear win")

    def test_build_summary_rejects_missing_outer_folds(self):
        rows = [{
            "dataset": "example",
            "model": "model_a",
            "fold": fold,
            "roc_auc": 0.8,
            "accuracy": 0.8,
            "f1_macro": 0.8,
        } for fold in range(4)]
        with self.assertRaisesRegex(ValueError, "incomplete results"):
            build_summary(pd.DataFrame(rows))

    def test_boxplot_is_written_as_pdf(self):
        rows = [{
            "dataset": "example",
            "model": "model_a",
            "fold": fold,
            "roc_auc": 0.8,
        } for fold in range(5)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plot.pdf"
            plot_fold_boxplots(pd.DataFrame(rows), path)
            self.assertTrue(path.read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
