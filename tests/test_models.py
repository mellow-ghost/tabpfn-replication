import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models import make_random_forest, make_tabpfn, make_xgboost


class ModelWrapperTests(unittest.TestCase):
    def _dataset(self, n_classes):
        features, labels = make_classification(
            n_samples=60,
            n_features=8,
            n_informative=5,
            n_redundant=0,
            n_classes=n_classes,
            n_clusters_per_class=1,
            random_state=42,
        )
        columns = [f"feature_{i}" for i in range(features.shape[1])]
        return pd.DataFrame(features, columns=columns), labels

    def _assert_probabilities(self, model, X, y, n_classes):
        model.fit(X, y)
        probabilities = model.predict_proba(X.iloc[:5])
        self.assertEqual(probabilities.shape, (5, n_classes))
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5))

    def test_tabpfn_wrapper_selects_paper_model_version(self):
        from tabpfn.constants import ModelVersion

        with patch(
            "tabpfn.classifier.TabPFNClassifier.create_default_for_version"
        ) as create_model:
            make_tabpfn()

        create_model.assert_called_once_with(
            ModelVersion.V2,
            random_state=42,
        )

    @unittest.skipUnless(
        os.environ.get("RUN_TABPFN_TESTS") == "1",
        "set RUN_TABPFN_TESTS=1 after accepting the TabPFN model license",
    )
    def test_tabpfn_returns_binary_and_multiclass_probabilities(self):
        for n_classes in (2, 3):
            with self.subTest(n_classes=n_classes):
                X, y = self._dataset(n_classes)
                self._assert_probabilities(make_tabpfn(), X, y, n_classes)

    def test_xgboost_pipeline_returns_binary_and_multiclass_probabilities(self):
        for n_classes in (2, 3):
            with self.subTest(n_classes=n_classes):
                X, y = self._dataset(n_classes)
                X["category"] = np.where(np.arange(len(X)) % 2, "left", "right")
                model = make_xgboost(n_iter=1)
                model.set_params(n_jobs=1)
                self._assert_probabilities(model, X, y, n_classes)

    def test_random_forest_pipeline_returns_binary_and_multiclass_probabilities(self):
        for n_classes in (2, 3):
            with self.subTest(n_classes=n_classes):
                X, y = self._dataset(n_classes)
                X["category"] = np.where(np.arange(len(X)) % 2, "left", "right")
                model = make_random_forest(n_iter=1)
                model.set_params(n_jobs=1)
                self._assert_probabilities(model, X, y, n_classes)

if __name__ == "__main__":
    unittest.main()
