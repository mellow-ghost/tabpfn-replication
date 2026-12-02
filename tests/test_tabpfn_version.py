import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import tabpfn  # noqa: F401
    HAS_TABPFN = True
except ImportError:
    HAS_TABPFN = False


@unittest.skipUnless(HAS_TABPFN, "tabpfn is not installed")
class TabPFNVersionTests(unittest.TestCase):
    """The replication must use TabPFN v2, the model in the Nature paper."""

    def test_main_model_loads_v2_weights(self):
        from models import make_tabpfn
        model = make_tabpfn()
        self.assertIn("tabpfn-v2-classifier", str(model.model_path))

    def test_single_estimator_ablation_is_also_v2(self):
        from run_ablation import single_tabpfn
        model = single_tabpfn("tabpfn", "vehicle", 0)
        self.assertIn("tabpfn-v2-classifier", str(model.model_path))
        self.assertEqual(model.n_estimators, 1)


if __name__ == "__main__":
    unittest.main()
