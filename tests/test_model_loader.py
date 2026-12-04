import json
import unittest
import warnings
from pathlib import Path

import pandas as pd

from model_loader import feature_names, load_metadata, load_model, score

ROOT = Path(__file__).resolve().parents[1]


class TestModelLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings("ignore")
        cls.model = load_model()
        cls.meta = load_metadata()
        ex = json.loads((ROOT / "model" / "input_example.json").read_text())
        cls.df = pd.DataFrame(ex["data"], columns=ex["columns"])

    def test_feature_count_matches_metadata(self):
        self.assertEqual(len(feature_names()), self.meta["feature_count"])

    def test_scores_are_probabilities(self):
        out = score(self.model, self.df, self.meta["alert_threshold"])
        self.assertEqual(len(out), len(self.df))
        self.assertTrue(out["distress_probability"].between(0, 1).all())
        self.assertTrue(set(out["risk_category"]) <= {"High", "Medium", "Low"})

    def test_alert_matches_threshold(self):
        thr = self.meta["alert_threshold"]
        out = score(self.model, self.df, thr)
        self.assertEqual(out["alert"].tolist(), (out["distress_probability"] >= thr).astype(int).tolist())


if __name__ == "__main__":
    unittest.main()
