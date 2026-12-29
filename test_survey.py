import json
import unittest
from pathlib import Path

import numpy as np

from survey import metrics


class SurveyTest(unittest.TestCase):
    def test_threshold(self):
        m = metrics(np.array([0, 0, 1, 1]), np.array([.2, .8, .5, .4]), .5)
        self.assertEqual(m["matrix"], [[1, 1], [1, 1]])
        self.assertEqual(m["balanced_accuracy"], .5)

    def test_report(self):
        data = json.loads(Path("web/survey.json").read_text())
        self.assertEqual(set(data), {"CVDCRHD4", "DIABETE4"})
        for row in data.values():
            self.assertGreater(row["test"], 400000)
            for result in (model[mode] for model in (row, row["forest"])
                           for mode in ("default", "balanced")):
                (tn, fp), (fn, tp) = result["matrix"]
                self.assertEqual(tn + fp + fn + tp, row["test"])
                self.assertEqual(fn + tp, row["positives"])
                self.assertAlmostEqual((tn + fp) / row["test"], row["always_negative"])
                self.assertAlmostEqual((tn + tp) / row["test"], result["accuracy"])
                self.assertAlmostEqual(tp / (tp + fn), result["recall"])
                self.assertAlmostEqual(tn / (tn + fp), result["specificity"])
