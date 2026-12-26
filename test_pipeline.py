import unittest
import numpy as np
from run import data_prep, features, stability
from synthetic import generate


class Diagnostics(unittest.TestCase):
    def test_history(self):
        self.assertEqual(data_prep._parse_credit_history_age("2 Years and 3 Months"), 27)

    def test_snapshot(self):
        df = generate(4)
        df.loc[0, "Changed_Credit_Limit"] = 0
        panel = features.prepare_feature_frame(data_prep.clean_raw(df))
        self.assertTrue(np.isnan(panel.loc[0, "balance_to_limit_change"]))
        self.assertEqual(len(features.snapshot_panel(panel)), 4)
        self.assertEqual(len(stability.time_slice(panel)["late"]), 8)

    def test_stability(self):
        psi = stability.compute_psi
        self.assertEqual(psi([1, 2, 3], [1, 2, 3]), 0)
        self.assertGreater(psi([1, 1], [2, 2]), 0)
        self.assertGreater(psi([1, 2, 3], [4, 5, 6]), 0)
        with self.assertRaises(ValueError):
            psi([], [1])
