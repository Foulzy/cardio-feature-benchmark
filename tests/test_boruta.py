import unittest

import numpy as np
import pandas as pd

from cardio_benchmark.methods.boruta import build_boruta_tables
from cardio_benchmark.model import train_random_forest


class BorutaTests(unittest.TestCase):
    def test_selects_signal_on_original_features_and_is_reproducible(self):
        labels = np.tile([0, 1], 120)
        x = pd.DataFrame({
            "signal": np.where(labels == 1, "positive", "negative"),
            "constant": np.zeros(len(labels)),
        })
        trained = train_random_forest(x, labels, n_estimators=12)
        baseline = trained.pipeline.predict_proba(trained.x_test)
        ranking, selection = build_boruta_tables(trained, seed=42)
        repeated_ranking, repeated_selection = build_boruta_tables(trained, seed=42)

        pd.testing.assert_frame_equal(ranking, repeated_ranking)
        pd.testing.assert_frame_equal(selection, repeated_selection)
        np.testing.assert_array_equal(baseline, trained.pipeline.predict_proba(trained.x_test))
        self.assertEqual(ranking["feature"].tolist(), ["signal", "constant"])
        self.assertEqual(
            selection.set_index("feature")["status"].to_dict(),
            {"signal": "confirmed", "constant": "rejected"},
        )

    def test_tied_hit_rates_get_average_rank(self):
        x = pd.DataFrame({"first": np.zeros(80), "second": np.ones(80)})
        trained = train_random_forest(x, np.tile([0, 1], 40), n_estimators=4)
        ranking, selection = build_boruta_tables(trained, seed=42)

        self.assertEqual(ranking["importance"].tolist(), [0.0, 0.0])
        self.assertEqual(ranking["rank"].tolist(), [1.5, 1.5])
        self.assertEqual(selection["status"].tolist(), ["rejected", "rejected"])
