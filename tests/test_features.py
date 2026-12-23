import unittest

import pandas as pd

from src.features import (
    LABEL_COLUMNS,
    MODEL_FEATURES,
    engineer_features,
    label_active_fighters,
)


class FeatureEngineeringTests(unittest.TestCase):
    def setUp(self):
        self.fighter = {
            "name": "Test Fighter",
            "wins": 8,
            "losses": 2,
            "draws": 0,
            "height_cm": 180,
            "weight_in_kg": 80,
            "reach_in_cm": 185,
            "stance": "Orthodox",
            "date_of_birth": "1990-01-01",
            "significant_striking_accuracy": 50,
            "significant_strikes_absorbed_per_minute": 2,
            "significant_strike_defence": 60,
            "takedown_accuracy": 40,
            "takedown_defense": 50,
            "significant_strikes_landed_per_minute": 4,
            "average_takedowns_landed_per_15_minutes": 4,
            "average_submissions_attempted_per_15_minutes": 4,
        }

    def test_derived_features_and_labels(self):
        featured = engineer_features(pd.DataFrame([self.fighter]))
        row = featured.iloc[0]
        self.assertAlmostEqual(row["win_rate"], 0.8)
        self.assertEqual(row["total_fights"], 10)
        self.assertAlmostEqual(row["grappling_volume_per_minute"], 2.0)
        self.assertAlmostEqual(row["style_score"], 2.0)
        self.assertTrue(row["has_recorded_activity"])

        labeled = label_active_fighters(featured, threshold=1.0)
        self.assertEqual(labeled.iloc[0]["style_label"], "Striker")
        labeled = label_active_fighters(featured, threshold=3.0)
        self.assertEqual(labeled.iloc[0]["style_label"], "Grappler")

    def test_label_columns_are_not_model_inputs(self):
        self.assertTrue(set(LABEL_COLUMNS).isdisjoint(MODEL_FEATURES))

    def test_inactive_fighter_is_excluded_from_labels(self):
        fighter = dict(self.fighter)
        for column in LABEL_COLUMNS:
            fighter[column] = 0
        featured = engineer_features(pd.DataFrame([fighter]))
        self.assertFalse(featured.iloc[0]["has_recorded_activity"])
        self.assertTrue(label_active_fighters(featured, threshold=0).empty)


if __name__ == "__main__":
    unittest.main()
