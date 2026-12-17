import unittest

import pandas as pd

from forecast import DATA, evaluate, features, read_history


class ForecastTimingTests(unittest.TestCase):
    def test_jan_8_uses_only_the_previous_seven_days(self):
        history = read_history(DATA)
        first = features(history).dropna().iloc[0]
        self.assertEqual(first.name, pd.Timestamp("2011-01-08"))
        self.assertEqual(first["yesterday"], 1510)
        self.assertEqual(first["last_week"], 985)
        self.assertAlmostEqual(first["week_mean"], 9413 / 7)
        self.assertEqual(first["weekend"], 1)

    def test_unseen_actuals_cannot_change_predictions_already_issued(self):
        history = read_history(DATA)
        cutoff = "2012-10-29"
        original = evaluate(history, "test")
        history.loc[cutoff:] = 0
        changed = evaluate(history, "test")
        methods = ["yesterday", "last_week", "ridge"]
        pd.testing.assert_frame_equal(original.loc[:cutoff, methods],
                                      changed.loc[:cutoff, methods])


if __name__ == "__main__":
    unittest.main()
