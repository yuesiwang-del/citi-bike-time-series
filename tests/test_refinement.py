import unittest

import numpy as np
import pandas as pd

from src.refinement import compare_window, select_period


class RevisionChecks(unittest.TestCase):
    def series(self, period):
        rng = np.random.default_rng(357)
        index = pd.date_range("2023-01-01", periods=3500, freq="h")
        # Exact daily repetition also repeats at 168 hours. Generate a
        # seasonal AR process so lag 24 and lag 168 are distinguishable.
        x = rng.normal(0, 10, len(index))
        for i in range(period, len(index)):
            x[i] += 0.85 * x[i - period]
        return pd.Series(200 + x, index=index)

    def test_period_recovery_and_equal_samples(self):
        for period in (24, 168):
            series = self.series(period)
            choice, table, forecast = select_period(series)
            self.assertEqual(choice, period)
            self.assertEqual(table.LikelihoodN.nunique(), 1)
            self.assertEqual(table.LikelihoodN.iloc[0], len(series) - 672 - 169)
            self.assertTrue(forecast.index.equals(series.index[-672:]))
            self.assertTrue((pd.to_datetime(table.FitEnd) < forecast.index[0]).all())

    def test_one_step_causality(self):
        series = self.series(24)
        fit, test = series.iloc[:-300], series.iloc[-300:]
        changed = test.copy()
        changed.iloc[50:] += 100
        a, p = compare_window(fit, test)
        b, q = compare_window(fit, changed)
        for key in ("mu", "phi", "theta", "Phi", "AIC", "LB24", "LB168"):
            pd.testing.assert_series_equal(a[key], b[key])
        np.testing.assert_allclose(p.iloc[:51, 1:], q.iloc[:51, 1:])
        self.assertFalse(np.allclose(p.iloc[51, 1:], q.iloc[51, 1:]))

    def test_gap_rejected(self):
        series = self.series(24)
        with self.assertRaises(ValueError):
            compare_window(series.iloc[:-301], series.iloc[-300:])
