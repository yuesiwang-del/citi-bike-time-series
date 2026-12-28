import unittest
import numpy as np
import pandas as pd
from src.cleaning import validate_hourly_series, validate_source_audit
from src.evaluation import calculate_metrics
from src.models import _features, _rolling_forecast

class FakeState:
    def __init__(self, name="trip_count", next_value=10.0):
        self.model = type("Model", (), {"endog_names": name})()
        self.next_value = next_value
        self.extended = []
    def forecast(self, steps=1):
        return np.array([self.next_value])
    def extend(self, observations):
        self.extended.append(observations.copy())
        return self

class ProjectTests(unittest.TestCase):
    def test_metrics(self):
        result = calculate_metrics([0, 2, 4], [0, 2, 4])
        self.assertEqual(result["RMSE"], 0)
        self.assertEqual(result["MAE"], 0)
        self.assertEqual(result["sMAPE (%)"], 0)
    def test_zero_hours_are_valid(self):
        index = pd.date_range("2025-01-01", periods=48, freq="h")
        result = validate_hourly_series(pd.Series(np.zeros(48), index=index))
        self.assertEqual(result["zero_hours"], 48)
    def test_gap_fails(self):
        index = pd.DatetimeIndex(["2025-01-01 00:00", "2025-01-01 02:00"])
        with self.assertRaises(ValueError):
            validate_hourly_series(pd.Series([1, 2], index=index))
    def test_source_reconciliation(self):
        index = pd.date_range("2025-01-01", periods=2, freq="h")
        series = pd.Series([2, 3], index=index)
        audit = pd.DataFrame([{"month": "2025-01",
            "raw_trip_rows_with_valid_start": 5, "hourly_trip_total": 5}])
        self.assertEqual(validate_source_audit(audit, series)["monthly_total_check"], "passed")
    def test_rolling_forecast_extends_observed_values(self):
        state = FakeState(name="trip_count", next_value=11.0)
        index = pd.date_range("2025-01-01", periods=3, freq="h")
        test = pd.Series([12.0, 13.0, 14.0], index=index, name="trip_count")
        prediction = _rolling_forecast(state, test)
        np.testing.assert_allclose(prediction, [11.0, 11.0, 11.0])
        self.assertEqual(len(state.extended), 3)
        self.assertTrue(all(item.name == "trip_count" for item in state.extended))
    def test_features_are_finite(self):
        features = _features([1.0, 2.0, 3.0], pd.Timestamp("2025-01-01 08:00"))
        self.assertEqual(len(features), 11)
        self.assertTrue(np.isfinite(features).all())

if __name__ == "__main__":
    unittest.main()
