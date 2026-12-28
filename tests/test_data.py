import unittest
import pandas as pd

from src.models import calculate_metrics


class TestBasicProjectFunctions(unittest.TestCase):
    def test_metrics_perfect_prediction(self):
        actual = [0, 2, 4, 8]
        result = calculate_metrics(actual, actual)
        self.assertEqual(result["RMSE"], 0.0)
        self.assertEqual(result["MAE"], 0.0)
        self.assertEqual(result["sMAPE (%)"], 0.0)

    def test_hourly_index_is_hourly(self):
        index = pd.date_range("2025-01-01", periods=24, freq="h")
        self.assertEqual(len(index), 24)
        self.assertEqual((index[1] - index[0]).total_seconds(), 3600)


if __name__ == "__main__":
    unittest.main()
