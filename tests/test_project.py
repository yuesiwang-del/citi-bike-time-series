import unittest
import numpy as np
import pandas as pd
from src.cleaning import validate_hourly_series,validate_source_audit
from src.evaluation import calculate_metrics

class ProjectTests(unittest.TestCase):
    def test_metrics(self):
        m=calculate_metrics([0,2,4],[0,2,4])
        self.assertEqual(m["RMSE"],0); self.assertEqual(m["MAE"],0); self.assertEqual(m["sMAPE (%)"],0)
    def test_zero_hours_are_valid(self):
        idx=pd.date_range("2025-01-01",periods=48,freq="h")
        self.assertEqual(validate_hourly_series(pd.Series(np.zeros(48),index=idx))["zero_hours"],48)
    def test_gap_fails(self):
        idx=pd.DatetimeIndex(["2025-01-01 00:00","2025-01-01 02:00"])
        with self.assertRaises(ValueError): validate_hourly_series(pd.Series([1,2],index=idx))
    def test_source_reconciliation(self):
        idx=pd.date_range("2025-01-01",periods=2,freq="h"); s=pd.Series([2,3],index=idx)
        a=pd.DataFrame([{"month":"2025-01","raw_trip_rows_with_valid_start":5,"hourly_trip_total":5}])
        self.assertEqual(validate_source_audit(a,s)["monthly_total_check"],"passed")
if __name__=="__main__": unittest.main()
