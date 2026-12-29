import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from src.cleaning import validate_source_audit
from src.data import load_hourly_data
from src.models import _equation, _rolling_forecast


class RegressionTests(unittest.TestCase):
    def test_nested_archive_and_late_starts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root / "2020.zip", "w") as year:
                for key, rows in [
                    (
                        "202001",
                        "a,2020-01-31 23:20:00.123\nb,2020-01-31 23:21:00\nc,bad",
                    ),
                    (
                        "202002",
                        "a,2020-01-31 23:20:00.123\nd,2020-01-31 23:30:00\ne,2020-02-01 01:00:00",
                    ),
                ]:
                    with ZipFile(root / "tmp.zip", "w") as z:
                        z.writestr("trips.csv", "ride_id,started_at\n" + rows)
                    year.write(root / "tmp.zip", f"nested/{key}-citibike-tripdata.zip")
            hourly, audit = load_hourly_data("2020-01", "2020-01", root, root)
            self.assertEqual(hourly.iloc[-1], 3)
            self.assertEqual(audit.invalid.iloc[0], 1)
            self.assertEqual(audit.late_duplicates.iloc[0], 1)
            validate_source_audit(audit, hourly)

    def test_month_swaps_rejected(self):
        series = pd.Series([1, 2], index=pd.to_datetime(["2020-01-01", "2020-02-01"]))
        audit = pd.DataFrame(
            dict(
                month=["2020-01", "2020-02"],
                raw_trip_rows_with_valid_start=[2, 1],
                hourly_trip_total=[2, 1],
            )
        )
        with self.assertRaises(ValueError):
            validate_source_audit(audit, series)

    def test_block_forecasts_equal_sequential(self):
        y = pd.Series(
            np.random.default_rng(42).normal(10, 1, 250),
            index=pd.date_range("2025-01-01", periods=250, freq="h"),
            name="trip_count",
        )
        fit = ARIMA(y.iloc[:120], order=(1, 0, 0)).fit()
        self.assertIn("B^1", _equation(fit, 0))
        predicted = _rolling_forecast(fit, y.iloc[120:])
        expected = []
        for i in range(120, 250):
            expected.append(fit.forecast().iloc[0])
            fit = fit.extend(y.iloc[i : i + 1])
        np.testing.assert_allclose(predicted, expected)


class MemoryTests(unittest.TestCase):
    def test_filter_only_sarima_matches_default(self):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = pd.Series(
            np.random.default_rng(9).normal(3, 0.3, 500),
            index=pd.date_range("2024-01-01", periods=500, freq="h"),
        )
        kwargs = dict(
            order=(1, 0, 0),
            seasonal_order=(1, 0, 0, 24),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        ref = SARIMAX(y.iloc[:350], **kwargs).fit(disp=False)
        search = SARIMAX(y.iloc[:350], **kwargs).fit(
            disp=False, low_memory=True, cov_type="none"
        )
        model = SARIMAX(y.iloc[:350], **kwargs)
        model.ssm.set_conserve_memory(
            memory_no_smoothing=True, memory_no_gain=True, memory_no_filtered_cov=True
        )
        compact = model.fit(disp=False, cov_type="none")
        np.testing.assert_allclose(search.aic, ref.aic)
        np.testing.assert_allclose(compact.params, ref.params)
        np.testing.assert_allclose(compact.resid, ref.resid)
        np.testing.assert_allclose(
            _rolling_forecast(compact, y.iloc[350:]),
            _rolling_forecast(ref, y.iloc[350:]),
        )
