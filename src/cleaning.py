from __future__ import annotations

import pandas as pd


def validate_hourly_series(series: pd.Series) -> dict:
    if not isinstance(series.index, pd.DatetimeIndex) or series.empty:
        raise ValueError("Hourly target must be a non-empty Series with DatetimeIndex.")
    if series.isna().any() or (series < 0).any():
        raise ValueError("Hourly target contains missing or negative values.")
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError("Hourly timestamps must be sorted and unique.")
    if not series.index.equals(series.index.floor("h")):
        raise ValueError("All timestamps must be aligned to the start of an hour.")
    gaps = series.index.to_series().diff().dropna()
    bad = int((gaps != pd.Timedelta(hours=1)).sum())
    if bad:
        raise ValueError(
            f"Found {bad} non-hourly gaps. Check monthly boundaries and DST policy."
        )
    return {
        "observations": len(series),
        "start": str(series.index.min()),
        "end": str(series.index.max()),
        "total_trip_starts": int(series.sum()),
        "zero_hours": int((series == 0).sum()),
        "minimum": int(series.min()),
        "maximum": int(series.max()),
        "mean": float(series.mean()),
        "timestamp_basis": "naive America/New_York local wall-clock hour labels",
        "dst_policy": "Repeated autumn clock hour bins are combined; nonexistent spring clock hour is retained as a zero bin in the fixed 24-hour local grid. Interpret transition hours cautiously.",
    }


def validate_source_audit(audit: pd.DataFrame, series: pd.Series) -> dict:
    required = {"raw_trip_rows_with_valid_start", "hourly_trip_total", "month"}
    if not required.issubset(audit.columns):
        raise ValueError("Monthly audit is missing required reconciliation columns.")
    totals = series.groupby(series.index.strftime("%Y-%m")).sum()
    if audit.month.duplicated().any() or set(audit.month) != set(totals.index):
        raise ValueError("Missing or duplicate month")
    for row in audit.itertuples():
        if (
            row.raw_trip_rows_with_valid_start != row.hourly_trip_total
            or row.hourly_trip_total != totals[row.month]
        ):
            raise ValueError(f"Monthly total mismatch for {row.month}")
        if hasattr(row, "source_rows") and (
            row.source_rows != row.invalid + row.outside + row.duplicates + row.accepted
            or row.accepted + row.recovered != row.hourly_trip_total
        ):
            raise ValueError(f"Source accounting mismatch for {row.month}")
    raw = int(audit["raw_trip_rows_with_valid_start"].sum())
    monthly = int(audit["hourly_trip_total"].sum())
    if raw != monthly or monthly != int(series.sum()):
        raise ValueError(
            "Source rows do not reconcile with hourly aggregated trip counts."
        )
    return {
        "months_downloaded": len(audit),
        "valid_source_rows": raw,
        "aggregated_trip_starts": monthly,
        "monthly_total_check": "passed",
    }
