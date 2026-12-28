from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.analysis import create_exploratory_figures
from src.data import load_hourly_data
from src.models import fit_and_compare
from src.report import generate_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def parse_args():
    parser = argparse.ArgumentParser(description="Citi Bike hourly demand forecasting")
    parser.add_argument("--mode", choices=["validate", "full"], default="validate")
    parser.add_argument("--start-month", default=None)
    parser.add_argument("--end-month", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "validate":
        start = args.start_month or "2025-01"
        end = args.end_month or "2025-01"
        output = Path("outputs/validation")
    else:
        start = args.start_month or "2020-01"
        end = args.end_month or "2025-12"
        output = Path("outputs/full")
    figures_dir = output / "figures"
    output.mkdir(parents=True, exist_ok=True)

    logging.info("Starting %s run for %s through %s", args.mode, start, end)
    series, source_audit = load_hourly_data(start, end)
    if len(series) < 24 * 14:
        raise RuntimeError("The selected data range is too short for the planned time-series analysis.")

    series.rename("trip_count").to_csv(output / "hourly_trip_counts.csv", index_label="hour")
    source_audit.to_csv(output / "monthly_source_audit.csv", index=False)

    # Full EDA is produced before model fitting so the seasonal pattern is visible.
    figures = create_exploratory_figures(series, figures_dir)
    metrics, forecasts, diagnostics, seasonal_period, acf_scores = fit_and_compare(series)
    metrics.to_csv(output / "model_comparison.csv", index=False)
    forecasts.to_csv(output / "test_predictions.csv", index_label="hour")
    diagnostics.to_csv(output / "residual_diagnostics.csv", index=False)
    pd.DataFrame([{"selected_seasonal_period": seasonal_period, **acf_scores}]).to_csv(
        output / "seasonal_period_selection.csv", index=False
    )

    report = generate_report(
        series, source_audit, metrics, diagnostics, seasonal_period,
        acf_scores, figures, output
    )
    logging.info("Completed. Report: %s", report)
    logging.info("Best RMSE model: %s", metrics.iloc[0]["Model"])


if __name__ == "__main__":
    main()
