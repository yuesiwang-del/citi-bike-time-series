from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.analysis import create_exploratory_figures
from src.cleaning import validate_hourly_series, validate_source_audit
from src.data import load_hourly_data
from src.diagnostics import diagnose_residuals
from src.evaluation import create_forecast_figures
from src.models import fit_and_compare
from src.refinement import export_revision
from src.report import generate_report
from src.seasonality import analyse_seasonality

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main():
    p = argparse.ArgumentParser(description="Citi Bike hourly demand forecasting")
    p.add_argument("--mode", choices=["validate", "full"], default="validate")
    p.add_argument("--start-month")
    p.add_argument("--end-month")
    p.add_argument(
        "--reuse-processed",
        action="store_true",
        help="Resume from an existing matching pair of hourly and monthly CSV files",
    )
    a = p.parse_args()
    start, end = (
        (a.start_month or "2025-01", a.end_month or "2025-01")
        if a.mode == "validate"
        else (a.start_month or "2020-01", a.end_month or "2025-12")
    )
    out = Path("outputs") / a.mode
    figs = out / "figures"
    out.mkdir(parents=True, exist_ok=True)

    if a.reuse_processed:
        log.info("Checking processed files for %s to %s", start, end)
        root = Path("data/processed")
        series = pd.read_csv(
            root / "hourly_trip_counts.csv", index_col="hour", parse_dates=["hour"]
        )["trip_count"]
        audit = pd.read_csv(root / "monthly_source_audit.csv")
        expected = pd.date_range(
            pd.Period(start, "M").start_time,
            (pd.Period(end, "M") + 1).start_time,
            freq="h",
            inclusive="left",
        )
        if not series.index.equals(expected):
            raise ValueError("Processed hours do not match the requested date range")
        series = series.asfreq("h")
    else:
        log.info("Download and aggregate %s to %s", start, end)
        series, audit = load_hourly_data(start, end)
    quality = validate_hourly_series(series)
    audit_quality = validate_source_audit(audit, series)
    (out / "data_quality.json").write_text(
        json.dumps({"series": quality, "source_audit": audit_quality}, indent=2),
        encoding="utf-8",
    )
    series.rename("trip_count").to_csv(
        out / "hourly_trip_counts.csv", index_label="hour"
    )
    audit.to_csv(out / "monthly_source_audit.csv", index=False)

    log.info("Create exploratory and seasonality outputs")
    eda = create_exploratory_figures(series, figs / "exploratory")
    seasonal, season_figs = analyse_seasonality(series, figs / "seasonality")

    # One-month validation deliberately validates download, schema, aggregation,
    # quality checks and EDA only. It is too short for a defensible train/test
    # comparison with weekly seasonal models. Model fitting happens in full mode.
    if a.mode == "validate":
        summary = {
            "status": "data_pipeline_validation_completed",
            "period_start": str(series.index.min()),
            "period_end": str(series.index.max()),
            "hourly_observations": len(series),
            "trip_starts": int(series.sum()),
            "source_audit": audit_quality,
            "seasonality_exploration": seasonal,
            "note": "One-month validation does not fit forecasting models. Run mode=full for the six-year model comparison.",
        }
        (out / "validation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        log.info(
            "Validation complete. Model fitting is intentionally reserved for full six-year data."
        )
        return

    log.info("Fit and compare four models on the complete period")
    r = fit_and_compare(series, figure_dir=str(figs / "model_selection"))
    r["seasonality"]["full_series_exploratory_period"] = seasonal["selected_period"]
    r["train_metrics"].to_csv(out / "train_metrics.csv", index=False)
    r["train_fitted"].to_csv(out / "train_fitted.csv", index_label="hour")
    (out / "equations.json").write_text(json.dumps(r["equations"], indent=2))
    (out / "coefficients.json").write_text(
        json.dumps(r["coefficients"], allow_nan=False)
    )
    r["metrics"].to_csv(out / "model_comparison.csv", index=False)
    r["forecasts"].to_csv(out / "test_predictions.csv", index_label="hour")
    r["parameters"].to_csv(out / "model_parameters.csv", index=False)
    r["arima_search"].to_csv(out / "arima_candidate_search.csv", index=False)
    r["sarima_search"].to_csv(out / "sarima_candidate_search.csv", index=False)
    (out / "seasonality_selection.json").write_text(
        json.dumps(r["seasonality"], indent=2), encoding="utf-8"
    )

    diag, diag_figs = diagnose_residuals(r["residuals"], figs / "residuals")
    diag.to_csv(out / "residual_diagnostics.csv", index=False)
    forecast_figs = create_forecast_figures(r["forecasts"], figs / "forecasts")
    all_figs = {
        **{f"eda_{k}": v for k, v in eda.items()},
        **{f"seasonality_{k}": v for k, v in season_figs.items()},
        **{f"diagnostics_{k}": v for k, v in diag_figs.items()},
        **{f"forecasts_{k}": v for k, v in forecast_figs.items()},
    }
    all_figs["period_comparison"] = export_revision(r,out)
    md, pdf = generate_report(series, audit, audit_quality, r, diag, all_figs, out)
    log.info("Finished. Markdown: %s | PDF: %s", md, pdf)
    log.info("Best RMSE model: %s", r["metrics"].iloc[0]["Model"])


if __name__ == "__main__":
    main()
