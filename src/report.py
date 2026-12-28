from __future__ import annotations

from pathlib import Path

import pandas as pd


def generate_report(
    series: pd.Series,
    source_audit: pd.DataFrame,
    metrics: pd.DataFrame,
    diagnostics: pd.DataFrame,
    seasonal_period: int,
    acf_scores: dict[str, float],
    figure_paths: dict[str, Path],
    output_dir: str | Path,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best = metrics.iloc[0]
    total_rows = int(source_audit["raw_trip_rows_with_valid_start"].sum()) if not source_audit.empty else int(series.sum())
    lines = [
        "# Forecasting Shared Bicycle Demand in New York City",
        "",
        "## Abstract",
        "This project studies hourly Citi Bike ride-start demand using official trip-history archives. Each ride is assigned to the clock hour containing its start timestamp. The analysis explores daily, weekly and annual patterns and compares Random Walk with Drift, ARIMA, SARIMA and Support Vector Regression (SVR). Models are evaluated chronologically using an 80/20 split and one-step rolling-origin predictions.",
        "",
        "## 1. Introduction",
        "Shared bicycle systems are part of urban transport. Understanding when rides start can support demand planning. The research question is: how do hourly Citi Bike ride starts vary over time, and how do traditional time-series models compare with a machine-learning model for short-horizon prediction?",
        "",
        "## 2. Data source and preparation",
        "Source: [Citi Bike System Data](https://citibikenyc.com/system-data), the official trip-history archive.",
        f"Observed period: {series.index.min()} to {series.index.max()}.",
        f"Hourly observations: {len(series):,}.",
        f"Total valid ride starts counted: {int(series.sum()):,}.",
        f"Valid source ride rows recorded in monthly audit: {total_rows:,}.",
        "Only the start-time field is needed for the target. The parser supports the historical column names started_at and starttime. Invalid or missing timestamps are excluded. Each timestamp is assigned to its local clock hour and all zero-count hours are retained.",
        "Citi Bike historical timestamps are treated as local wall-clock times. Daylight-saving transitions can create repeated or skipped local clock labels; this is documented as a limitation of the hourly aggregation.",
        "",
        "### Monthly source audit",
        source_audit.to_markdown(index=False) if not source_audit.empty else "Source audit is not available for this run.",
        "",
        "## 3. Exploratory data analysis",
        "The figures include the hourly and daily series, average demand by hour of day, weekday, month and hour of week, plus ACF/PACF and weekly decomposition. ACF lag 24 compares observations one day apart; lag 168 compares observations one week apart.",
        f"Training-set ACF at lag 24: {acf_scores['acf_lag_24']:.4f}.",
        f"Training-set ACF at lag 168: {acf_scores['acf_lag_168']:.4f}.",
        f"The seasonal period selected for SARIMA is **{seasonal_period} hours** based on the larger of these two training-set ACF values. This is a simple, transparent selection rule and should be interpreted alongside the plots.",
        "",
        "## 4. Models and methodology",
        "The data are split in chronological order: the first 80% is used for training and the final 20% for testing. No random shuffling is performed. Each test prediction is one-step-ahead: after the actual value for an hour is observed, it may be used as history for the next hour.",
        "",
        "1. **Random Walk with Drift:** predicts the previous observed value plus the average first difference estimated from training data.",
        "2. **ARIMA(2,0,1):** a non-seasonal autoregressive integrated moving-average benchmark.",
        f"3. **SARIMA(1,0,1)(1,0,0,{seasonal_period}):** adds one seasonal autoregressive term at the selected daily or weekly period.",
        "4. **SVR (RBF):** a support vector regression model using lag 1, lag 24, lag 168, rolling means and calendar sine/cosine features.",
        "",
        "## 5. Results",
        "### Forecast accuracy",
        metrics.to_markdown(index=False, floatfmt=".4f"),
        "",
        "### Residual diagnostics",
        diagnostics.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"The lowest test RMSE in this run is **{best['Model']}** (RMSE {best['RMSE']:.4f}, MAE {best['MAE']:.4f}, sMAPE {best['sMAPE (%)']:.2f}%). This is an observed result for this specific time split, not a claim that the model will always perform best.",
        "",
        "A Ljung–Box p-value below 0.05 indicates evidence of remaining autocorrelation in the corresponding fitted residuals. Residual diagnostics and the forecast plot should be considered together with the accuracy table.",
        "",
        "## 6. Discussion and limitations",
        "This is a system-wide demand series. Weather, holidays, special events, station-level bike availability, station network changes and service disruptions are not included as explanatory variables. The SVR is a one-step rolling forecast using observed past values. The annual pattern is explored through month profiles and decomposition, but the selected SARIMA specification includes only one seasonal period. Local wall-clock timestamps have daylight-saving ambiguities.",
        "",
        "## 7. Conclusion",
        f"On the chronological test set, {best['Model']} achieved the lowest RMSE among the four evaluated methods. The comparison illustrates the value and limitations of seasonal structure and nonlinear regression for hourly shared-bike demand. Conclusions should be updated if the date range, seasonal selection or evaluation design changes.",
        "",
        "## References",
        "Citi Bike. (n.d.). *System Data*. https://citibikenyc.com/system-data",
        "Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. https://otexts.com/fpp3/",
        "",
        "## Figures",
    ]
    for name, path in figure_paths.items():
        lines.extend(["", f"### {name.replace('_', ' ').title()}", f"![{name}]({path.relative_to(out).as_posix()})"])
    report_path = out / "FINAL_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
