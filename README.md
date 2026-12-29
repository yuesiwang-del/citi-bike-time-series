# Forecasting Shared Bicycle Demand in New York City

Period: January 2020–December 2025. Source: official Citi Bike System Data, https://citibikenyc.com/system-data. Target: ride starts per clock hour.

Models: Random Walk with Drift, AIC-selected ARIMA, AIC-selected SARIMA, and RBF Support Vector Regression.

## Pipeline
1. Read annual archives through 2023 and monthly ZIP files thereafter and read start timestamps in chunks.
2. Aggregate ride starts by hour, retaining zero-count hours.
3. Validate monthly source totals, hourly continuity, non-negative counts and missing values.
4. Explore hourly/daily series, hour-of-day, weekday, month, ACF/PACF and seasonal profiles.
5. Compare 24-hour and 168-hour first-difference ACF; explore annual patterns using month profiles.
6. Select ARIMA/SARIMA candidate orders using training-only AIC.
7. Compare four models on chronological 80/20 split with one-step rolling predictions.
8. Produce fitting-sample and test RMSE, MAE, sMAPE, residual diagnostics, forecast plots and Markdown/PDF report.

## Run on GitHub
Open Actions, select Citi Bike complete project, and choose validate first. After inspecting the artifact, choose full for January 2020–December 2025. The workflow uploads generated output files as an artifact; raw ZIP archives are not committed.

## Run locally
Install requirements, run unit tests, then:
python run.py --mode validate
python run.py --mode full

## Notes
Zero-count hours are valid observations. MAPE is not used because actual counts can be zero; sMAPE is reported. SVR uses at most 3,000 regularly spaced training samples to bound RBF kernel computation. The SARIMA model uses one selected seasonal period, so daily, weekly and annual cycles cannot all be represented simultaneously. Local daylight-saving clock changes require careful interpretation.

## Reproducible checks

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --mode validate
python run.py --mode full --start-month 2025-01 --end-month 2025-02
```

For the six-year study omit both month arguments in full mode. Allow space for
one annual archive plus an extracted month. Temporary downloads are released as
the run advances. For offline reuse put YYYY.zip or YYYYMM.zip under data/raw.
Include the following month (January 2026 for the full run) to recover late
starts. Each target month uses its own archive and the next only. Ride IDs are
deduplicated within each target month where supplied. Older rows without IDs
are counted individually. The source audit records invalid dates, out-of-month
rows and recovered trips. A missing lookahead archive stops the run.

In outputs/full, train_metrics.csv and train_fitted.csv describe actual fitting
rows after warm-up. Only the common test interval in model_comparison.csv should
be used for ranking. See equations.json and coefficients.json for the fitted
models. Keep the figures directory alongside FINAL_REPORT.md.

## Restarting after aggregation

If the same study period has been fully aggregated, keep both files in
`data/processed/` together and run `python run.py --mode full --reuse-processed`.
Include the same month arguments for a custom study. The flag checks the exact
calendar and monthly totals before fitting. It cannot verify the origin or
freshness of those files. Omit it to reprocess official archives.

For a 168-hour seasonal period the Kalman state is large. Candidate fits retain
only information needed to rank by AIC. The final fit retains one-step forecasts
and prediction states without fixed-interval smoothing or parameter standard
errors. For reproducible CPU use on Linux, set OPENBLAS_NUM_THREADS=1 and
OMP_NUM_THREADS=1 before running Python.

## Daily versus weekly seasonality

Full mode compares a fixed ARIMA(1,0,1) base with daily and weekly seasonal
AR extensions. Training-only validation selects the SARIMA period used by
the four-model study. The separate fixed-order results are in
`revision_validation.csv` and `revision_test.csv`, with matching hourly
`*_predictions.csv` files and `figures/period_comparison.png`. See
[methodology](docs/methodology.md) for windows, AIC and residual diagnostics.
