# Forecasting Shared Bicycle Demand in New York City

Period: January 2020–December 2025. Source: official Citi Bike System Data, https://citibikenyc.com/system-data. Target: ride starts per clock hour.

Models: Random Walk with Drift, AIC-selected ARIMA, AIC-selected SARIMA, and RBF Support Vector Regression.

## Pipeline
1. Download official monthly ZIP files and read start timestamps in chunks.
2. Aggregate ride starts by hour, retaining zero-count hours.
3. Validate monthly source totals, hourly continuity, non-negative counts and missing values.
4. Explore hourly/daily series, hour-of-day, weekday, month, ACF/PACF and seasonal profiles.
5. Compare 24-hour and 168-hour first-difference ACF; explore annual patterns using month profiles.
6. Select ARIMA/SARIMA candidate orders using training-only AIC.
7. Compare four models on chronological 80/20 split with one-step rolling predictions.
8. Produce RMSE, MAE, sMAPE, residual diagnostics, forecast plots and Markdown/PDF report.

## Run on GitHub
Open Actions, select Citi Bike validate and analyse, and choose validate first. After inspecting the artifact, choose full for January 2020–December 2025. The workflow uploads generated output files as an artifact; raw ZIP archives are not committed.

## Run locally
Install requirements, run unit tests, then:
python run.py --mode validate
python run.py --mode full

## Notes
Zero-count hours are valid observations. MAPE is not used because actual counts can be zero; sMAPE is reported. SVR uses at most 6,000 regularly spaced training samples to bound RBF kernel computation. The SARIMA model uses one selected seasonal period, so daily, weekly and annual cycles cannot all be represented simultaneously. Local daylight-saving clock changes require careful interpretation.
