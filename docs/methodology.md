# Methodology

## Objective
Forecast NYC Citi Bike trip starts per hour using official trip-history data.

## Unit and target
Each source row represents one ride. Parse `started_at`, floor it to the hour, and count ride starts in each hour. This measures trip starts, not bikes currently in use.

## Period
January 2024–December 2025. The calendar index has 17,544 hourly slots. This is an expected index length, not a verified count of valid source observations. The pipeline reports downloaded months and missing-hour coverage.

## Exploratory analysis
Plot hourly and daily counts; compare average counts by hour, weekday and month; inspect ACF at lags 24 and 168. Lag 24 compares the same clock hour on adjacent days; lag 168 compares the same hour on adjacent weeks.

## Models
1. Random Walk with Drift (benchmark).
2. ARIMA (non-seasonal).
3. SARIMA (candidate daily seasonal period 24; chosen after examining ACF and seasonal profiles).
4. SVR using lagged demand and calendar features.

Also report a seasonal-naive lag-168 benchmark separately. Do not assume any model will win before testing.

## Evaluation
Chronological 80/20 split; MAE, RMSE and sMAPE; residual plots, residual ACF and Ljung–Box tests. No random shuffling.

## Limitations
System-wide trip starts are not station availability. Weather, holidays, disruptions and station-network growth are not included in this first univariate comparison.