# Research Methodology

## 1. Research question

Forecast hourly Citi Bike ride-start demand in New York City and compare traditional time-series methods with a machine-learning method.

## 2. Official data source and period

The source is Citi Bike System Data: https://citibikenyc.com/system-data. The target study period is January 2020 through December 2025. Citi Bike publishes monthly trip-history archives; a month may contain multiple CSV files and a large number of ride records.

The project first validates one month (January 2025). Only after that succeeds should the six-year workflow be run.

## 3. Target construction

Each source row represents one ride. Use the ride-start timestamp (`started_at` in newer files and `starttime` in older files). Assign each valid timestamp to the hour in which the ride began and count the records:

[
X_t = \text{number of ride starts during hour }t.
]

For example, starts at 08:05, 08:12 and 08:35 all contribute to the 08:00–08:59 count. Retain hours with zero starts. This target is ride starts per hour, not ride completions or station occupancy.

## 4. Exploratory analysis and seasonal patterns

Plot the hourly series and daily totals. Compare mean hourly demand by hour of day, weekday, month and hour of week. Inspect ACF/PACF.

- Lag 24 compares an hour with the same clock hour on the previous day.
- Lag 168 compares an hour with the same clock hour one week earlier.
- Monthly profiles and decomposition provide an exploratory view of annual changes.

The SARIMA seasonal period is selected from 24 or 168 by comparing the corresponding ACF values on training data only. The rule is transparent but simplified; discuss the ACF/PACF plots and practical context as well.

## 5. Models

1. **Random Walk with Drift:** one-step prediction is the previous observed value plus the average first difference estimated on training data.
2. **ARIMA(2,0,1):** a non-seasonal benchmark.
3. **SARIMA(1,0,1)(1,0,0,s):** seasonal autoregressive component with period (s=24) or (s=168), selected from training ACF.
4. **SVR (RBF):** supervised regression using lag 1, lag 24, lag 168, rolling means and calendar encodings.

The models are compared on the same test timestamps.

## 6. Train/test design and evaluation

Split chronologically: first 80% training and final 20% test. Do not shuffle time-series observations. Use one-step rolling-origin prediction: after each test hour is observed, it becomes available as history for predicting the next hour. Report RMSE, MAE and sMAPE. Conventional MAPE is unsuitable when actual hourly counts can be zero.

For fitted ARIMA/SARIMA/SVR models, inspect residual mean, residual standard deviation and Ljung–Box p-values. Residual autocorrelation suggests that the model has not captured all temporal dependence.

## 7. Limitations

The analysis is system-wide and univariate. Weather, holidays, events, station-level inventory, network growth and service disruptions are not modelled. Citi Bike historical timestamps are treated as local wall-clock time; daylight-saving transitions may create repeated or skipped local clock labels. The annual pattern is explored but is not explicitly included as a second seasonal component in the single-season SARIMA model.
