# Methodology

The official Citi Bike monthly trip-history archives are used for January 2020–December 2025. Each source row is one ride. The start timestamp is floored to its local clock hour and counted. Missing timestamps are excluded; zero-count hours are retained.

Exploratory analysis includes hourly and daily plots, hour-of-day, weekday, hour-of-week and month profiles, plus ACF/PACF. Lag 24 represents the same clock hour one day earlier; lag 168 represents the same clock hour one week earlier. First-difference ACF describes the daily and weekly cycles. Validation RMSE selects the seasonal period. Annual patterns are explored by calendar month rather than adding an 8760-hour seasonal state.

Four models are compared: (1) Random Walk with Drift; (2) ARIMA with order selected by AIC from a predeclared candidate set; (3) SARIMA with seasonal period 24 or 168 and candidate orders selected by AIC; (4) RBF-SVR using lagged counts, rolling means and cyclical calendar features. Candidate selection uses training observations only. SVR is fitted on at most 3,000 regularly spaced training samples to control kernel cost.

The first 80% of observations form the training set and the final 20% form the test set. No random shuffling is used. All models are evaluated on the same test timestamps with one-step rolling forecasts. Metrics are RMSE, MAE and sMAPE; conventional MAPE is unsuitable when actual counts can be zero.

Residual analysis includes standardized residual plots, residual ACF and Ljung–Box tests. Limitations include omitted weather, holidays, special events, station-level availability, network changes and daylight-saving transitions in local wall-clock timestamps.

Monthly inputs before 2024 are extracted from annual archives. To handle late
publication, each month also takes matching starts from the next archive.
Observations arriving later than that window are outside this audit. See
monthly_source_audit.csv for reconciliation. ARIMA and SARIMA fit on up to
180 recent training days. Their AIC searches use up to 120 and 60 days
respectively. Nonconvergent candidates are excluded. Block filtering uses
one-step Kalman forecasts before the contemporaneous measurement update.
Training errors use each model's own fitting timestamps after initialization.
SVR residual diagnostics use continuous training timestamps after the first
week, including rows between fitting samples. These diagnostics are exploratory.

## Controlled period comparison

Reserve the last 28 days of training (at most a quarter of training hours).
Fit on the preceding 180 days or all available earlier hours if fewer.
Use the same base ARIMA(1,0,1) for all three controls. For centered counts x,
the equation is (1 - phi B)(1 - Phi B^s)x = (1 + theta B)e.
Set Phi to zero for the baseline, or use s = 24 and s = 168.
Bound the dynamic parameters in [-0.999, 0.999]. Initialize unavailable
centered observations and innovations at zero. Exclude a common 169-hour
warm-up and minimize conditional squared innovations. The Gaussian conditional
AIC includes the fitted mean and variance. Ljung-Box p-values use two dynamic
degrees of freedom for the baseline and three for each seasonal model.

Select the seasonal period using rolling one-step validation RMSE, with MAE
then the shorter period breaking ties. Refit each control on the last 180 days
of training and compare on the same final 20% of hours. Coefficients stay fixed
as actuals arrive. The original four-model study uses the selected period
and its own state-space AIC order search. Compare AIC within each controlled
table only. The test interval was previously inspected, so the follow-up
analysis is retrospective.
