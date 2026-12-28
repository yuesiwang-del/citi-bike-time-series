# Hourly Citi Bike Trip Demand in New York City (2024–2025)

## Abstract
This study aggregates official Citi Bike trip starts into hourly observations, explores calendar patterns, and compares AR(1), MA(1), and ARMA(1,1). Insert actual generated metrics after the workflow runs; no findings are assumed in advance.

## 1. Introduction
Research question: how does hourly trip-start demand vary over time, and how accurately can traditional time-series models forecast it?

## 2. Data
Source: Citi Bike System Data, https://citibikenyc.com/system-data. Period: January 2024–December 2025. The started_at timestamp is floored to the hour and trip starts are counted. Missing monthly archives stop the pipeline rather than being treated as zero trips.

## 3. Exploratory analysis
Discuss daily demand, profiles by hour/weekday/month, and ACF/PACF. Lag 24 compares the same hour one day apart; lag 168 compares the same hour one week apart.

## 4. Models and evaluation
Compare AR(1), MA(1), and ARMA(1,1). Estimate the 168-slot hour-of-week profile from training data only, remove it before fitting, and add it back to forecasts. Hold out the latest 14 days. Report RMSE, MAE and sMAPE on identical timestamps.

## 5. Results and discussion
Insert outputs/model_comparison.csv and outputs/figures/forecast_comparison.png. Discuss actual error differences and model limitations.

## 6. Conclusion
Summarize the demand patterns and empirical model comparison. Weather, holidays, special events and station-level demand are outside this first system-wide model.

## Reference
Citi Bike. System Data. https://citibikenyc.com/system-data
