# NYC Citi Bike Hourly Demand Forecasting

Official source: https://citibikenyc.com/system-data

Study period: January 2024–December 2025. Target: hourly count of trips based on the started_at timestamp. The project downloads official monthly archives, aggregates trip starts, explores trend and daily/weekly/monthly patterns, and compares AR(1), MA(1), and ARMA(1,1).

ACF lag 24 compares the same clock hour on adjacent days; lag 168 compares the same clock hour on adjacent weeks. To handle the recurring hour-of-week pattern without SARIMA or Holt-Winters, an hour-of-week mean profile is estimated from training data only, removed before fitting, and added back to forecasts.

All models use the same chronological 14-day test set. Evaluation: RMSE, MAE and sMAPE. Scores are calculated from actual downloaded data, never hard-coded.

## Run entirely on GitHub
Open Actions → Run Citi Bike analysis → Run workflow. GitHub Actions installs Python dependencies, downloads the official source data, runs the pipeline, and uploads tables, figures and a Markdown summary as a downloadable artifact. No Colab or local installation is required.

Raw data is cached during the workflow and is not committed to GitHub. The first run may take time because the monthly source archives are large. Missing months cause the pipeline to stop rather than fabricate zero observations.