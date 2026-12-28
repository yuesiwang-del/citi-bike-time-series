# Forecasting Shared Bicycle Demand in New York City

A reproducible hourly Citi Bike demand forecasting project using official trip-history data.

## Research design

- **Period:** January 2020–December 2025
- **Official source:** https://citibikenyc.com/system-data
- **Target:** number of rides whose start timestamp falls in each clock hour (`Hourly Trip Count`)
- **Models:** Random Walk with Drift, ARIMA, SARIMA, and Support Vector Regression (SVR)
- **Seasonality:** explore daily (24-hour), weekly (168-hour), and annual patterns; choose the SARIMA seasonal period from training-set ACF evidence
- **Evaluation:** chronological 80% training / 20% test split; RMSE, MAE and sMAPE (MAPE is not used when zero counts occur)

## Important: validate before downloading six years

The first GitHub Actions run validates one official month (January 2025), checks the source schema, aggregates rides into hourly counts, and produces a validation artifact. This avoids downloading the entire multi-year archive before confirming the pipeline.

After validation succeeds, manually run **Full six-year analysis** in Actions. That run downloads all 72 monthly archives, builds the hourly series and produces model results, figures and an automatically generated report.

## Run on GitHub (no Colab required)

1. Open the **Actions** tab.
2. Select **Citi Bike: validate and analyse**.
3. For the first run, select **Run workflow** with mode `validate`.
4. Check the `citi-bike-validation` artifact and the run logs.
5. After validation passes, run again with mode `full` to process January 2020–December 2025.

The workflow uploads generated files as GitHub Actions artifacts. Raw monthly archives are cached in the runner and are not committed to the repository.

## Repository structure

- `run.py` — command-line entry point
- `src/data.py` — monthly official archive download, schema detection, chunked timestamp parsing and hourly aggregation
- `src/analysis.py` — time-series plots, calendar profiles, ACF/PACF and decomposition
- `src/models.py` — four forecasting models, metrics and residual diagnostics
- `src/report.py` — automatic Markdown report
- `tests/` — small synthetic tests
- `docs/methodology.md` — full research methodology
- `docs/data_dictionary.md` — source and derived variables
- `.github/workflows/run-analysis.yml` — validation/full-analysis workflow

## What counts as an hourly trip?

Every row is one ride. The ride is assigned to the hour containing its start timestamp (for example, 08:05, 08:12 and 08:35 all contribute to the 08:00–08:59 count). Hours with no observed starts are retained as zero. This target measures ride starts, not rides ending or bikes available at stations.

## Reproducibility

Python 3.11. The exact source month list, monthly record counts, selected seasonal period, train/test boundary, model parameters, metrics and diagnostics are saved with the output. Model performance is reported from actual runs only; no results are fabricated.
