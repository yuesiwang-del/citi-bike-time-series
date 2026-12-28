# NYC Citi Bike Hourly Demand Forecasting (2024–2025)

A reproducible time-series project using official Citi Bike trip-history records to forecast hourly trip-start demand in New York City.

## Research question
How accurately can traditional time-series models and a machine-learning model forecast the number of Citi Bike trips that begin in each hour?

## Official data source
Citi Bike System Data: https://citibikenyc.com/system-data  
Monthly archive pattern: https://s3.amazonaws.com/tripdata/YYYYMM-citibike-tripdata.zip

Citi Bike states that the trip history contains ride identifiers, bike type, start/end timestamps, station information, coordinates, and member/casual status. Some months contain multiple CSV files inside one archive; all CSV members must be included.

## Study design
- Period: January 2024–December 2025.
- Frequency: hourly.
- Target: number of trips whose `started_at` timestamp falls within each hour.
- Expected hourly slots: 17,544 (2024 is a leap year). This is the expected calendar index, not a verified count of non-missing source observations.
- Raw files are downloaded and processed in chunks in Google Colab; they are not committed to GitHub.

## Models
1. Random Walk with Drift — benchmark.
2. ARIMA — non-seasonal time-series model.
3. SARIMA — seasonal ARIMA; candidate daily period 24, checked against ACF diagnostics.
4. SVR — Support Vector Regression with lag and calendar features.

A weekly seasonal-naive forecast (lag 168) is also included as a benchmark. ACF at lag 24 compares the same hour on adjacent days; lag 168 compares the same hour on adjacent weeks. Model choices are validated using observed diagnostics, not assumed in advance.

## Evaluation
Chronological 80/20 train/test split; MAE, RMSE and sMAPE; residual ACF and Ljung–Box diagnostics; actual-versus-predicted plots. No random shuffling.

## Run
Open `notebooks/01_citibike_hourly_forecasting.ipynb` in Google Colab and run cells from top to bottom. The notebook checks archive availability, schema, coverage and missing hours before fitting models.

## Repository layout
- `notebooks/`: complete analysis notebook.
- `docs/`: methodology and data dictionary.
- `data/`: data handling notes (raw data stays outside Git).
- `src/`: reusable-code notes.
- `figures/`: exported figure notes.

## Limitations
This is system-wide trip-start demand, not station availability or the number of bicycles currently in use. Weather, holidays, service changes and station-network growth are not included in the first univariate comparison. No model is assumed to perform best before testing.
