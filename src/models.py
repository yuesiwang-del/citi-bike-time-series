from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.analysis import choose_seasonal_period


def calculate_metrics(actual, predicted) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual) + np.abs(predicted)
    smape = np.mean(np.divide(
        200.0 * np.abs(actual - predicted), denominator,
        out=np.zeros_like(denominator), where=denominator != 0,
    ))
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "sMAPE (%)": float(smape),
    }


def _feature_row(history: np.ndarray, timestamp: pd.Timestamp) -> np.ndarray:
    """Build causal SVR features from the observations available before timestamp."""
    if len(history) == 0:
        raise ValueError("SVR history cannot be empty")
    lag1 = float(history[-1])
    lag24 = float(history[-24]) if len(history) >= 24 else lag1
    lag168 = float(history[-168]) if len(history) >= 168 else lag1
    mean24 = float(np.mean(history[-24:]))
    mean168 = float(np.mean(history[-168:]))
    hour, weekday, month = timestamp.hour, timestamp.dayofweek, timestamp.month
    return np.asarray([
        lag1, lag24, lag168, mean24, mean168,
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7),
        np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
    ], dtype=float)


def _make_supervised(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    values = series.to_numpy(dtype=float)
    rows, target = [], []
    for i in range(168, len(values)):
        rows.append(_feature_row(values[:i], series.index[i]))
        target.append(values[i])
    return np.asarray(rows), np.asarray(target)


def _residual_summary(name: str, residuals: pd.Series) -> dict:
    residuals = pd.Series(residuals).replace([np.inf, -np.inf], np.nan).dropna()
    max_lag = min(168, max(24, len(residuals) // 5))
    lb = acorr_ljungbox(residuals, lags=[24, max_lag], return_df=True)
    return {
        "Model": name,
        "Residual mean": float(residuals.mean()),
        "Residual SD": float(residuals.std()),
        "Ljung-Box p (lag 24)": float(lb["lb_pvalue"].iloc[0]),
        "Ljung-Box p (lag 168 or maximum)": float(lb["lb_pvalue"].iloc[-1]),
    }


def _rolling_state_space_forecast(fitted, test: pd.Series) -> tuple[np.ndarray, pd.Series]:
    """One-step-ahead forecasts; append each observed test point without refitting."""
    predictions = []
    state = fitted
    for timestamp, observed in test.items():
        forecast = float(np.asarray(state.forecast(steps=1))[0])
        predictions.append(max(0.0, forecast))
        state = state.append(pd.Series([float(observed)], index=pd.DatetimeIndex([timestamp])), refit=False)
    return np.asarray(predictions), state


def fit_and_compare(series: pd.Series, test_fraction: float = 0.20) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int, dict]:
    """Chronological 80/20 one-step rolling-origin comparison of four requested models."""
    if not 0.05 <= test_fraction <= 0.40:
        raise ValueError("test_fraction must be between 0.05 and 0.40")
    split = int(len(series) * (1 - test_fraction))
    train, test = series.iloc[:split].astype(float), series.iloc[split:].astype(float)
    if len(train) < 24 * 14 or len(test) < 24:
        raise ValueError("Insufficient data: need at least 14 training days and 1 test day.")

    seasonal_period, acf_scores = choose_seasonal_period(train)
    forecasts = pd.DataFrame(index=test.index)
    residual_rows, metric_rows = [], []

    # Random Walk with Drift: update using the last observed value at every test step.
    drift = float(train.diff().dropna().mean())
    rw_prediction = test.shift(1)
    rw_prediction.iloc[0] = train.iloc[-1]
    forecasts["Random Walk with Drift"] = np.maximum(0, rw_prediction.to_numpy() + drift)
    metric_rows.append({"Model": "Random Walk with Drift",
                        **calculate_metrics(test, forecasts.iloc[:, -1])})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arima_fit = ARIMA(train, order=(2, 0, 1), trend="c").fit()
    arima_prediction, arima_updated = _rolling_state_space_forecast(arima_fit, test)
    forecasts["ARIMA(2,0,1)"] = arima_prediction
    metric_rows.append({"Model": "ARIMA(2,0,1)", **calculate_metrics(test, arima_prediction)})
    residual_rows.append(_residual_summary("ARIMA(2,0,1)", arima_fit.resid))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sarima_fit = SARIMAX(
            train, order=(1, 0, 1), seasonal_order=(1, 0, 0, seasonal_period),
            trend="c", enforce_stationarity=False, enforce_invertibility=False,
            simple_differencing=False,
        ).fit(disp=False, maxiter=100)
    sarima_prediction, sarima_updated = _rolling_state_space_forecast(sarima_fit, test)
    sarima_name = f"SARIMA(1,0,1)(1,0,0,{seasonal_period})"
    forecasts[sarima_name] = sarima_prediction
    metric_rows.append({"Model": sarima_name, **calculate_metrics(test, sarima_prediction)})
    residual_rows.append(_residual_summary("SARIMA", sarima_fit.resid))

    x_train, y_train = _make_supervised(train)
    svr = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, epsilon=0.1))
    svr.fit(x_train, y_train)
    history = train.to_numpy(dtype=float)
    svr_predictions = []
    for timestamp, observed in test.items():
        feature = _feature_row(history, timestamp).reshape(1, -1)
        prediction = float(svr.predict(feature)[0])
        svr_predictions.append(max(0.0, prediction))
        history = np.append(history, float(observed))
    forecasts["SVR (RBF)"] = svr_predictions
    metric_rows.append({"Model": "SVR (RBF)", **calculate_metrics(test, svr_predictions)})
    svr_train_resid = y_train - svr.predict(x_train)
    residual_rows.append(_residual_summary("SVR (RBF)", svr_train_resid))

    forecasts["Actual"] = test
    metrics = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)
    diagnostics = pd.DataFrame(residual_rows)
    return metrics, forecasts, diagnostics, seasonal_period, acf_scores
