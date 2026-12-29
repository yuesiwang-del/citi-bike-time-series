from __future__ import annotations

import ast
import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.evaluation import calculate_metrics
from src.refinement import compare_window, select_period
from src.seasonality import analyse_seasonality


def _features(history, timestamp):
    values = np.asarray(history, dtype=float)
    l1 = float(values[-1])
    l24 = float(values[-24]) if len(values) >= 24 else l1
    l168 = float(values[-168]) if len(values) >= 168 else l1
    h, d, m = timestamp.hour, timestamp.dayofweek, timestamp.month
    return [
        l1,
        l24,
        l168,
        float(np.mean(values[-24:])),
        float(np.mean(values[-168:])),
        np.sin(2 * np.pi * h / 24),
        np.cos(2 * np.pi * h / 24),
        np.sin(2 * np.pi * d / 7),
        np.cos(2 * np.pi * d / 7),
        np.sin(2 * np.pi * m / 12),
        np.cos(2 * np.pi * m / 12),
    ]


def _supervised(series):
    values = series.to_numpy(dtype=float)
    x = []
    y = []
    for i in range(168, len(values)):
        x.append(_features(values[:i], series.index[i]))
        y.append(values[i])
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def _check_fit(fit):
    if not fit.mle_retvals.get("converged", False) or not np.isfinite(fit.aic):
        raise ValueError("Optimizer failed to converge or returned invalid AIC")
    return fit


def _equation(fit, d):
    def polynomial(coefficients):
        return "1" + "".join(
            f" {c:+.6g} B^{i}" for i, c in enumerate(coefficients) if i and c
        )

    params = fit.params
    target = (
        f"(1-B)y_t - {params.get('x1', 0):.6g}"
        if d
        else f"y_t - {params.get('const', 0):.6g}"
    )
    return (
        f"({polynomial(fit.polynomial_reduced_ar)})({target}) = "
        f"{params.get('intercept', 0):.6g} + ({polynomial(fit.polynomial_reduced_ma)}) e_t"
    )


def _arima_search(train):
    sample = train.tail(min(len(train), 24 * 120))
    candidates = [(1, 0, 0), (2, 0, 0), (1, 0, 1), (2, 0, 1), (1, 1, 1), (2, 1, 1)]
    rows = []
    for order in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("default")
                fitted = ARIMA(
                    sample, order=order, trend="c" if order[1] == 0 else "t"
                ).fit()
            _check_fit(fitted)
            rows.append(
                {
                    "order": str(order),
                    "AIC": float(fitted.aic),
                    "BIC": float(fitted.bic),
                }
            )
        except Exception as exc:
            rows.append(
                {"order": str(order), "AIC": np.inf, "BIC": np.inf, "error": str(exc)}
            )
    table = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    if table.empty or not np.isfinite(table.iloc[0]["AIC"]):
        raise RuntimeError("All ARIMA candidate fits failed.")
    return ast.literal_eval(table.iloc[0]["order"]), table


def _sarima_search(train, period):
    sample = train.tail(min(len(train), 24 * 60))
    candidates = [
        ((1, 0, 0), (1, 0, 0, period)),
        ((1, 0, 1), (1, 0, 0, period)),
        ((1, 0, 1), (0, 0, 1, period)),
    ]
    rows = []
    for order, seasonal_order in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("default")
                logging.info("Fitting SARIMA candidate %s %s", order, seasonal_order)
                fitted = SARIMAX(
                    sample,
                    order=order,
                    seasonal_order=seasonal_order,
                    trend="c",
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=60, low_memory=True, cov_type="none")
            _check_fit(fitted)
            rows.append(
                {
                    "order": str(order),
                    "seasonal_order": str(seasonal_order),
                    "AIC": float(fitted.aic),
                    "BIC": float(fitted.bic),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "order": str(order),
                    "seasonal_order": str(seasonal_order),
                    "AIC": np.inf,
                    "BIC": np.inf,
                    "error": str(exc),
                }
            )
    table = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    if table.empty or not np.isfinite(table.iloc[0]["AIC"]):
        raise RuntimeError("All SARIMA candidate fits failed.")
    best = table.iloc[0]
    return (
        ast.literal_eval(best["order"]),
        ast.literal_eval(best["seasonal_order"]),
    ), table


def _rolling_forecast(fitted, test):
    """Forecast one step, then extend the filtered state with that observed test value."""
    if hasattr(fitted, "filter_results"):
        # Kalman innovations are one-step predictions before each state update.
        state = fitted
        blocks = []
        for start in range(0, len(test), 128):
            state = state.extend(test.iloc[start : start + 128])
            blocks.append(np.asarray(state.filter_results.forecasts[0]).copy())
        result = np.concatenate(blocks)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite forecast")
        return np.maximum(result, 0)
    state = fitted
    predictions = []
    endog_name = getattr(state.model, "endog_names", None) or test.name or "y"
    for timestamp, observed in test.items():
        forecast = np.asarray(state.forecast(steps=1), dtype=float).reshape(-1)
        predictions.append(max(0.0, float(forecast[0])))
        observation = pd.Series(
            [float(observed)], index=pd.DatetimeIndex([timestamp]), name=endog_name
        )
        state = state.extend(observation)
    return np.asarray(predictions, dtype=float)


def fit_and_compare(
    series,
    test_fraction=0.20,
    figure_dir="outputs/full/figures/model_selection",
    model_fit_days=180,
    svr_sample_cap=3000,
):
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("The hourly series must use a DatetimeIndex.")
    if series.index.has_duplicates or not series.index.is_monotonic_increasing:
        raise ValueError("The hourly series index must be sorted and unique.")
    if series.isna().any() or (series < 0).any():
        raise ValueError("The target must contain non-negative, non-missing counts.")
    if not 0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be between 0 and 0.5.")
    split = int(len(series) * (1 - test_fraction))
    train = series.iloc[:split].astype(float)
    test = series.iloc[split:].astype(float)
    if len(train) < 24 * 30 or len(test) < 24:
        raise ValueError("Need at least 30 training days and 24 test hours.")
    seasonal, _ = analyse_seasonality(train, figure_dir)
    period, validation, validation_predictions = select_period(
        train, 24 * int(model_fit_days)
    )
    seasonal.update(
        acf_period=seasonal["selected_period"],
        selected_period=period,
        selected_period_label="daily (24 hours)"
        if period == 24
        else "weekly (168 hours)",
        selection_basis="Lower rolling validation RMSE, then MAE, then shorter period",
        validation_start=validation.iloc[0].Start,
        validation_end=validation.iloc[0].End,
    )
    fit_sample = train.tail(min(len(train), 24 * int(model_fit_days)))
    revision_test, revision_predictions = compare_window(fit_sample, test)
    forecasts = pd.DataFrame(index=test.index)
    residuals = {}
    parameters = []

    drift = float(train.diff().dropna().mean())
    rw_predictions = []
    previous = float(train.iloc[-1])
    for actual in test.to_numpy(dtype=float):
        rw_predictions.append(max(0.0, previous + drift))
        previous = float(actual)
    forecasts["Random Walk with Drift"] = rw_predictions
    residuals["Random Walk with Drift"] = train.diff().dropna() - drift
    parameters.append(
        {
            "Model": "Random Walk with Drift",
            "order": "one-step random walk",
            "seasonal_order": "None",
            "AIC": np.nan,
            "BIC": np.nan,
            "fit_observations": len(train),
        }
    )

    arima_order, arima_candidates = _arima_search(train)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        arima_fit = ARIMA(
            fit_sample, order=arima_order, trend="c" if arima_order[1] == 0 else "t"
        ).fit()
    _check_fit(arima_fit)
    forecasts[f"ARIMA{arima_order}"] = _rolling_forecast(arima_fit, test)
    residuals[f"ARIMA{arima_order}"] = pd.Series(
        np.asarray(arima_fit.resid, dtype=float), index=fit_sample.index
    )
    parameters.append(
        {
            "Model": "ARIMA",
            "order": str(arima_order),
            "seasonal_order": "None",
            "AIC": float(arima_fit.aic),
            "BIC": float(arima_fit.bic),
            "fit_observations": len(fit_sample),
        }
    )

    (sarima_order, seasonal_order), sarima_candidates = _sarima_search(train, period)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        logging.info("Refitting SARIMA %s %s", sarima_order, seasonal_order)
        seasonal_model = SARIMAX(
            fit_sample,
            order=sarima_order,
            seasonal_order=seasonal_order,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        # Retain prediction states for extend() but skip the unused smoother,
        # filtered covariance history and parameter standard errors.
        seasonal_model.ssm.set_conserve_memory(
            memory_no_smoothing=True, memory_no_gain=True, memory_no_filtered_cov=True
        )
        sarima_fit = seasonal_model.fit(disp=False, maxiter=100, cov_type="none")
    _check_fit(sarima_fit)
    forecasts[f"SARIMA{sarima_order}{seasonal_order}"] = _rolling_forecast(
        sarima_fit, test
    )
    residuals["SARIMA"] = pd.Series(
        np.asarray(sarima_fit.resid, dtype=float), index=fit_sample.index
    )
    parameters.append(
        {
            "Model": "SARIMA",
            "order": str(sarima_order),
            "seasonal_order": str(seasonal_order),
            "AIC": float(sarima_fit.aic),
            "BIC": float(sarima_fit.bic),
            "fit_observations": len(fit_sample),
        }
    )

    x_train, y_train = _supervised(train)
    selected = np.arange(len(y_train))
    if len(y_train) > svr_sample_cap:
        selected = np.linspace(0, len(y_train) - 1, svr_sample_cap, dtype=int)
        x_fit, y_fit = x_train[selected], y_train[selected]
    else:
        x_fit, y_fit = x_train, y_train
    svr = TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            SVR(kernel="rbf", C=10.0, epsilon=0.1, cache_size=1000, tol=1e-3),
        ),
        transformer=StandardScaler(),
    )
    svr.fit(x_fit, y_fit)
    history = train.to_numpy(dtype=float)
    svr_predictions = []
    for timestamp, actual in test.items():
        feature = np.asarray(_features(history, timestamp), dtype=float).reshape(1, -1)
        svr_predictions.append(max(0.0, float(svr.predict(feature)[0])))
        history = np.append(history, float(actual))
    forecasts["SVR (RBF)"] = svr_predictions
    residuals["SVR (RBF)"] = pd.Series(
        y_train - svr.predict(x_train), index=train.index[168:]
    )
    train_rows = []
    fitted_rows = []
    for name, errors in residuals.items():
        burn = (
            arima_fit.loglikelihood_burn
            if name.startswith("ARIMA")
            else sarima_fit.loglikelihood_burn
            if name == "SARIMA"
            else 0
        )
        errors = errors.iloc[burn:]
        label = next(c for c in forecasts if c.startswith(name))
        residuals[name] = errors
        sample = errors.iloc[selected] if name == "SVR (RBF)" else errors
        actual = train.loc[sample.index]
        predicted = (actual - sample).clip(lower=0)
        train_rows.append(
            {
                "Model": label,
                "N": len(sample),
                "Start": str(sample.index[0]),
                "End": str(sample.index[-1]),
                **calculate_metrics(actual, predicted),
            }
        )
        fitted_rows.append(
            pd.DataFrame({"Model": label, "Actual": actual, "Fitted": predicted})
        )
    scale, kernel = svr.regressor_.steps[0][1], svr.regressor_.steps[1][1]
    equations = {
        "Random Walk with Drift": f"y_t = y_(t-1) {drift:+.7g} + e_t",
        "ARIMA": _equation(arima_fit, arima_order[1]),
        "SARIMA": _equation(sarima_fit, 0),
        "SVR": f"yhat = {svr.transformer_.mean_[0]:.7g} + {svr.transformer_.scale_[0]:.7g} * ({kernel.intercept_[0]:.7g} + sum_i w_i exp(-{kernel._gamma:.7g} ||z-z_i||^2)), {len(kernel.support_)} support vectors",
    }
    coefficients = {
        "drift": drift,
        "ARIMA": arima_fit.params.to_dict(),
        "SARIMA": sarima_fit.params.to_dict(),
        "SVR": {
            "input_mean": scale.mean_.tolist(),
            "input_scale": scale.scale_.tolist(),
            "target_mean": float(svr.transformer_.mean_[0]),
            "target_scale": float(svr.transformer_.scale_[0]),
            "gamma": float(kernel._gamma),
            "bias": float(kernel.intercept_[0]),
            "vectors": kernel.support_vectors_.tolist(),
            "weights": kernel.dual_coef_[0].tolist(),
        },
    }
    parameters.append(
        {
            "Model": "SVR (RBF)",
            "order": "RBF; C=10; epsilon=0.1",
            "seasonal_order": "lags 1/24/168, rolling means and calendar features",
            "AIC": np.nan,
            "BIC": np.nan,
            "fit_observations": len(y_fit),
        }
    )

    forecasts["Actual"] = test
    metrics = (
        pd.DataFrame(
            [
                {
                    "Model": name,
                    **calculate_metrics(test.to_numpy(), forecasts[name].to_numpy()),
                }
                for name in forecasts.columns
                if name != "Actual"
            ]
        )
        .sort_values("RMSE")
        .reset_index(drop=True)
    )
    return {
        "revision_validation": validation,
        "revision_test": revision_test,
        "revision_validation_predictions": validation_predictions,
        "revision_test_predictions": revision_predictions,
        "train_metrics": pd.DataFrame(train_rows),
        "train_fitted": pd.concat(fitted_rows),
        "equations": equations,
        "coefficients": coefficients,
        "metrics": metrics,
        "forecasts": forecasts,
        "residuals": residuals,
        "parameters": pd.DataFrame(parameters),
        "arima_search": arima_candidates,
        "sarima_search": sarima_candidates,
        "seasonality": seasonal,
        "train_start": str(train.index.min()),
        "train_end": str(train.index.max()),
        "test_start": str(test.index.min()),
        "test_end": str(test.index.max()),
        "train_observations": len(train),
        "test_observations": len(test),
        "model_fit_observations": len(fit_sample),
        "model_fit_days": int(model_fit_days),
        "svr_fit_observations": len(y_fit),
    }
