"""Controlled period comparison with a common conditional Gaussian likelihood."""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import lfilter
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.evaluation import calculate_metrics

LABELS = {0: "ARIMA", 24: "SARIMA-24", 168: "SARIMA-168"}
BURN = 169


def innovations(y, params, period):
    """(1-phi B)(1-Phi B^s)(y-mu) = (1+theta B)e, zero initial errors."""
    mean, phi, theta = params[:3]
    z = y - mean
    x = z.copy()
    if period:
        x[period:] -= params[3] * z[:-period]
    ar = x.copy()
    ar[1:] -= phi * x[:-1]
    return lfilter([1.0], [1.0, theta], ar)


def compare_window(fit, future):
    if len(fit) <= BURN or fit.index[-1] + pd.Timedelta(hours=1) != future.index[0]:
        raise ValueError(
            "Need contiguous fit and forecast windows with 169 warm-up hours"
        )
    y = fit.to_numpy(dtype=float)
    scale = max(y.std(), 1.0)
    predictions = future.rename("Actual").to_frame()
    rows = []
    for period, label in LABELS.items():
        initial = [y.mean() / scale, 0.5, 0.1] + ([0.5] if period else [])
        upper = [np.inf] + [0.999] * (len(initial) - 1)
        result = least_squares(
            lambda p: innovations(y / scale, p, period)[BURN:],
            initial,
            bounds=(-np.array(upper), upper),
        )
        if not result.success:
            raise RuntimeError(f"{label}: {result.message}")
        params = result.x.copy()
        params[0] *= scale
        residual = innovations(y, params, period)[BURN:]
        n = len(residual)
        variance = np.mean(residual**2)
        if variance <= 0:
            raise ValueError("Degenerate residual variance")
        aic = n * (1 + np.log(2 * np.pi * variance)) + 2 * (len(params) + 1)
        lb = acorr_ljungbox(
            residual, lags=[24, 168], model_df=2 + int(bool(period)), return_df=True
        )
        # Invert the causal innovation filter to obtain each pre-update prediction.
        values = np.r_[y, future.to_numpy(dtype=float)]
        pred = np.maximum(0, (values - innovations(values, params, period))[len(y) :])
        predictions[label] = pred
        rows.append(
            {
                "Model": label,
                "Period": period,
                "AIC": aic,
                **calculate_metrics(future.to_numpy(), pred),
                "LB24": lb.lb_pvalue.loc[24],
                "LB168": lb.lb_pvalue.loc[168],
                "FitStart": str(fit.index[0]),
                "FitEnd": str(fit.index[-1]),
                "LikelihoodN": n,
                "Start": str(future.index[0]),
                "End": str(future.index[-1]),
                "N": len(future),
                "mu": params[0],
                "phi": params[1],
                "theta": params[2],
                "Phi": params[3] if period else 0.0,
                "sigma2": variance,
            }
        )
    return pd.DataFrame(rows), predictions


def select_period(train, fit_hours=4320):
    size = min(28 * 24, len(train) // 4)
    validation = train.iloc[-size:]
    fit = train.iloc[:-size].tail(fit_hours)
    if len(fit) <= BURN + 168:
        raise ValueError("Need at least 338 fit hours before validation")
    table, predictions = compare_window(fit, validation)
    choice = table.loc[table.Period > 0].sort_values(["RMSE", "MAE", "Period"]).iloc[0]
    return int(choice.Period), table, predictions


def plot_comparison(validation, test, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, metric in zip(axes, ["RMSE", "MAE"]):
        data = pd.DataFrame(
            {
                key: frame.set_index("Model")[metric]
                for key, frame in [("Training validation", validation), ("Test", test)]
            }
        )
        data.plot.bar(ax=ax, color=["#206883", "#e19a41"], rot=0)
        ax.set(
            xlabel="",
            ylabel="Ride starts per hour",
            title=metric + " (lower is better)",
        )
        ax.set_ylim(0, data.max().max() * 1.35)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.1f", padding=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def export_revision(results, out):
    for stage in ("validation", "test"):
        key = "revision_" + stage
        results[key].to_csv(out / (key + ".csv"), index=False)
        results[key + "_predictions"].to_csv(
            out / (key + "_predictions.csv"), index_label="hour"
        )
    path = out / "figures" / "period_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plot_comparison(results["revision_validation"], results["revision_test"], path)
    return path
