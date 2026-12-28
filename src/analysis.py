from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def create_exploratory_figures(series: pd.Series, output_dir: str | Path) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(14, 4))
    series.plot(ax=ax, linewidth=0.55)
    ax.set(title="Hourly Citi Bike trip starts", xlabel="Local clock time", ylabel="Trip starts per hour")
    figures["hourly_series"] = _save(fig, out / "hourly_series.png")

    daily = series.resample("D").sum()
    fig, ax = plt.subplots(figsize=(14, 4))
    daily.plot(ax=ax, linewidth=0.8)
    ax.set(title="Daily Citi Bike trip starts", xlabel="Date", ylabel="Trip starts per day")
    figures["daily_series"] = _save(fig, out / "daily_series.png")

    profiles = [
        ("hour_of_day", series.groupby(series.index.hour).mean(), "Average trip starts by hour of day", "Hour"),
        ("day_of_week", series.groupby(series.index.dayofweek).mean(), "Average trip starts by day of week (Monday=0)", "Weekday"),
        ("month_of_year", series.groupby(series.index.month).mean(), "Average hourly trip starts by calendar month", "Month"),
        ("hour_of_week", series.groupby(series.index.dayofweek * 24 + series.index.hour).mean(),
         "Average trip starts by hour of week (0–167)", "Weekday × hour"),
    ]
    for name, values, title, xlabel in profiles:
        fig, ax = plt.subplots(figsize=(12, 4))
        values.plot(ax=ax, kind="bar" if name != "hour_of_week" else "line", linewidth=0.9)
        ax.set(title=title, xlabel=xlabel, ylabel="Mean trip starts per hour")
        figures[name] = _save(fig, out / f"{name}.png")

    # Use a representative recent training segment for readable ACF/PACF figures.
    sample = series.tail(min(len(series), 24 * 90)).astype(float)
    fig, ax = plt.subplots(figsize=(14, 4))
    plot_acf(sample, lags=min(24 * 8, len(sample) // 2 - 1), ax=ax, fft=True)
    ax.axvline(24, linestyle="--", linewidth=1, label="24 hours")
    ax.legend()
    ax.set_title("Autocorrelation function (ACF)")
    figures["acf"] = _save(fig, out / "acf.png")

    fig, ax = plt.subplots(figsize=(14, 4))
    plot_pacf(sample, lags=min(72, len(sample) // 2 - 1), ax=ax, method="ywm")
    ax.set_title("Partial autocorrelation function (PACF)")
    figures["pacf"] = _save(fig, out / "pacf.png")

    # Annual pattern is presented through monthly profiles; weekly decomposition is
    # included only when there are enough observations.
    if len(series) >= 24 * 14:
        decomp_sample = series.tail(min(len(series), 24 * 180)).astype(float)
        decomp = seasonal_decompose(decomp_sample, model="additive", period=168, extrapolate_trend="freq")
        fig = decomp.plot()
        fig.set_size_inches(14, 8)
        figures["weekly_decomposition"] = _save(fig, out / "weekly_decomposition.png")

    return figures


def choose_seasonal_period(series: pd.Series) -> tuple[int, dict[str, float]]:
    """Choose 24 or 168 hours using training-only ACF at the two candidate lags."""
    from statsmodels.tsa.stattools import acf

    sample = series.astype(float).tail(min(len(series), 24 * 180))
    values = acf(sample.diff().dropna(), nlags=168, fft=True, missing="drop")
    scores = {"acf_lag_24": float(values[24]), "acf_lag_168": float(values[168])}
    selected = 24 if abs(scores["acf_lag_24"]) >= abs(scores["acf_lag_168"]) else 168
    return selected, scores
