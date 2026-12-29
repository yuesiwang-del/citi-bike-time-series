from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox


def diagnose_residuals(residual_map: dict, output_dir: str | Path):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    figures = {}
    for name, raw in residual_map.items():
        residuals = (
            pd.Series(raw).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
        )
        if len(residuals) < 30:
            continue
        raw_mean = float(residuals.mean())
        residuals = residuals - raw_mean
        test_lags = [lag for lag in (24, 168) if lag < len(residuals)]
        lb = (
            acorr_ljungbox(residuals, lags=test_lags, return_df=True)
            if test_lags
            else pd.DataFrame()
        )
        p24 = float(lb.loc[24, "lb_pvalue"]) if 24 in lb.index else np.nan
        p168 = float(lb.loc[168, "lb_pvalue"]) if 168 in lb.index else np.nan
        rows.append(
            {
                "Model": name,
                "Mean": raw_mean,
                "Residual SD": float(residuals.std()),
                "Ljung-Box p (lag 24)": p24,
                "Ljung-Box p (lag 168)": p168,
                "Autocorrelation detected (p<0.05)": bool(
                    (np.isfinite([p24, p168]) & (np.asarray([p24, p168]) < 0.05)).any()
                ),
                "Residual observations": int(len(residuals)),
            }
        )
        sd = float(residuals.std())
        standardized = residuals / (sd if sd > 0 else 1.0)
        fig, axes = plt.subplots(2, 1, figsize=(14, 7))
        axes[0].plot(standardized.to_numpy(), linewidth=0.5)
        axes[0].axhline(0, color="black", linewidth=0.8)
        axes[0].axhline(2, color="red", linestyle="--", linewidth=0.8)
        axes[0].axhline(-2, color="red", linestyle="--", linewidth=0.8)
        axes[0].set(
            title=f"{name}: standardised residuals", ylabel="Standardised residual"
        )
        acf_lags = min(72, len(standardized) // 2 - 1)
        plot_acf(
            standardized.tail(min(len(standardized), 24 * 30)),
            lags=acf_lags,
            ax=axes[1],
            fft=True,
        )
        axes[1].set_title("Residual ACF")
        fig.tight_layout()
        safe = "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")
        path = out / f"{safe}_residuals.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        figures[safe] = path
    table = pd.DataFrame(rows)
    if not table.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        table.set_index("Model")[
            ["Ljung-Box p (lag 24)", "Ljung-Box p (lag 168)"]
        ].plot(kind="bar", ax=ax)
        ax.axhline(0.05, color="red", linestyle="--")
        ax.set(title="Ljung-Box test p-values", ylabel="p-value")
        fig.tight_layout()
        path = out / "ljung_box_pvalues.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        figures["ljung_box"] = path
    return table, figures
