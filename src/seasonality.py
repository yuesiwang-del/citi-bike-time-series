from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.seasonal import seasonal_decompose

def analyse_seasonality(series: pd.Series, output_dir: str|Path):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); figures={}
    profiles=[
      ("daily_profile",series.groupby(series.index.hour).mean(),"Mean hourly demand by hour of day","Hour"),
      ("weekday_profile",series.groupby(series.index.dayofweek).mean(),"Mean hourly demand by weekday","Weekday (Mon=0)"),
      ("weekly_profile",series.groupby(series.index.dayofweek*24+series.index.hour).mean(),"Mean demand by hour of week","Hour of week"),
      ("annual_month_profile",series.groupby(series.index.month).mean(),"Mean hourly demand by calendar month","Month")]
    for name,data,title,xlabel in profiles:
        fig,ax=plt.subplots(figsize=(13,4)); data.plot(ax=ax,marker="o")
        ax.set(title=title,xlabel=xlabel,ylabel="Mean trip starts per hour")
        fig.tight_layout(); path=out/f"{name}.png"; fig.savefig(path,dpi=160); plt.close(fig); figures[name]=path
    diff=series.astype(float).diff().dropna().tail(min(len(series)-1,24*180))
    vals=acf(diff,nlags=168,fft=True,missing="drop")
    scores={"acf_lag_24":float(vals[24]),"acf_lag_168":float(vals[168])}
    period=24 if abs(scores["acf_lag_24"])>=abs(scores["acf_lag_168"]) else 168
    fig,ax=plt.subplots(figsize=(13,4)); plot_acf(diff.tail(min(len(diff),24*90)),lags=min(168,len(diff)//2-1),ax=ax,fft=True)
    ax.axvline(24,ls="--",label="24 hours"); ax.axvline(168,ls=":",label="168 hours")
    ax.set_title("ACF of first-differenced hourly demand"); ax.legend()
    fig.tight_layout(); path=out/"differenced_acf_seasonal_lags.png"; fig.savefig(path,dpi=160); plt.close(fig); figures["differenced_acf"]=path
    if len(series)>=24*21:
        dec=seasonal_decompose(series.astype(float).tail(min(len(series),24*120)),model="additive",period=period,extrapolate_trend=period-1)
        fig=dec.plot(); fig.set_size_inches(14,8); fig.tight_layout()
        path=out/"seasonal_decomposition.png"; fig.savefig(path,dpi=160); plt.close(fig); figures["decomposition"]=path
    return {"selected_period":period,"selected_period_label":"daily (24 hours)" if period==24 else "weekly (168 hours)",
            **scores,"selection_basis":"larger absolute first-difference ACF at lag 24 or 168"},figures
