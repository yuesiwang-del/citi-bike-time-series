from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def calculate_metrics(actual,predicted):
    a=np.asarray(actual,dtype=float); p=np.asarray(predicted,dtype=float); e=a-p
    den=np.abs(a)+np.abs(p)
    smape=np.mean(np.divide(200*np.abs(e),den,out=np.zeros_like(den),where=den!=0))
    return {"RMSE":float(np.sqrt(np.mean(e**2))),"MAE":float(np.mean(np.abs(e))),"sMAPE (%)":float(smape)}

def create_forecast_figures(forecasts:pd.DataFrame,output_dir:str|Path):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); figs={}
    models=[c for c in forecasts.columns if c!="Actual"]
    for label,data in [("full",forecasts),("first_week",forecasts.head(168))]:
        fig,ax=plt.subplots(figsize=(15,5)); data.Actual.plot(ax=ax,color="black",lw=1.4,label="Actual")
        for m in models: data[m].plot(ax=ax,lw=.8,label=m)
        ax.set(title=f"Actual vs model forecasts: {label}",ylabel="Ride starts"); ax.legend(ncol=2)
        fig.tight_layout(); path=out/f"forecast_{label}.png"; fig.savefig(path,dpi=160); plt.close(fig); figs[label]=path
    metric=pd.DataFrame([{"Model":m,**calculate_metrics(forecasts.Actual,forecasts[m])} for m in models]).sort_values("RMSE")
    fig,ax=plt.subplots(figsize=(10,5)); metric.set_index("Model")[["RMSE","MAE"]].plot(kind="bar",ax=ax)
    ax.set(title="Forecast error comparison",ylabel="Error (ride starts)"); ax.tick_params(axis="x",rotation=20)
    fig.tight_layout(); path=out/"forecast_error_comparison.png"; fig.savefig(path,dpi=160); plt.close(fig); figs["errors"]=path
    return figs
