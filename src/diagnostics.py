from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

def diagnose_residuals(residual_map:dict,output_dir:str|Path):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); rows=[]; figs={}
    for name,raw in residual_map.items():
        r=pd.Series(raw).replace([np.inf,-np.inf],np.nan).dropna().astype(float)
        if len(r)<30: continue
        lags=sorted(set([min(24,len(r)//2-1),min(168,len(r)//2-1)]))
        lb=acorr_ljungbox(r,lags=lags,return_df=True)
        rows.append({"Model":name,"Residual mean":float(r.mean()),"Residual SD":float(r.std()),
                     "Ljung-Box p (24)":float(lb.lb_pvalue.iloc[0]),
                     "Ljung-Box p (max lag)":float(lb.lb_pvalue.iloc[-1]),
                     "Remaining autocorrelation (p<0.05)":bool((lb.lb_pvalue<.05).any())})
        z=(r-r.mean())/(r.std() or 1)
        fig,axes=plt.subplots(2,1,figsize=(14,7)); axes[0].plot(z.to_numpy(),lw=.5)
        axes[0].axhline(0,color="black"); axes[0].axhline(2,color="red",ls="--"); axes[0].axhline(-2,color="red",ls="--")
        axes[0].set(title=f"{name}: standardized residuals",ylabel="Standardized residual")
        plot_acf(z.tail(min(len(z),24*30)),lags=min(72,len(z)//2-1),ax=axes[1],fft=True); axes[1].set_title("Residual ACF")
        fig.tight_layout(); safe="".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")
        path=out/f"{safe}_residuals.png"; fig.savefig(path,dpi=160); plt.close(fig); figs[safe]=path
    table=pd.DataFrame(rows)
    if not table.empty:
        fig,ax=plt.subplots(figsize=(10,4)); table.set_index("Model")[["Ljung-Box p (24)","Ljung-Box p (max lag)"]].plot(kind="bar",ax=ax)
        ax.axhline(.05,color="red",ls="--"); ax.set(title="Ljung-Box test p-values",ylabel="p-value")
        fig.tight_layout(); path=out/"ljung_box_pvalues.png"; fig.savefig(path,dpi=160); plt.close(fig); figs["ljung_box"]=path
    return table,figs
