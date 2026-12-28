import io, zipfile, warnings
from pathlib import Path
import requests, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error
warnings.filterwarnings("ignore")
START, END = "2024-01", "2025-12"
OUT = Path("reports/results"); OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://s3.amazonaws.com/tripdata/"

def get_month(p):
    url=f"{BASE}{p.strftime('%Y%m')}-citibike-tripdata.zip"
    print("Downloading",url,flush=True)
    r=requests.get(url,timeout=240); r.raise_for_status()
    parts=[]
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in [n for n in z.namelist() if n.lower().endswith(".csv")]:
            with z.open(name) as f:
                cols=pd.read_csv(f,nrows=0).columns
                col=next((c for c in cols if c.lower().strip() in ("started_at","starttime","start_time")),None)
                if col is None: raise ValueError(f"No start timestamp in {name}")
                f.seek(0)
                for chunk in pd.read_csv(f,usecols=[col],chunksize=250_000):
                    dt=pd.to_datetime(chunk[col],errors="coerce",utc=True).dt.tz_convert(None).dropna().dt.floor("h")
                    if len(dt): parts.append(dt.value_counts())
    if not parts: raise RuntimeError(f"No trip records in {p}")
    return pd.concat(parts).groupby(level=0).sum()

def feature_frame(s):
    x=pd.DataFrame(index=s.index)
    for lag in [1,2,3,24,48,168]: x[f"lag{lag}"]=s.shift(lag)
    h,d,m=s.index.hour,s.index.dayofweek,s.index.month
    x["hs"],x["hc"]=np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24)
    x["ds"],x["dc"]=np.sin(2*np.pi*d/7),np.cos(2*np.pi*d/7)
    x["ms"],x["mc"]=np.sin(2*np.pi*m/12),np.cos(2*np.pi*m/12)
    return x

def score(a,b):
    e=np.asarray(a)-np.asarray(b); den=np.abs(a)+np.abs(b)
    return {"MAE":mean_absolute_error(a,b),"RMSE":np.sqrt(mean_squared_error(a,b)),
            "sMAPE_percent":np.mean(np.where(den==0,0,2*np.abs(e)/den))*100}

def main():
    counts=[]
    for p in pd.period_range(START,END,freq="M"): counts.append(get_month(p))
    obs=pd.concat(counts).groupby(level=0).sum().sort_index()
    idx=pd.date_range(START+"-01",pd.Period(END).end_time.floor("h"),freq="h")
    y=obs.reindex(idx,fill_value=0).astype(float); y.index.name="hour"; y.name="trip_starts"
    y.to_csv(OUT/"hourly_trip_starts.csv")
    if len(y)<5000: raise RuntimeError("Fewer than 5,000 hourly slots.")
    print("Hourly slots:",len(y),"zero hours:",int((y==0).sum()),flush=True)

    y.resample("D").sum().plot(figsize=(14,4),title="Daily Citi Bike trip starts")
    plt.ylabel("Trips/day"); plt.tight_layout(); plt.savefig(OUT/"daily_demand.png",dpi=140); plt.close()
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    y.groupby(y.index.hour).mean().plot(kind="bar",ax=ax[0],title="Mean by hour")
    y.groupby(y.index.dayofweek).mean().plot(kind="bar",ax=ax[1],title="Mean by weekday")
    y.groupby(y.index.month).mean().plot(kind="bar",ax=ax[2],title="Mean by month")
    plt.tight_layout(); plt.savefig(OUT/"demand_profiles.png",dpi=140); plt.close()
    fig,ax=plt.subplots(figsize=(12,4)); plot_acf(y.iloc[-24*45:],lags=24*14,ax=ax,zero=False)
    ax.set_title("ACF: latest 45 days"); plt.tight_layout(); plt.savefig(OUT/"acf.png",dpi=140); plt.close()

    cut=int(len(y)*.8); train,test=y.iloc[:cut],y.iloc[cut:]; n=len(test)
    forecasts={}
    drift=train.diff().dropna().mean()
    forecasts["Random Walk with Drift"]=np.maximum(0,train.iloc[-1]+drift*np.arange(1,n+1))
    ar=ARIMA(train,order=(2,0,1),trend="c").fit()
    forecasts["ARIMA(2,0,1)"]=np.maximum(0,np.asarray(ar.forecast(n)))
    sea=SARIMAX(train,order=(1,0,0),seasonal_order=(1,0,0,24),trend="c",
                enforce_stationarity=False,enforce_invertibility=False).fit(disp=False,maxiter=60)
    forecasts["SARIMA(1,0,0)x(1,0,0,24)"]=np.maximum(0,np.asarray(sea.forecast(n)))

    X=feature_frame(y); mask=X.index.isin(train.index)&X.notna().all(axis=1)
    svr=Pipeline([("scale",StandardScaler()),("svr",SVR(kernel="rbf",C=10,epsilon=.1))])
    svr.fit(X.loc[mask],y.loc[X.index[mask]])
    hist=list(train.values.astype(float)); pred=[]
    for ts in test.index:
        row=[hist[-1],hist[-2],hist[-3],hist[-24],hist[-48],hist[-168],
             np.sin(2*np.pi*ts.hour/24),np.cos(2*np.pi*ts.hour/24),
             np.sin(2*np.pi*ts.dayofweek/7),np.cos(2*np.pi*ts.dayofweek/7),
             np.sin(2*np.pi*ts.month/12),np.cos(2*np.pi*ts.month/12)]
        v=max(0.,float(svr.predict(np.asarray(row).reshape(1,-1))[0])); pred.append(v); hist.append(v)
    forecasts["SVR"]=np.asarray(pred)
    forecasts["Weekly Seasonal Naive"]=np.maximum(0,y.iloc[cut-168:cut-168+n].values)
    pred_df=pd.DataFrame(forecasts,index=test.index); pred_df.insert(0,"actual",test.values)
    pred_df.to_csv(OUT/"test_predictions.csv")
    result=pd.DataFrame([{"Model":k,**score(test.values,v)} for k,v in forecasts.items()]).sort_values("RMSE")
    result.to_csv(OUT/"model_metrics.csv",index=False)
    fig,ax=plt.subplots(figsize=(15,5)); test.iloc[:168].plot(ax=ax,color="black",lw=2,label="Actual")
    for k in forecasts: pred_df[k].iloc[:168].plot(ax=ax,lw=1,label=k)
    ax.set_title("Forecast comparison: first test week"); ax.set_ylabel("Trip starts/hour"); ax.legend(ncol=2)
    plt.tight_layout(); plt.savefig(OUT/"forecast_comparison.png",dpi=140); plt.close()
    report=f"""# Automated results

- Study period: {y.index.min()} to {y.index.max()}
- Hourly slots: {len(y):,}
- Zero-count hours: {(y==0).sum():,}
- Training rows: {len(train):,}
- Test rows: {len(test):,}

## Test-set comparison

{result.to_markdown(index=False,floatfmt=".3f")}

Best model by RMSE in this run: **{result.iloc[0]['Model']}**.

These are empirical results for this chronological split, not a guarantee of future performance. This first version is univariate and does not include weather, holidays, station changes or service disruptions.
"""
    (OUT/"RESULTS.md").write_text(report,encoding="utf-8")
    print(result.to_string(index=False),flush=True)

if __name__=="__main__": main()
