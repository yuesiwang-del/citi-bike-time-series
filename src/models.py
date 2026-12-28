from __future__ import annotations
import warnings, ast
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.evaluation import calculate_metrics
from src.seasonality import analyse_seasonality

def _features(history,t):
    l1=float(history[-1]); l24=float(history[-24]) if len(history)>=24 else l1
    l168=float(history[-168]) if len(history)>=168 else l1
    h,d,m=t.hour,t.dayofweek,t.month
    return [l1,l24,l168,float(np.mean(history[-24:])),float(np.mean(history[-168:])),
      np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),np.sin(2*np.pi*d/7),np.cos(2*np.pi*d/7),
      np.sin(2*np.pi*m/12),np.cos(2*np.pi*m/12)]

def _supervised(s):
    v=s.to_numpy(float); x=[]; y=[]
    for i in range(168,len(v)): x.append(_features(v[:i],s.index[i])); y.append(v[i])
    return np.asarray(x),np.asarray(y)

def _arima_search(train):
    sample=train.tail(min(len(train),24*120)); rows=[]
    for order in [(1,0,0),(2,0,0),(1,0,1),(2,0,1),(1,1,1),(2,1,1)]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f=ARIMA(sample,order=order,trend="c" if order[1]==0 else "t").fit()
            rows.append({"order":str(order),"AIC":float(f.aic),"BIC":float(f.bic)})
        except Exception as e: rows.append({"order":str(order),"AIC":np.inf,"BIC":np.inf,"error":str(e)})
    tab=pd.DataFrame(rows).sort_values("AIC")
    if tab.empty or not np.isfinite(tab.iloc[0].AIC): raise RuntimeError("ARIMA candidate search failed.")
    return ast.literal_eval(tab.iloc[0]["order"]),tab

def _sarima_search(train,period):
    sample=train.tail(min(len(train),24*60)); rows=[]
    candidates=[((1,0,0),(1,0,0,period)),((1,0,1),(1,0,0,period)),((1,0,1),(0,0,1,period))]
    for order,seasonal in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f=SARIMAX(sample,order=order,seasonal_order=seasonal,trend="c",
                    enforce_stationarity=False,enforce_invertibility=False).fit(disp=False,maxiter=60)
            rows.append({"order":str(order),"seasonal_order":str(seasonal),"AIC":float(f.aic),"BIC":float(f.bic)})
        except Exception as e: rows.append({"order":str(order),"seasonal_order":str(seasonal),"AIC":np.inf,"BIC":np.inf,"error":str(e)})
    tab=pd.DataFrame(rows).sort_values("AIC")
    if tab.empty or not np.isfinite(tab.iloc[0].AIC): raise RuntimeError("SARIMA candidate search failed.")
    b=tab.iloc[0]
    return (ast.literal_eval(b["order"]),ast.literal_eval(b["seasonal_order"])),tab

def _rolling_forecast(fitted, test):
    """One-step rolling-origin forecast; append each newly observed test value."""
    state=fitted
    predictions=[]
    for timestamp, observed in test.items():
        forecast=float(np.asarray(state.forecast(steps=1))[0])
        predictions.append(max(0.0,forecast))
        state=state.append(pd.Series([float(observed)],index=pd.DatetimeIndex([timestamp])),refit=False)
    return np.asarray(predictions)

def fit_and_compare(series,test_fraction=.2,figure_dir="outputs/full/figures/model_selection"):
    split=int(len(series)*(1-test_fraction)); train=series.iloc[:split].astype(float); test=series.iloc[split:].astype(float)
    if len(train)<24*30 or len(test)<24: raise ValueError("Need at least 30 training days and 24 test hours.")
    seasonal,_=analyse_seasonality(train,figure_dir); period=seasonal["selected_period"]
    forecasts=pd.DataFrame(index=test.index); residuals={}; params=[]
    drift=float(train.diff().dropna().mean())
    forecasts["Random Walk with Drift"]=np.maximum(0,np.r_[train.iloc[-1],test.to_numpy()[:-1]]+drift)
    ao,atab=_arima_search(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); af=ARIMA(train,order=ao,trend="c" if ao[1]==0 else "t").fit()
    ap=_rolling_forecast(af,test)
    forecasts[f"ARIMA{ao}"]=ap; residuals[f"ARIMA{ao}"]=pd.Series(af.resid)
    params.append({"Model":"ARIMA","order":str(ao),"seasonal_order":"None","AIC":af.aic,"BIC":af.bic})
    (so,ss),stab=_sarima_search(train,period)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf=SARIMAX(train,order=so,seasonal_order=ss,trend="c",enforce_stationarity=False,enforce_invertibility=False).fit(disp=False,maxiter=100)
    sp=_rolling_forecast(sf,test)
    forecasts[f"SARIMA{so}{ss}"]=sp; residuals["SARIMA"]=pd.Series(sf.resid)
    params.append({"Model":"SARIMA","order":str(so),"seasonal_order":str(ss),"AIC":sf.aic,"BIC":sf.bic})
    x,y=_supervised(train); cap=6000
    if len(y)>cap:
        ix=np.linspace(0,len(y)-1,cap,dtype=int); xfit,yfit=x[ix],y[ix]
    else: xfit,yfit=x,y
    svr=make_pipeline(StandardScaler(),SVR(kernel="rbf",C=10,epsilon=.1,cache_size=2000,tol=1e-3))
    svr.fit(xfit,yfit); hist=train.to_numpy(float); pred=[]
    for t,obs in test.items():
        pred.append(max(0,float(svr.predict(np.asarray(_features(hist,t)).reshape(1,-1))[0])))
        hist=np.append(hist,float(obs))
    forecasts["SVR (RBF)"]=pred; residuals["SVR (RBF)"]=pd.Series(yfit-svr.predict(xfit))
    params.append({"Model":"SVR (RBF)","order":"RBF, C=10, epsilon=0.1","seasonal_order":"lag/calendar features","AIC":np.nan,"BIC":np.nan})
    forecasts["Actual"]=test
    metrics=pd.DataFrame([{"Model":c,**calculate_metrics(test,forecasts[c])} for c in forecasts if c!="Actual"]).sort_values("RMSE").reset_index(drop=True)
    return {"metrics":metrics,"forecasts":forecasts,"residuals":residuals,"parameters":pd.DataFrame(params),
      "arima_search":atab,"sarima_search":stab,"seasonality":seasonal,
      "train_start":str(train.index.min()),"train_end":str(train.index.max()),
      "test_start":str(test.index.min()),"test_end":str(test.index.max()),
      "train_observations":len(train),"test_observations":len(test)}
