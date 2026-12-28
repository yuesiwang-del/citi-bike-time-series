from pathlib import Path
import logging, zipfile, warnings
import requests, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
BASE='https://s3.amazonaws.com/tripdata'

def download_month(key, raw):
    raw.mkdir(parents=True, exist_ok=True); dest=raw/(key+'.zip')
    if dest.exists() and zipfile.is_zipfile(dest): return dest
    for url in (f'{BASE}/{key}-citibike-tripdata.csv.zip', f'{BASE}/{key}-citibike-tripdata.zip'):
        try:
            r=requests.get(url, timeout=(20,180))
            if r.status_code==200 and r.content[:2]==b'PK': dest.write_bytes(r.content); return dest
            logging.warning('Archive unavailable: %s (%s)', url, r.status_code)
        except requests.RequestException as e: logging.warning('%s: %s', key, e)
    return None

def read_month(path):
    chunks=[]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.lower().endswith('.csv'): continue
            with z.open(name) as f:
                cols=pd.read_csv(f,nrows=0).columns
                col=next((c for c in ('started_at','starttime','start_time') if c in cols),None)
                if col is None: continue
                f.seek(0)
                for part in pd.read_csv(f,usecols=[col],chunksize=300000):
                    t=pd.to_datetime(part[col],errors='coerce').dropna()
                    if len(t): chunks.append(t.dt.floor('h').rename('hour').to_frame())
    return pd.concat(chunks,ignore_index=True) if chunks else pd.DataFrame(columns=['hour'])

def load_hourly():
    raw=Path('data/raw'); cache=Path('data/processed/hourly_2024_2025.csv'); cache.parent.mkdir(parents=True,exist_ok=True)
    if cache.exists():
        d=pd.read_csv(cache,parse_dates=['hour']).set_index('hour'); return d['trips'].asfreq('h').fillna(0)
    frames=[]; missing=[]
    for p in pd.period_range('2024-01','2025-12',freq='M'):
        key=p.strftime('%Y%m'); z=download_month(key,raw)
        if z is None: missing.append(key); continue
        try:
            d=read_month(z)
            if d.empty: missing.append(key)
            else: frames.append(d)
        except Exception as e: logging.exception('Failed to parse %s: %s',key,e); missing.append(key)
    if missing: raise RuntimeError('Missing or unreadable official monthly archives: '+', '.join(missing))
    if not frames: raise RuntimeError('No official trip records found')
    starts=pd.concat(frames,ignore_index=True)['hour']; counts=starts.value_counts().sort_index()
    idx=pd.date_range('2024-01-01 00:00:00','2025-12-31 23:00:00',freq='h')
    s=counts.reindex(idx,fill_value=0).astype(float).rename('trips'); s.index.name='hour'
    s.rename_axis('hour').reset_index().to_csv(cache,index=False); return s

def save_plot(data,path,title,kind='line',ylabel='Trip starts'):
    fig,ax=plt.subplots(figsize=(13,4)); data.plot(ax=ax,kind=kind,lw=.8)
    ax.set(title=title,ylabel=ylabel); fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)

def make_eda(s,out):
    out.mkdir(parents=True,exist_ok=True); paths={}
    plots=[('daily',s.resample('D').sum(),'Daily trip starts','line'),('hour_profile',s.groupby(s.index.hour).mean(),'Average demand by hour of day','bar'),('weekday_profile',s.groupby(s.index.dayofweek).mean(),'Average demand by weekday (0=Monday)','bar'),('month_profile',s.groupby(s.index.month).mean(),'Average demand by month','bar'),('hour_week_profile',s.groupby(s.index.dayofweek*24+s.index.hour).mean(),'Average demand by hour of week','line')]
    for n,d,t,k in plots:
        p=out/(n+'.png'); save_plot(d,p,t,k,'Mean trips' if 'profile' in n else 'Trips/day'); paths[n]=p
    sample=s.tail(min(len(s),2160))
    for n,fn,lags,kw in [('acf',plot_acf,200,{}),('pacf',plot_pacf,72,{'method':'ywm'})]:
        fig,ax=plt.subplots(figsize=(13,4)); fn(sample,lags=min(lags,len(sample)//2-1),ax=ax,**kw); ax.set_title(n.upper()+' of hourly trip starts; inspect lag 24 and 168'); fig.tight_layout(); p=out/(n+'.png'); fig.savefig(p,dpi=150); plt.close(fig); paths[n]=p
    return paths

def slot_ids(index): return index.dayofweek.to_numpy()*24+index.hour.to_numpy()
def metric(a,p):
    a=np.asarray(a,dtype=float); p=np.asarray(p,dtype=float); den=np.abs(a)+np.abs(p)
    return {'RMSE':float(np.sqrt(mean_squared_error(a,p))),'MAE':float(mean_absolute_error(a,p)),'sMAPE (%)':float(np.mean(np.where(den==0,0,200*np.abs(a-p)/den)))}

def fit_models(s):
    test=s.iloc[-336:]; train=s.iloc[-2496:-336]
    if len(train)<1000: raise ValueError('Insufficient data for chronological model comparison')
    # Estimate a 168-hour weekday/hour profile from training data only.
    frame=pd.DataFrame({'y':train.to_numpy(),'slot':slot_ids(train.index)})
    profile=frame.groupby('slot').y.mean().reindex(range(168)).interpolate().ffill().bfill()
    train_adj=pd.Series(train.to_numpy()-profile.iloc[slot_ids(train.index)].to_numpy(),index=train.index)
    seasonal=profile.iloc[slot_ids(test.index)].to_numpy()
    orders={'AR(1)':(1,0,0),'MA(1)':(0,0,1),'ARMA(1,1)':(1,0,1)}
    rows=[]; forecasts=pd.DataFrame(index=test.index)
    for name,order in orders.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); model=ARIMA(train_adj,order=order,trend='c',enforce_stationarity=False,enforce_invertibility=False).fit()
            pred=np.maximum(0,np.asarray(model.forecast(len(test)))+seasonal); forecasts[name]=pred
            rows.append({'Model':name,**metric(test.to_numpy(),pred),'AIC':float(model.aic),'BIC':float(model.bic)})
        except Exception as e: rows.append({'Model':name,'Error':str(e)})
    if forecasts.empty: raise RuntimeError('All model estimations failed')
    forecasts['Actual']=test; return pd.DataFrame(rows),forecasts

def main():
    out=Path('outputs'); figs=out/'figures'; figs.mkdir(parents=True,exist_ok=True)
    s=load_hourly(); logging.info('Loaded %s hourly observations from %s to %s',len(s),s.index.min(),s.index.max())
    paths=make_eda(s,figs); scores,pred=fit_models(s)
    scores.to_csv(out/'model_comparison.csv',index=False); pred.to_csv(out/'test_predictions.csv',index_label='hour')
    fig,ax=plt.subplots(figsize=(14,5)); pred['Actual'].plot(ax=ax,color='black',lw=1.5,label='Actual')
    for col in pred.columns.drop('Actual'): pred[col].plot(ax=ax,lw=1,label=col)
    ax.set(title='14-day hourly demand forecast comparison',ylabel='Trip starts'); ax.legend(); fig.tight_layout(); fc=figs/'forecast_comparison.png'; fig.savefig(fc,dpi=150); plt.close(fig)
    lines=['# Citi Bike hourly demand — generated results','',f'- Observations: {len(s):,}',f'- Period: {s.index.min()} to {s.index.max()}','- Test set: final 336 hours (14 days)','','## Model comparison','',scores.to_markdown(index=False),'','Lag 24 means one day apart; lag 168 means one week apart. The 168-slot hour-of-week profile is estimated from training data only and restored to each model forecast. All models use the same test timestamps.']
    for name,path in paths.items(): lines += ['',f'![{name}](figures/{path.name})']
    lines += ['', '![Forecast comparison](figures/forecast_comparison.png)']; (out/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    logging.info('Finished. Results are in outputs/.')
if __name__=='__main__': main()
