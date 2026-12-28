import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf,plot_pacf
def create_figures(s,out):
 out.mkdir(parents=True,exist_ok=True); paths={}
 items=[('hourly_series',s.tail(720),'Hourly trip starts — latest 30 days','line'),('daily_series',s.resample('D').sum(),'Daily trip starts','line'),('hour_profile',s.groupby(s.index.hour).mean(),'Average demand by hour of day','bar'),('weekday_profile',s.groupby(s.index.dayofweek).mean(),'Average demand by weekday','bar'),('monthly_profile',s.groupby(s.index.month).mean(),'Average demand by month','bar'),('hour_of_week',s.groupby(s.index.dayofweek*24+s.index.hour).mean(),'Average demand by hour of week','line')]
 for name,data,title,kind in items:
  fig,ax=plt.subplots(figsize=(13,4)); data.plot(ax=ax,kind=kind,lw=.8); ax.set(title=title,ylabel='Mean trips' if 'profile' in name or name=='hour_of_week' else 'Trip starts'); fig.tight_layout(); paths[name]=out/f'{name}.png'; fig.savefig(paths[name],dpi=150); plt.close(fig)
 sample=s.tail(min(len(s),2160))
 for name,func,lags,kw in [('acf',plot_acf,200,{}),('pacf',plot_pacf,72,{'method':'ywm'})]:
  fig,ax=plt.subplots(figsize=(13,4)); func(sample,lags=min(lags,len(sample)//2-1),ax=ax,**kw); ax.set_title(f'{name.upper()} — inspect lags 24 and 168'); fig.tight_layout(); paths[name]=out/f'{name}.png'; fig.savefig(paths[name],dpi=150); plt.close(fig)
 return paths
