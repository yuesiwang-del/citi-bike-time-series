from pathlib import Path
import logging,zipfile
import pandas as pd
import requests
LOG=logging.getLogger(__name__)
BASE='https://s3.amazonaws.com/tripdata'
def download_month(key,raw):
 raw.mkdir(parents=True,exist_ok=True); dest=raw/f'{key}.zip'
 if dest.exists() and zipfile.is_zipfile(dest): return dest
 for url in (f'{BASE}/{key}-citibike-tripdata.csv.zip',f'{BASE}/{key}-citibike-tripdata.zip'):
  try:
   r=requests.get(url,timeout=(20,180))
   if r.status_code==200 and r.content[:2]==b'PK': dest.write_bytes(r.content); return dest
   LOG.info('Unavailable %s (%s)',url,r.status_code)
  except requests.RequestException as e: LOG.warning('%s: %s',key,e)
 return None
def read_archive(path):
 frames=[]
 with zipfile.ZipFile(path) as z:
  for member in z.namelist():
   if not member.lower().endswith('.csv'): continue
   with z.open(member) as f:
    cols=pd.read_csv(f,nrows=0).columns; col=next((x for x in ('started_at','starttime','start_time') if x in cols),None)
    if col is None: continue
    f.seek(0)
    for chunk in pd.read_csv(f,usecols=[col],chunksize=300000):
     t=pd.to_datetime(chunk[col],errors='coerce').dropna()
     if not t.empty: frames.append(t.dt.floor('h').rename('hour').to_frame())
 return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=['hour'])
def build_hourly(start='2024-01',end='2025-12'):
 raw=Path('data/raw'); proc=Path('data/processed'); proc.mkdir(parents=True,exist_ok=True); cache=proc/'hourly_trip_starts.csv'
 if cache.exists():
  d=pd.read_csv(cache,parse_dates=['hour']).set_index('hour'); return d.trip_starts.asfreq('h').fillna(0),[]
 parts=[]; missing=[]
 for p in pd.period_range(start,end,freq='M'):
  key=p.strftime('%Y%m'); archive=download_month(key,raw)
  if archive is None: missing.append(key); continue
  try:
   frame=read_archive(archive)
   if frame.empty: missing.append(key)
   else: parts.append(frame)
  except Exception as e: LOG.warning('Could not process %s: %s',key,e); missing.append(key)
 if missing: raise RuntimeError('Monthly archives unavailable or invalid: '+', '.join(missing))
 if not parts: raise RuntimeError('No trip records downloaded from official archives')
 starts=pd.concat(parts,ignore_index=True).hour; counts=starts.value_counts().sort_index().astype(float)
 idx=pd.date_range(pd.Timestamp(start+'-01'),pd.Period(end,freq='M').end_time.floor('h'),freq='h')
 hourly=counts.reindex(idx,fill_value=0).rename('trip_starts'); hourly.index.name='hour'; hourly.rename_axis('hour').reset_index().to_csv(cache,index=False)
 return hourly,[]
