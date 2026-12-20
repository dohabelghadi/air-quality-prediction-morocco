"""Read-only historical explorer; original rows never enter demo/live SQLite storage."""
from pathlib import Path
import numpy as np
import pandas as pd

METRICS = ["pm2_5","pm10","temperature","humidity","o3","no2"]
KEYS = ["city","timestamp_slot_utc","aqi",*METRICS]
GROUPS = ["day", "city"]
AGG_COLUMNS = ["day","city","observations",*(f"{m}_{s}" for m in METRICS for s in ("sum","n")),*(f"aqi_{i}" for i in range(1,6))]

def clean_observations(path):
    frame = pd.read_csv(path, usecols=lambda c: c in KEYS)
    missing = set(KEYS)-set(frame.columns)
    if missing:
        raise ValueError("Missing historical CSV columns: "+", ".join(sorted(missing)))
    frame["timestamp_slot_utc"] = pd.to_datetime(frame.timestamp_slot_utc,utc=True,errors="coerce")
    frame["city"] = frame.city.astype("string").str.strip()
    for m in ["aqi",*METRICS]:
        frame[m] = pd.to_numeric(frame[m],errors="coerce").replace([np.inf,-np.inf],np.nan)
    frame=frame.dropna(subset=["timestamp_slot_utc","city","pm2_5","aqi"])
    frame=frame[(frame.city!="") & frame.aqi.isin(range(1,6)) & (frame.pm2_5>=0)]
    frame=frame.drop_duplicates(["timestamp_slot_utc","city"],keep="last").sort_values("timestamp_slot_utc")
    for m in ["pm10","o3","no2"]:
        frame.loc[frame[m]<0,m]=np.nan
    frame["day"]=frame.timestamp_slot_utc.dt.strftime("%Y-%m-%d")
    if frame.empty:
        raise ValueError("No valid historical records.")
    return frame

def aggregate(frame):
    grouped=frame.groupby(GROUPS,sort=True)
    result=grouped.size().rename("observations").to_frame()
    for m in METRICS:
        result[f"{m}_sum"]=grouped[m].sum()
        result[f"{m}_n"]=grouped[m].count()
    for i in range(1,6):
        result[f"aqi_{i}"]=grouped.aqi.agg(lambda x: int((x==i).sum()))
    return result.reset_index()[AGG_COLUMNS]

def load_history(raw_path, aggregate_path):
    """Use detailed local data when available, otherwise the bundled real-data rollup."""
    raw_path=Path(raw_path); aggregate_path=Path(aggregate_path)
    if raw_path.is_file():
        raw=clean_observations(raw_path)
        return aggregate(raw),raw
    data=pd.read_csv(aggregate_path,dtype={"day":str})
    if set(AGG_COLUMNS)-set(data.columns) or data.empty:
        raise ValueError("Historical aggregate missing required columns.")
    return data,None

def filter_history(agg, city="", start="", end=""):
    if city: agg=agg[agg.city==city]
    if start: agg=agg[agg.day>=start]
    if end: agg=agg[agg.day<=end]
    return agg

def mean_metric(frame, metric):
    n=int(frame[f"{metric}_n"].sum())
    return float(frame[f"{metric}_sum"].sum()/n) if n else None

def summarise(agg):
    return dict(observations=int(agg.observations.sum()),cities=int(agg.city.nunique()),
                days=int(agg.day.nunique()),pm25=mean_metric(agg,"pm2_5"),pm10=mean_metric(agg,"pm10"),
                temperature=mean_metric(agg,"temperature"),
                aqi=[int(agg[f"aqi_{i}"].sum()) for i in range(1,6)])

def breakdown(agg, key):
    return [{"label":str(k),"observations":int(v.observations.sum()),
             **{m:mean_metric(v,m) for m in METRICS}}
            for k,v in agg.groupby(key,sort=True)]
