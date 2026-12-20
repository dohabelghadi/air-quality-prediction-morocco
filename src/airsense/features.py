"""Single feature contract shared by training, Flower and application."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

METADATA = json.loads((Path(__file__).resolve().parents[2] / "data/processed/feature_metadata.json").read_text())
FEATURES = METADATA["feature_sets"]
WEATHER = FEATURES["weather_only_features"]
PM25 = FEATURES["pm25_regression_features"]
AQI = FEATURES["aqi_classification_features"]
POLLUTANTS = ["co","no","no2","o3","so2","pm2_5","pm10","nh3"]
GASES = ["co","no","no2","o3","so2","nh3"]
RAW_NUMERIC = ["temperature","feels_like","temp_min","temp_max","pressure","humidity","wind_speed","wind_deg","cloudiness","visibility"] + POLLUTANTS
FORBIDDEN = {"city","lat","lon","timestamp_slot_utc","collection_time_utc","aqi"}
assert not FORBIDDEN.intersection(PM25 + AQI)
assert not {"pm2_5","pm_total","pm25_pm10_ratio","pollution_load"}.intersection(PM25)

def engineer(frame):
    d = frame.copy()
    ts = pd.to_datetime(d["timestamp_slot_utc"], utc=True, errors="coerce")
    for col in RAW_NUMERIC:
        d[col] = pd.to_numeric(d.get(col, pd.Series(np.nan,index=d.index)), errors="coerce").replace([np.inf,-np.inf],np.nan)
    d["timestamp_slot_utc"] = ts
    d["temp_range"] = d.temp_max - d.temp_min
    for name, x, period in [("wind_deg",d.wind_deg,360),("hour",ts.dt.hour,24),("day_of_week",ts.dt.dayofweek,7)]:
        d[name+"_sin"] = np.sin(2*np.pi*x/period)
        d[name+"_cos"] = np.cos(2*np.pi*x/period)
    d["gas_load_no_pm25"] = d[GASES].sum(axis=1,min_count=len(GASES))
    d["gas_load_log1p"] = np.log1p(d.gas_load_no_pm25.clip(lower=0))
    d["pm10_log1p"] = np.log1p(d.pm10.clip(lower=0))
    d["pm_total"] = d.pm2_5+d.pm10
    d["pm25_pm10_ratio"] = d.pm2_5/(d.pm10+1e-6)
    d["pollution_load"] = d[POLLUTANTS].sum(axis=1,min_count=len(POLLUTANTS))
    d["no2_so2_ratio"] = d.no2/(d.so2+1e-6)
    d["o3_pm10_ratio"] = d.o3/(d.pm10+1e-6)
    d["pressure_humidity_ratio"] = d.pressure/(d.humidity+1e-6)
    return d

def prepare(frame):
    d = engineer(frame)
    d["aqi"] = pd.to_numeric(d["aqi"], errors="coerce")
    d = d.dropna(subset=["city","timestamp_slot_utc","aqi","pm2_5"])
    d = d[d.aqi.isin([1,2,3,4,5]) & ~(d[POLLUTANTS]<0).any(axis=1)]
    d = d.sort_values(["timestamp_slot_utc","city"]).drop_duplicates(["city","timestamp_slot_utc"],keep="last")
    return d.reset_index(drop=True)
