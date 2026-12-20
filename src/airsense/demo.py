"""Deterministic fictional data, not OpenWeather records or measured air quality."""
import numpy as np
import pandas as pd
from .config import CITY_COORDS

def sample_data(hours=96, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for h, ts in enumerate(pd.date_range("2025-01-01",periods=hours,freq="h",tz="UTC")):
        for k,(city,(lat,lon)) in enumerate(CITY_COORDS.items()):
            temp = 19+5*np.sin(2*np.pi*(h%24)/24)+k/3+rng.normal(0,1.3)
            pm10 = max(4,23+12*np.sin(h/9+k)+rng.normal(0,5)+k)
            pm25 = max(1,pm10*.42+rng.normal(0,2))
            o3 = max(5,40+24*np.sin(h/19+k)+rng.normal(0,9))
            aqi = int(np.digitize(max(pm25/12,o3/65,pm10/38),[.70,1.1,1.6,2.3])+1)
            rows.append(dict(timestamp_slot_utc=ts.isoformat(),collection_time_utc=ts.isoformat(),city=city,lat=lat,lon=lon,
                temperature=temp,feels_like=temp+rng.normal(0,.6),temp_min=temp-1,temp_max=temp+1,pressure=1014+rng.normal(0,5),
                humidity=float(np.clip(65-temp+rng.normal(0,7),10,95)),wind_speed=max(.2,rng.normal(3,1)),wind_deg=rng.uniform(0,360),
                cloudiness=rng.uniform(0,100),visibility=10000,weather_main="Fictional",weather_description="synthetic example",
                co=max(20,rng.normal(150,40)),no=max(0,rng.normal(1,.5)),no2=max(.1,rng.normal(13,4)),o3=o3,so2=max(.1,rng.normal(3,1)),
                pm2_5=pm25,pm10=pm10,nh3=max(.1,rng.normal(2,.8)),aqi=aqi))
    return pd.DataFrame(rows)
