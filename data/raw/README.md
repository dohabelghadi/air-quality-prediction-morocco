# Private input data

Place your authorized OpenWeather export at `data/raw/openweather_air_quality.csv` (or `raw_weather_air_quality.csv` for the collector). These files are ignored. The original supplied archive is the source of the historical results and chronological reruns; raw rows and API JSON are not redistributed here because redistribution permission was not established. The Historical Data page reads the bundled derived aggregate by default; it automatically displays up to 100 latest selected original records when the authorized source CSV is present locally. The project can also run with generated fictional data without a key.

Required columns: `timestamp_slot_utc,city,temperature,feels_like,temp_min,temp_max,pressure,humidity,wind_speed,wind_deg,cloudiness,visibility,co,no,no2,o3,so2,pm2_5,pm10,nh3,aqi`. Coordinates and collection time are optional for modeling. Use UTC timestamps, concentrations in µg/m³, OpenWeather AQI 1–5.
