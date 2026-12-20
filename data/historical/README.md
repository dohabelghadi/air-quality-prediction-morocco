# Historical summary (real collection, not synthetic)

`daily_city_summary.csv` contains **derived daily-city aggregate statistics**, not individual provider observations. It was computed from the original 6,020-record OpenWeather collection covering 10 Moroccan cities (24 May–21 June 2026 UTC, 28 observed UTC calendar dates). It contains counts, sums and valid-value counts for six measurements, plus counts for AQI classes 1–5. Means are weighted by the valid observation counts; incomplete acquisition days are represented as observed and not imputed. Source: original academic project by Doha Belghadi; upstream data provider OpenWeather. The collection did not capture every hourly city/time pair.

The Historical Data page works with this rollup without API credentials or a raw dataset. To enable the detailed record table, place your authorized raw CSV at `data/raw/openweather_air_quality.csv`. The app uses this file read-only when present and recomputes displayed summaries; it does not add its rows to SQLite. No individual provider records are shipped in the public archive.

Rebuild the rollup only from data you have permission to analyze and publish as aggregates:

```bash
python scripts/make_historical_aggregate.py --input data/raw/openweather_air_quality.csv
```
