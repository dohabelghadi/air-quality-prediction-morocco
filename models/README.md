# Local trained model artifacts
No pickle/joblib binaries are distributed. The offline demo fits its own fictional models automatically. To train local live-mode artifacts:
```bash
python scripts/benchmark.py --input data/raw/openweather_air_quality.csv --models models
```
This saves the pollutant-assisted PM2.5 and grouped-AQI model dictionaries, ordered feature lists and source metadata. Load only artifacts you trained yourself or trust; joblib is pickle-based and can execute code. Use the same dependency versions. These models estimate same-time values, not future pollution.
