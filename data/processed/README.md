# Feature contract
`feature_metadata.json` defines the ordered 16 weather, 29 PM2.5 and 33 AQI features. The current training and serving code share `src/airsense/features.py`. Generated local datasets are ignored. Historical notebook 01 generates `air_quality_cleaned_features.csv` from an authorized raw CSV.
