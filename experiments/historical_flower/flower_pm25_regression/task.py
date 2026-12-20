
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

def _root_from_file(file_path: str) -> Path:
    return Path(file_path).resolve().parents[1]

def _normalize_column_name(col):
    c = str(col).strip().lower()
    c = c.replace(" ", "_").replace("-", "_").replace(".", "_").replace("/", "_")
    c = c.replace("(", "").replace(")", "").replace("%", "percent")
    while "__" in c:
        c = c.replace("__", "_")
    return c.strip("_")

def _load_raw(root: Path) -> pd.DataFrame:
    raw_dir = root / "data" / "raw"
    candidates = [
        raw_dir / "raw_weather_air_quality.csv",
        raw_dir / "raw_weather_air_quality.xlsx",
        raw_dir / "openweather_air_quality.csv",
        raw_dir / "openweather_air_quality.xlsx",
        raw_dir / "openweather_air_quality_data.csv",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"No raw data file found in {raw_dir}. Expected raw_weather_air_quality.csv or openweather_air_quality.csv"
        )
    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        try:
            df = pd.read_csv(path)
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin1")
    return df

def _prepare_dataframe(root: Path):
    processed = root / "data" / "processed" / "air_quality_cleaned_features.csv"
    metadata_path = root / "data" / "processed" / "feature_metadata.json"
    if processed.exists() and metadata_path.exists():
        df = pd.read_csv(processed)
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return df, metadata

    df = _load_raw(root).copy()
    df.columns = [_normalize_column_name(c) for c in df.columns]

    aliases = {
        "pm2_5": ["pm2_5", "pm25", "pm_2_5", "components_pm2_5", "air_pm2_5"],
        "pm10": ["pm10", "pm_10", "components_pm10", "air_pm10"],
        "co": ["co", "components_co"],
        "no": ["no", "components_no"],
        "no2": ["no2", "components_no2"],
        "o3": ["o3", "components_o3"],
        "so2": ["so2", "components_so2"],
        "nh3": ["nh3", "components_nh3"],
        "aqi": ["aqi", "air_quality_index", "main_aqi"],
        "temperature": ["temperature", "temp", "main_temp"],
        "feels_like": ["feels_like", "main_feels_like"],
        "temp_min": ["temp_min", "main_temp_min"],
        "temp_max": ["temp_max", "main_temp_max"],
        "pressure": ["pressure", "main_pressure"],
        "humidity": ["humidity", "main_humidity"],
        "wind_speed": ["wind_speed", "wind_speed_m_s"],
        "wind_deg": ["wind_deg", "wind_direction", "wind_direction_deg"],
        "cloudiness": ["cloudiness", "clouds_all", "clouds"],
        "visibility": ["visibility"],
        "lat": ["lat", "latitude", "coord_lat"],
        "lon": ["lon", "longitude", "coord_lon", "lng"],
        "city": ["city", "city_name", "name"],
        "timestamp_slot_utc": ["timestamp_slot_utc", "timestamp", "datetime", "date_time", "dt_txt", "created_at"],
    }

    rename_map = {}
    for canonical, variants in aliases.items():
        for variant in variants:
            if variant in df.columns and canonical not in df.columns:
                rename_map[variant] = canonical
                break
    df = df.rename(columns=rename_map)

    if "city" not in df.columns:
        df["city"] = "Unknown"
    df["city"] = df["city"].astype(str).str.strip().str.title()

    if "timestamp_slot_utc" in df.columns:
        df["timestamp_slot_utc"] = pd.to_datetime(df["timestamp_slot_utc"], errors="coerce", utc=True)
    else:
        df["timestamp_slot_utc"] = pd.date_range("2026-05-24", periods=len(df), freq="h", tz="UTC")

    num_cols = [
        "lat", "lon", "temperature", "feels_like", "temp_min", "temp_max", "pressure", "humidity",
        "wind_speed", "wind_deg", "cloudiness", "visibility", "co", "no", "no2", "o3", "so2",
        "pm2_5", "pm10", "nh3", "aqi"
    ]
    for c in [c for c in num_cols if c in df.columns]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["city", "timestamp_slot_utc"], keep="last").copy()

    pollutant_cols = [c for c in ["co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"] if c in df.columns]
    for c in pollutant_cols:
        df.loc[df[c] < 0, c] = np.nan

    required = [c for c in ["pm2_5", "aqi"] if c in df.columns]
    df = df.dropna(subset=required).copy()
    df["aqi"] = df["aqi"].round().astype(int)

    if {"temp_max", "temp_min"}.issubset(df.columns):
        df["temp_range"] = df["temp_max"] - df["temp_min"]
    if "wind_deg" in df.columns:
        rad = np.deg2rad(df["wind_deg"])
        df["wind_deg_sin"] = np.sin(rad)
        df["wind_deg_cos"] = np.cos(rad)
    if "timestamp_slot_utc" in df.columns:
        df["hour"] = df["timestamp_slot_utc"].dt.hour
        df["day_of_week"] = df["timestamp_slot_utc"].dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    gas_cols = [c for c in ["co", "no", "no2", "o3", "so2", "nh3"] if c in df.columns]
    if gas_cols:
        df["gas_load_no_pm25"] = df[gas_cols].sum(axis=1)
        df["gas_load_log1p"] = np.log1p(df["gas_load_no_pm25"].clip(lower=0))
    if "pm10" in df.columns:
        df["pm10_log1p"] = np.log1p(df["pm10"].clip(lower=0))
    if {"pm2_5", "pm10"}.issubset(df.columns):
        df["pm_total"] = df["pm2_5"] + df["pm10"]
        df["pm25_pm10_ratio"] = df["pm2_5"] / (df["pm10"] + 1e-6)
        df["pollution_load"] = df[[c for c in pollutant_cols if c in df.columns]].sum(axis=1)
    if {"no2", "so2"}.issubset(df.columns):
        df["no2_so2_ratio"] = df["no2"] / (df["so2"] + 1e-6)
    if {"o3", "pm10"}.issubset(df.columns):
        df["o3_pm10_ratio"] = df["o3"] / (df["pm10"] + 1e-6)
    if {"pressure", "humidity"}.issubset(df.columns):
        df["pressure_humidity_ratio"] = df["pressure"] / (df["humidity"] + 1e-6)

    def existing(cols):
        return [c for c in cols if c in df.columns]

    weather_features = existing([
        "temperature", "feels_like", "temp_min", "temp_max", "temp_range",
        "pressure", "humidity", "wind_speed", "wind_deg_sin", "wind_deg_cos",
        "cloudiness", "visibility", "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos"
    ])
    pm25_pollutant_features = existing([
        "co", "no", "no2", "o3", "so2", "pm10", "nh3", "gas_load_no_pm25",
        "gas_load_log1p", "pm10_log1p", "no2_so2_ratio", "o3_pm10_ratio", "pressure_humidity_ratio"
    ])
    aqi_pollutant_features = existing([
        "co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3", "gas_load_no_pm25",
        "gas_load_log1p", "pm10_log1p", "pm_total", "pm25_pm10_ratio", "pollution_load",
        "no2_so2_ratio", "o3_pm10_ratio", "pressure_humidity_ratio"
    ])

    metadata = {
        "target_pm25": "pm2_5",
        "target_aqi": "aqi",
        "feature_sets": {
            "weather_only_features": weather_features,
            "pm25_regression_features": list(dict.fromkeys(weather_features + pm25_pollutant_features)),
            "aqi_classification_features": list(dict.fromkeys(weather_features + aqi_pollutant_features)),
        },
    }
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    df.to_csv(processed, index=False)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return df, metadata


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))

def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

def r2_score_np(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.sum((y_true - y_true.mean()) ** 2)
    if denom == 0:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)

def load_data(root: Path, city: str | None = None):
    df, metadata = _prepare_dataframe(root)
    features = metadata["feature_sets"]["pm25_regression_features"]
    target = metadata["target_pm25"]

    forbidden = {"city", "lat", "lon", "timestamp_slot_utc", "timestamp", "aqi", "pm2_5", "pm_total", "pm25_pm10_ratio", "pollution_load"}
    bad = sorted(set(features).intersection(forbidden))
    if bad:
        raise ValueError(f"Forbidden/leaky PM2.5 features found: {bad}")

    train_parts = []
    test_parts = []
    for _, group in df.groupby("city"):
        if len(group) < 5:
            train_parts.append(group)
            continue
        train_g, test_g = train_test_split(group, test_size=0.20, random_state=RANDOM_STATE, shuffle=True)
        train_parts.append(train_g)
        test_parts.append(test_g)

    train_df = pd.concat(train_parts).reset_index(drop=True)
    test_df = pd.concat(test_parts).reset_index(drop=True)

    if city is not None:
        train_df = train_df[train_df["city"].str.lower() == city.lower()].copy()
        test_df = test_df[test_df["city"].str.lower() == city.lower()].copy()
        if train_df.empty:
            raise ValueError(f"No training data for city={city}")

    scaler = StandardScaler()
    X_train_all = pd.concat(train_parts).reset_index(drop=True)[features].astype(float).fillna(pd.concat(train_parts)[features].median(numeric_only=True))
    scaler.fit(X_train_all)

    y_train_all = pd.concat(train_parts).reset_index(drop=True)[target].astype(float).to_numpy()
    y_mean = float(np.mean(y_train_all))
    y_std = float(np.std(y_train_all) + 1e-8)

    def transform(frame):
        X_raw = frame[features].astype(float)
        X_raw = X_raw.fillna(X_train_all.median(numeric_only=True))
        X = scaler.transform(X_raw).astype(np.float64)
        y_original = frame[target].astype(float).to_numpy()
        y_scaled = ((y_original - y_mean) / y_std).astype(np.float64)
        return X, y_scaled, y_original

    X_train, y_train, y_train_original = transform(train_df)
    X_test, y_test, y_test_original = transform(test_df)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "y_train_original": y_train_original,
        "X_test": X_test,
        "y_test": y_test,
        "y_test_original": y_test_original,
        "features": features,
        "cities": sorted(df["city"].unique().tolist()),
        "y_mean": y_mean,
        "y_std": y_std,
        "train_df": train_df,
        "test_df": test_df,
    }

def init_params(n_features, seed=42):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, size=(n_features, 1)).astype(np.float64)
    b = np.zeros((1,), dtype=np.float64)
    return [w, b]

def predict_scaled(params, X):
    w, b = params
    return (X @ w).reshape(-1) + float(b[0])

def predict_original(params, X, y_mean, y_std):
    return predict_scaled(params, X) * y_std + y_mean

def train_local(params, X, y, epochs=2, lr=0.02, batch_size=64, seed=42):
    w, b = [p.copy() for p in params]
    n = len(X)
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        indices = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch_idx = indices[start:start + batch_size]
            xb = X[batch_idx]
            yb = y[batch_idx]
            pred = (xb @ w).reshape(-1) + float(b[0])
            err = pred - yb
            grad_w = (2.0 / len(batch_idx)) * xb.T @ err.reshape(-1, 1)
            grad_b = np.array([2.0 * err.mean()])
            w -= lr * grad_w
            b -= lr * grad_b

    return [w, b]

def evaluate(params, X, y_original, y_mean, y_std):
    pred = predict_original(params, X, y_mean, y_std)
    return {
        "mae": mae(y_original, pred),
        "rmse": rmse(y_original, pred),
        "r2": r2_score_np(y_original, pred),
    }
