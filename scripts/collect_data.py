import os
import time
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# =========================
# Configuration
# =========================

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

API_KEY = os.getenv("OPENWEATHER_API_KEY")
INTERVAL_MINUTES = int(os.getenv("COLLECTION_INTERVAL_MINUTES", "60"))

if not API_KEY or API_KEY == "your_openweather_api_key_here":
    raise ValueError("Missing OPENWEATHER_API_KEY. Please add it to your .env file.")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True,exist_ok=True)

CSV_PATH = DATA_DIR / "raw_weather_air_quality.csv"
LOG_PATH = DATA_DIR / "raw_api_logs.jsonl"

# 10 major Moroccan cities covering different regions
CITIES = {
    # Atlantic / economic center
    "Casablanca": {"lat": 33.5731, "lon": -7.5898},

    # Capital / northwest
    "Rabat": {"lat": 34.0209, "lon": -6.8416},

    # North / Strait of Gibraltar
    "Tangier": {"lat": 35.7595, "lon": -5.8340},

    # Inland / imperial city
    "Fes": {"lat": 34.0331, "lon": -5.0003},

    # Inland / imperial city
    "Meknes": {"lat": 33.8935, "lon": -5.5473},

    # Center / touristic and semi-arid region
    "Marrakech": {"lat": 31.6295, "lon": -7.9811},

    # South Atlantic coast
    "Agadir": {"lat": 30.4278, "lon": -9.5981},

    # East Morocco
    "Oujda": {"lat": 34.6814, "lon": -1.9086},

    # Northwest / Gharb region
    "Kenitra": {"lat": 34.2610, "lon": -6.5802},

    # North / Mediterranean region
    "Tetouan": {"lat": 35.5785, "lon": -5.3684},
}


# =========================
# Robust API session
# =========================

def create_session():
    session = requests.Session()

    retry_strategy = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )

    adapter = HTTPAdapter(max_retries=retry_strategy)

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


session = create_session()


# =========================
# Helper functions
# =========================

def current_utc_time():
    return datetime.now(timezone.utc)


def get_time_slot(dt):
    """
    Creates a stable timestamp slot.

    Example:
    2026-05-24 13:23 becomes 2026-05-24 13:00
    """
    if INTERVAL_MINUTES >= 60:
        return dt.replace(minute=0, second=0, microsecond=0)

    minute = (dt.minute // INTERVAL_MINUTES) * INTERVAL_MINUTES
    return dt.replace(minute=minute, second=0, microsecond=0)


def load_existing_data():
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH)
    return pd.DataFrame()


def already_collected(df, city, timestamp_slot):
    if df.empty:
        return False

    return (
        (df["city"] == city)
        & (df["timestamp_slot_utc"] == timestamp_slot.isoformat())
    ).any()


def save_row(row):
    df_row = pd.DataFrame([row])

    if CSV_PATH.exists():
        df_row.to_csv(CSV_PATH, mode="a", header=False, index=False)
    else:
        df_row.to_csv(CSV_PATH, index=False)


def log_raw_response(city, timestamp_slot, weather_json, air_json):
    log_entry = {
        "city": city,
        "timestamp_slot_utc": timestamp_slot.isoformat(),
        "weather_response": weather_json,
        "air_quality_response": air_json,
    }

    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


# =========================
# API calls
# =========================

def fetch_weather(lat, lon):
    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "lat": lat,
        "lon": lon,
        "appid": API_KEY,
        "units": "metric",
    }

    response = session.get(url, params=params, timeout=30)
    response.raise_for_status()

    return response.json()


def fetch_air_quality(lat, lon):
    url = "https://api.openweathermap.org/data/2.5/air_pollution"

    params = {
        "lat": lat,
        "lon": lon,
        "appid": API_KEY,
    }

    response = session.get(url, params=params, timeout=30)
    response.raise_for_status()

    return response.json()


def build_row(city, lat, lon, timestamp_slot, weather, air):
    weather_main = weather.get("main", {})
    wind = weather.get("wind", {})
    clouds = weather.get("clouds", {})
    weather_desc = weather.get("weather", [{}])[0]

    air_item = air.get("list", [{}])[0]
    air_main = air_item.get("main", {})
    components = air_item.get("components", {})

    row = {
        "timestamp_slot_utc": timestamp_slot.isoformat(),
        "collection_time_utc": current_utc_time().isoformat(),

        "city": city,
        "lat": lat,
        "lon": lon,

        # Weather data
        "temperature": weather_main.get("temp"),
        "feels_like": weather_main.get("feels_like"),
        "temp_min": weather_main.get("temp_min"),
        "temp_max": weather_main.get("temp_max"),
        "pressure": weather_main.get("pressure"),
        "humidity": weather_main.get("humidity"),
        "wind_speed": wind.get("speed"),
        "wind_deg": wind.get("deg"),
        "cloudiness": clouds.get("all"),
        "visibility": weather.get("visibility"),
        "weather_main": weather_desc.get("main"),
        "weather_description": weather_desc.get("description"),

        # Air quality data
        "aqi": air_main.get("aqi"),
        "co": components.get("co"),
        "no": components.get("no"),
        "no2": components.get("no2"),
        "o3": components.get("o3"),
        "so2": components.get("so2"),
        "pm2_5": components.get("pm2_5"),
        "pm10": components.get("pm10"),
        "nh3": components.get("nh3"),
    }

    return row


# =========================
# Collection logic
# =========================

def collect_once():
    timestamp_slot = get_time_slot(current_utc_time())
    existing_df = load_existing_data()

    print("\n===================================")
    print(f"Collection slot: {timestamp_slot.isoformat()}")
    print("===================================")

    for city, coords in CITIES.items():
        lat = coords["lat"]
        lon = coords["lon"]

        if already_collected(existing_df, city, timestamp_slot):
            print(f"[SKIP] {city}: already collected.")
            continue

        try:
            print(f"[FETCH] {city}...")

            weather = fetch_weather(lat, lon)
            air = fetch_air_quality(lat, lon)

            row = build_row(city, lat, lon, timestamp_slot, weather, air)

            save_row(row)
            log_raw_response(city, timestamp_slot, weather, air)

            print(f"[OK] {city}: saved.")

        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Network/API problem for {city}: check API key, quota and connectivity.")

        except Exception as e:
            print(f"[ERROR] Unexpected problem for {city}: {type(e).__name__}")


def sleep_until_next_cycle():
    seconds = INTERVAL_MINUTES * 60
    print(f"\nWaiting {INTERVAL_MINUTES} minutes before next collection...")
    time.sleep(seconds)


def main():
    print("Starting OpenWeather data collection...")
    print(f"CSV file: {CSV_PATH}")
    print(f"Interval: every {INTERVAL_MINUTES} minutes")
    print(f"Number of cities: {len(CITIES)}")
    print(f"Estimated API calls per day: {len(CITIES) * 2 * 24}")

    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--continuous", action="store_true")
    args=parser.parse_args()
    collect_once()
    while args.continuous:
        sleep_until_next_cycle()
        collect_once()


if __name__ == "__main__":
    main()