import csv
import io
import secrets
import hmac
import sys
import functools
import json
import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
sys.path.insert(0, str(ROOT))
from src.airsense.config import CITY_COORDS
from src.airsense.features import engineer, prepare, PM25, AQI
from src.airsense.demo import sample_data
from src.airsense.history import load_history, filter_history, summarise, breakdown
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
load_dotenv(ROOT / ".env")
MODE = os.getenv("AIRSENSE_MODE", "demo").lower()
if MODE not in ("demo", "live"): raise ValueError("AIRSENSE_MODE must be demo or live")
DATA_DIR = BASE_DIR / "data"
EXPORTS_DIR = BASE_DIR / "exports"
MODELS_DIR = ROOT / "models"
HISTORICAL_CSV = ROOT / "data/raw/openweather_air_quality.csv"
HISTORICAL_AGGREGATE = ROOT / "data/historical/daily_city_summary.csv"

DATA_DIR.mkdir(exist_ok=True)
EXPORTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

DATABASE_PATH = BASE_DIR / os.getenv("APP_DATABASE", f"data/{MODE}.sqlite3")
DATABASE_PATH.parent.mkdir(parents=True,exist_ok=True)
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "").strip()

DEFAULT_CITIES = {city: {"lat": lat, "lon": lon} for city, (lat, lon) in CITY_COORDS.items()}

AQI_LABELS = {
    1: "Good",
    2: "Fair / Moderate",
    3: "Moderate / Polluted",
    4: "Poor",
    5: "Very Poor",
}


# ---------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax", MAX_CONTENT_LENGTH=32768)

@app.context_processor
def globals_for_templates():
    return {"mode": MODE, "csrf_token": session.setdefault("csrf_token", secrets.token_urlsafe(32))}

@app.before_request
def protect_post():
    if request.method == "POST":
        token = session.get("csrf_token", "")
        if not token or not hmac.compare_digest(token, request.form.get("csrf_token", "")):
            abort(400, "Invalid CSRF token")


# ---------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------

def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc: Optional[BaseException] = None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    db = sqlite3.connect(DATABASE_PATH)
    cur = db.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            collected_at TEXT NOT NULL,
            city TEXT NOT NULL,
            lat REAL,
            lon REAL,
            weather_main TEXT,
            weather_description TEXT,
            temperature REAL,
            feels_like REAL,
            temp_min REAL,
            temp_max REAL,
            pressure REAL,
            humidity REAL,
            wind_speed REAL,
            wind_deg REAL,
            cloudiness REAL,
            visibility REAL,
            co REAL,
            no REAL,
            no2 REAL,
            o3 REAL,
            so2 REAL,
            pm2_5 REAL,
            pm10 REAL,
            nh3 REAL,
            api_aqi INTEGER,
            predicted_pm25 REAL,
            predicted_aqi INTEGER,
            pm25_prediction_source TEXT,
            aqi_prediction_source TEXT,
            created_by INTEGER,
            FOREIGN KEY(created_by) REFERENCES users(id)
        )
        """
    )

    db.commit()
    db.close()


init_db()


# ---------------------------------------------------------------------
# Authentication helpers
# ---------------------------------------------------------------------

def login_required(view):
    @functools.wraps(view)
    def wrapped_view(**kwargs):
        if g.user is None:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("login"))
        return view(**kwargs)

    return wrapped_view


@app.before_request
def load_logged_in_user() -> None:
    user_id = session.get("user_id")
    if user_id is None:
        g.user = None
    else:
        g.user = get_db().execute(
            "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()


# ---------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------

def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value is None:
            return default
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def temporal_features(dt: datetime) -> Dict[str, Any]:
    hour = dt.hour
    day = dt.day
    month = dt.month
    day_of_week = dt.weekday()
    day_of_year = int(dt.strftime("%j"))

    return {
        "hour": hour,
        "day": day,
        "month": month,
        "day_of_week": day_of_week,
        "is_weekend": 1 if day_of_week >= 5 else 0,
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "day_of_year_sin": math.sin(2 * math.pi * day_of_year / 365),
        "day_of_year_cos": math.cos(2 * math.pi * day_of_year / 365),
    }


def build_feature_row(
    city: str,
    weather_payload: Dict[str, Any],
    pollution_payload: Dict[str, Any],
    lat: float,
    lon: float,
    collected_at: datetime,
) -> Dict[str, Any]:
    weather = weather_payload.get("weather", [{}])[0] if weather_payload else {}
    main = weather_payload.get("main", {}) if weather_payload else {}
    wind = weather_payload.get("wind", {}) if weather_payload else {}
    clouds = weather_payload.get("clouds", {}) if weather_payload else {}
    visibility = weather_payload.get("visibility") if weather_payload else 0

    pollution_item = {}
    if pollution_payload and pollution_payload.get("list"):
        pollution_item = pollution_payload["list"][0]
    components = pollution_item.get("components", {})
    api_aqi = pollution_item.get("main", {}).get("aqi")

    wind_deg = safe_float(wind.get("deg"), float("nan"))
    temp_min = safe_float(main.get("temp_min"), safe_float(main.get("temp"), 0.0))
    temp_max = safe_float(main.get("temp_max"), safe_float(main.get("temp"), 0.0))

    row = {
        "city": city,
        "weather_main": weather.get("main", "Unknown") or "Unknown",
        "weather_description": weather.get("description", "unknown") or "unknown",
        "lat": safe_float(lat),
        "lon": safe_float(lon),
        "temperature": safe_float(main.get("temp")),
        "feels_like": safe_float(main.get("feels_like")),
        "temp_min": temp_min,
        "temp_max": temp_max,
        "temp_range": temp_max - temp_min,
        "pressure": safe_float(main.get("pressure")),
        "humidity": safe_float(main.get("humidity")),
        "wind_speed": safe_float(wind.get("speed")),
        "wind_deg_sin": math.sin(2 * math.pi * wind_deg / 360),
        "wind_deg_cos": math.cos(2 * math.pi * wind_deg / 360),
        "wind_deg": wind_deg,
        "cloudiness": safe_float(clouds.get("all")),
        "visibility": safe_float(visibility),
        "co": safe_float(components.get("co")),
        "no": safe_float(components.get("no")),
        "no2": safe_float(components.get("no2")),
        "o3": safe_float(components.get("o3")),
        "so2": safe_float(components.get("so2")),
        "pm2_5": safe_float(components.get("pm2_5")),
        "pm10": safe_float(components.get("pm10")),
        "nh3": safe_float(components.get("nh3")),
        "api_aqi": int(api_aqi) if api_aqi is not None else None,
    }
    row.update(temporal_features(collected_at))
    row["timestamp_slot_utc"] = collected_at.replace(minute=0, second=0, microsecond=0).isoformat()
    if row["api_aqi"] not in (1,2,3,4,5) or any(not math.isfinite(row[c]) or row[c] < 0 for c in ["co","no","no2","o3","so2","pm2_5","pm10","nh3"]):
        raise ValueError("Incomplete or invalid air-pollution response")
    return row


# ---------------------------------------------------------------------
# OpenWeather service
# ---------------------------------------------------------------------

class OpenWeatherService:
    weather_url = "https://api.openweathermap.org/data/2.5/weather"
    pollution_url = "https://api.openweathermap.org/data/2.5/air_pollution"

    def __init__(self, api_key: str):
        self.api_key = api_key

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.api_key != "your_openweather_api_key_here")

    def _get(self, url: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.configured:
            raise RuntimeError("OPENWEATHER_API_KEY is missing. Add it to your .env file.")
        try:
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError("OpenWeather request failed; check credentials, quota and connectivity.") from None

    def fetch_city(self, city: str) -> Dict[str, Any]:
        if city not in DEFAULT_CITIES:
            raise ValueError(f"Unknown city: {city}")

        coords = DEFAULT_CITIES[city]
        lat = coords["lat"]
        lon = coords["lon"]
        collected_at = datetime.now(timezone.utc)

        weather_payload = self._get(
            self.weather_url,
            {
                "lat": lat,
                "lon": lon,
                "appid": self.api_key,
                "units": "metric",
            },
        )
        pollution_payload = self._get(
            self.pollution_url,
            {
                "lat": lat,
                "lon": lon,
                "appid": self.api_key,
            },
        )

        return build_feature_row(
            city=city,
            weather_payload=weather_payload,
            pollution_payload=pollution_payload,
            lat=lat,
            lon=lon,
            collected_at=collected_at,
        )

    def fetch_all_default_cities(self) -> List[Dict[str, Any]]:
        rows = []
        errors = []
        for city in DEFAULT_CITIES:
            try:
                rows.append(self.fetch_city(city))
                time.sleep(0.1)
            except Exception as exc:
                errors.append(city)

        if errors and not rows:
            raise RuntimeError("Could not collect any city. " + " | ".join(errors))
        return rows


class DemoService:
    configured = False
    def __init__(self):
        self.rows = sample_data(hours=12,seed=123).groupby("city").tail(1).set_index("city")
    def fetch_city(self, city):
        if city not in DEFAULT_CITIES: raise ValueError("Unknown city")
        row = self.rows.loc[city].to_dict()
        row.update(city=city, api_aqi=int(row["aqi"]))
        return row
    def fetch_all_default_cities(self):
        return [self.fetch_city(city) for city in DEFAULT_CITIES]

weather_service = DemoService() if MODE == "demo" else OpenWeatherService(OPENWEATHER_API_KEY)


# ---------------------------------------------------------------------
# Model service
# ---------------------------------------------------------------------

class ModelHub:
    """In demo mode fit only on generated data; live accepts local trusted artifacts."""
    def __init__(self, models_dir):
        self.pm25_model = self.aqi_model = None
        self.pm25_model_path = self.aqi_model_path = None
        if MODE == "demo":
            d = prepare(sample_data())
            for name, cols, target, estimator in [
                ("pm25", PM25, "pm2_5", HistGradientBoostingRegressor(max_iter=50,random_state=42)),
                ("aqi", AQI, "aqi_group", HistGradientBoostingClassifier(max_iter=50,random_state=42))]:
                d["aqi_group"] = d.aqi.clip(upper=3)
                model=make_pipeline(SimpleImputer(strategy="median"),estimator).fit(d[cols],d[target])
                setattr(self, name+"_model", {"model":model,"features":cols,"source":"synthetic_demo"})
                setattr(self,name+"_model_path","Synthetic demo model")
        else:
            for name, filename, cols in [("pm25","best_pm25_regression_model.joblib",PM25),("aqi","best_aqi_classification_model.joblib",AQI)]:
                path=models_dir / filename
                if path.exists():
                    try:
                        artifact=joblib.load(path)
                        if artifact.get("source") != "private_collected" or artifact.get("features") != cols or (name=="aqi" and not artifact.get("grouped")):
                            raise ValueError("Incompatible artifact; use scripts/benchmark.py")
                        setattr(self,name+"_model",artifact)
                        setattr(self,name+"_model_path",filename)
                    except Exception:
                        print("Could not load compatible local model:",filename)
    def predict(self, artifact,row,task):
        if artifact is None: return None,"model_missing"
        try:
            frame=engineer(pd.DataFrame([row]))
            pred=artifact["model"].predict(frame[artifact["features"]])[0]
            if not math.isfinite(float(pred)): return None,"prediction_error"
            return (max(0,float(pred)) if task=="pm25" else int(pred)),artifact["source"]
        except Exception:
            return None,"prediction_error"
    def predict_pm25(self,row): return self.predict(self.pm25_model,row,"pm25")
    def predict_aqi(self,row): return self.predict(self.aqi_model,row,"aqi")
    def status(self):
        return {"pm25_available":self.pm25_model is not None,"aqi_available":self.aqi_model is not None,
                "pm25_model_path":self.pm25_model_path,"aqi_model_path":self.aqi_model_path}

model_hub = ModelHub(MODELS_DIR)


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

def mean_absolute_error(y_true: List[float], y_pred: List[float]) -> Optional[float]:
    if not y_true:
        return None
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))


def root_mean_squared_error(y_true: List[float], y_pred: List[float]) -> Optional[float]:
    if not y_true:
        return None
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))


def r2_score_manual(y_true: List[float], y_pred: List[float]) -> Optional[float]:
    if len(y_true) < 2:
        return None
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    ss_res = np.sum((y_true_arr - y_pred_arr) ** 2)
    ss_tot = np.sum((y_true_arr - y_true_arr.mean()) ** 2)
    if ss_tot == 0:
        return None
    return float(1 - ss_res / ss_tot)


def classification_accuracy(y_true: List[int], y_pred: List[int]) -> Optional[float]:
    if not y_true:
        return None
    return float(np.mean(np.array(y_true) == np.array(y_pred)))


def rows_to_dicts(rows) -> List[Dict[str, Any]]:
    return [dict(row) for row in rows]


def format_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
            return "—"
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


app.jinja_env.filters["fmt"] = format_number


# ---------------------------------------------------------------------
# Observation storage
# ---------------------------------------------------------------------

def enrich_with_predictions(row: Dict[str, Any]) -> Dict[str, Any]:
    pm25_pred, pm25_source = model_hub.predict_pm25(row)
    aqi_pred, aqi_source = model_hub.predict_aqi(row)

    row = dict(row)
    row["predicted_pm25"] = pm25_pred
    row["predicted_aqi"] = aqi_pred
    row["pm25_prediction_source"] = pm25_source
    row["aqi_prediction_source"] = aqi_source
    return row


def insert_observation(row: Dict[str, Any], user_id: int) -> None:
    now_iso = row.get("timestamp_slot_utc") or datetime.now(timezone.utc).isoformat()

    get_db().execute(
        """
        INSERT INTO observations (
            collected_at, city, lat, lon, weather_main, weather_description,
            temperature, feels_like, temp_min, temp_max, pressure, humidity,
            wind_speed, wind_deg, cloudiness, visibility,
            co, no, no2, o3, so2, pm2_5, pm10, nh3, api_aqi,
            predicted_pm25, predicted_aqi, pm25_prediction_source,
            aqi_prediction_source, created_by
        ) VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?
        )
        """,
        (
            now_iso,
            row.get("city"),
            row.get("lat"),
            row.get("lon"),
            row.get("weather_main"),
            row.get("weather_description"),
            row.get("temperature"),
            row.get("feels_like"),
            row.get("temp_min"),
            row.get("temp_max"),
            row.get("pressure"),
            row.get("humidity"),
            row.get("wind_speed"),
            row.get("wind_deg"),
            row.get("cloudiness"),
            row.get("visibility"),
            row.get("co"),
            row.get("no"),
            row.get("no2"),
            row.get("o3"),
            row.get("so2"),
            row.get("pm2_5"),
            row.get("pm10"),
            row.get("nh3"),
            row.get("api_aqi"),
            row.get("predicted_pm25"),
            row.get("predicted_aqi"),
            row.get("pm25_prediction_source"),
            row.get("aqi_prediction_source"),
            user_id,
        ),
    )
    get_db().commit()


# ---------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------

@app.route("/")
def index():
    if g.user:
        return redirect(url_for("dashboard"))
    return render_template("index.html", model_status=model_hub.status())


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not full_name or not email or not password:
            flash("Please fill in all fields.", "danger")
        elif password != confirm_password:
            flash("Passwords do not match.", "danger")
        elif len(password) < 8:
            flash("Password must contain at least 8 characters.", "danger")
        else:
            try:
                get_db().execute(
                    """
                    INSERT INTO users (full_name, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        full_name,
                        email,
                        generate_password_hash(password),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                get_db().commit()
                flash("Account created successfully. You can now log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("An account already exists with this email.", "danger")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = get_db().execute(
            "SELECT * FROM users WHERE email = ?",
            (email,),
        ).fetchone()

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "danger")
        else:
            session.clear()
            session["user_id"] = user["id"]
            flash(f"Welcome back, {user['full_name']}!", "success")
            return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    latest_rows = get_db().execute(
        """
        SELECT *
        FROM observations
        WHERE created_by = ?
        ORDER BY datetime(collected_at) DESC
        LIMIT 10
        """, (g.user["id"],)
    ).fetchall()
    rows = rows_to_dicts(latest_rows)

    total_obs = get_db().execute("SELECT COUNT(*) AS n FROM observations WHERE created_by = ?", (g.user["id"],)).fetchone()["n"]
    latest_time = rows[0]["collected_at"] if rows else None

    avg_pm25 = get_db().execute("SELECT AVG(pm2_5) AS v FROM observations WHERE created_by = ?", (g.user["id"],)).fetchone()["v"]
    avg_aqi = get_db().execute("SELECT AVG(api_aqi) AS v FROM observations WHERE api_aqi IS NOT NULL AND created_by = ?", (g.user["id"],)).fetchone()["v"]

    city_stats = get_db().execute(
        """
        SELECT city, AVG(pm2_5) AS avg_pm25, AVG(api_aqi) AS avg_aqi, COUNT(*) AS n
        FROM observations
        WHERE created_by = ?
        GROUP BY city
        ORDER BY city
        """, (g.user["id"],)
    ).fetchall()
    city_stats = rows_to_dicts(city_stats)

    return render_template(
        "dashboard.html",
        rows=rows,
        total_obs=total_obs,
        latest_time=latest_time,
        avg_pm25=avg_pm25,
        avg_aqi=avg_aqi,
        city_stats=city_stats,
        model_status=model_hub.status(),
        api_configured=weather_service.configured,
    )


@app.route("/collect", methods=["POST"])
@login_required
def collect():
    try:
        city = request.form.get("city", "all")
        if city == "all":
            rows = weather_service.fetch_all_default_cities()
        else:
            rows = [weather_service.fetch_city(city)]

        for row in rows:
            enriched = enrich_with_predictions(row)
            insert_observation(enriched, g.user["id"])

        flash(f"Collected and saved {len(rows)} observation(s).", "success")
    except Exception as exc:
        flash("Collection failed. Check settings, credentials and city.", "danger")

    return redirect(url_for("dashboard"))


@app.get("/historical")
@login_required
def historical():
    """Separate read-only exploration of the original collection."""
    try:
        agg, raw = load_history(HISTORICAL_CSV, HISTORICAL_AGGREGATE)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return render_template("historical.html", error=str(exc)), 200

    cities = sorted(agg.city.unique().tolist())
    first_day, last_day = str(agg.day.min()), str(agg.day.max())
    city = request.args.get("city", "")
    start = request.args.get("start", first_day)
    end = request.args.get("end", last_day)
    if city and city not in cities:
        abort(400, "Unknown historical city")
    try:
        # Strict ISO date handling, not executable filters or file paths.
        start = datetime.strptime(start, "%Y-%m-%d").date().isoformat()
        end = datetime.strptime(end, "%Y-%m-%d").date().isoformat()
    except ValueError:
        abort(400, "Invalid historical date")
    if start > end:
        abort(400, "Start date must not exceed end date")
    selected = filter_history(agg, city, start, end)
    details = []
    if raw is not None:
        rows = filter_history(raw, city, start, end).sort_values("timestamp_slot_utc",ascending=False).head(100)
        rows = rows.assign(timestamp_slot_utc=rows.timestamp_slot_utc.dt.strftime("%Y-%m-%d %H:%M"))
        details = rows[["timestamp_slot_utc","city","temperature","pm2_5","pm10","o3","no2","aqi"]].to_dict("records")

    return render_template(
        "historical.html", error=None, summary=summarise(selected), total=summarise(agg),
        cities=cities, city=city, start=start, end=end, first_day=first_day,last_day=last_day,
        daily=breakdown(selected,"day"), city_stats=breakdown(selected,"city"),
        detailed=raw is not None, details=details,
    )


@app.route("/live-data")
@login_required
def live_data():
    rows = get_db().execute(
        """
        SELECT *
        FROM observations
        WHERE created_by = ?
        ORDER BY datetime(collected_at) DESC, city ASC
        LIMIT 100
        """, (g.user["id"],)
    ).fetchall()
    return render_template(
        "live_data.html",
        rows=rows_to_dicts(rows),
        cities=list(DEFAULT_CITIES.keys()),
        api_configured=weather_service.configured,
    )


@app.route("/predictions", methods=["GET", "POST"])
@login_required
def predictions():
    live_prediction = None

    if request.method == "POST":
        city = request.form.get("city", "").strip()
        try:
            row = weather_service.fetch_city(city)
            live_prediction = enrich_with_predictions(row)
            insert_observation(live_prediction, g.user["id"])
            flash(f"Prediction saved for {city} ({MODE} mode).", "success")
        except Exception as exc:
            flash("Prediction failed. Check settings, credentials and city.", "danger")

    rows = get_db().execute(
        """
        SELECT *
        FROM observations
        WHERE created_by = ?
        ORDER BY datetime(collected_at) DESC
        LIMIT 100
        """, (g.user["id"],)
    ).fetchall()

    return render_template(
        "predictions.html",
        rows=rows_to_dicts(rows),
        live_prediction=live_prediction,
        cities=list(DEFAULT_CITIES.keys()),
        model_status=model_hub.status(),
    )


@app.route("/statistics")
@login_required
def statistics():
    rows = rows_to_dicts(
        get_db().execute(
            "SELECT * FROM observations WHERE created_by = ? ORDER BY datetime(collected_at) DESC", (g.user["id"],)
        ).fetchall()
    )

    pm25_true = []
    pm25_pred = []
    aqi_true = []
    aqi_pred = []

    for row in rows:
        if row.get("pm2_5") is not None and row.get("predicted_pm25") is not None:
            pm25_true.append(float(row["pm2_5"]))
            pm25_pred.append(float(row["predicted_pm25"]))
        if row.get("api_aqi") is not None and row.get("predicted_aqi") is not None:
            aqi_true.append(min(3,int(row["api_aqi"])))
            aqi_pred.append(int(row["predicted_aqi"]))

    pm25_metrics = {
        "n": len(pm25_true),
        "mae": mean_absolute_error(pm25_true, pm25_pred),
        "rmse": root_mean_squared_error(pm25_true, pm25_pred),
        "r2": r2_score_manual(pm25_true, pm25_pred),
    }
    aqi_metrics = {
        "n": len(aqi_true),
        "accuracy": classification_accuracy(aqi_true, aqi_pred),
    }

    per_city = rows_to_dicts(
        get_db().execute(
            """
            SELECT
                city,
                COUNT(*) AS n,
                AVG(pm2_5) AS avg_pm25,
                AVG(api_aqi) AS avg_aqi,
                AVG(temperature) AS avg_temperature,
                AVG(humidity) AS avg_humidity
            FROM observations
            WHERE created_by = ?
            GROUP BY city
            ORDER BY avg_pm25 DESC
            """, (g.user["id"],)
        ).fetchall()
    )

    latest_by_city = []

    return render_template(
        "statistics.html",
        pm25_metrics=pm25_metrics,
        aqi_metrics=aqi_metrics,
        per_city=per_city,
        latest_by_city=latest_by_city,
        rows=rows[:50],
    )


@app.route("/settings")
@login_required
def settings():
    return render_template(
        "settings.html",
        model_status=model_hub.status(),
        api_configured=weather_service.configured,
        cities=DEFAULT_CITIES,
        db_path=DATABASE_PATH.name,
    )


@app.route("/about")
def about():
    return render_template("about.html", model_status=model_hub.status())


@app.route("/api/latest")
@login_required
def api_latest():
    rows = rows_to_dicts(
        get_db().execute(
            """
            SELECT *
            FROM observations
            WHERE created_by = ?
            ORDER BY datetime(collected_at) DESC
            LIMIT 50
            """, (g.user["id"],)
        ).fetchall()
    )
    return jsonify([{k:v for k,v in row.items() if k != "created_by"} for row in rows])


@app.route("/export/history.csv")
@login_required
def export_history():
    rows = rows_to_dicts(
        get_db().execute(
            """
            SELECT *
            FROM observations
            WHERE created_by = ?
            ORDER BY datetime(collected_at) DESC
            """, (g.user["id"],)
        ).fetchall()
    )

    output = io.StringIO()
    columns = [key for key in rows[0] if key != "created_by"] if rows else ["city","collected_at","api_aqi","predicted_aqi"]
    writer = csv.DictWriter(output,fieldnames=columns,extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        safe = {k: ("'"+v if isinstance(v,str) and v.startswith(("=","+","-","@","\t","\r")) else v) for k,v in row.items()}
        writer.writerow(safe)
    return Response(output.getvalue(),mimetype="text/csv",headers={"Content-Disposition":"attachment; filename=air_quality_history.csv"})


if __name__ == "__main__":
    print("Air Quality Prediction Morocco Web App")
    print(f"Database: {DATABASE_PATH}")
    print(f"OpenWeather configured: {weather_service.configured}")
    print(f"Model status: {model_hub.status()}")
    app.run(host="127.0.0.1", port=5000, debug=False)
