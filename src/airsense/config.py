from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
MODELS_DIR = PROJECT_ROOT / "models"
CENTRALIZED_MODELS_DIR = MODELS_DIR / "centralized"
FLOWER_MODELS_DIR = MODELS_DIR / "flower"

RAW_DATA_PATH = RAW_DIR / "openweather_air_quality.csv"
PROCESSED_DATA_PATH = PROCESSED_DIR / "air_quality_cleaned_features.csv"
FEATURE_METADATA_PATH = PROCESSED_DIR / "feature_metadata.json"
RANDOM_STATE = 42

CITIES = ["Agadir", "Casablanca", "Fes", "Kenitra", "Marrakech", "Meknes", "Oujda", "Rabat", "Tangier", "Tetouan"]
CITY_COORDS = {
    "Agadir": (30.4278, -9.5981), "Casablanca": (33.5731, -7.5898), "Fes": (34.0181, -5.0078),
    "Kenitra": (34.2610, -6.5802), "Marrakech": (31.6295, -7.9811), "Meknes": (33.8935, -5.5473),
    "Oujda": (34.6814, -1.9086), "Rabat": (34.0209, -6.8416), "Tangier": (35.7595, -5.8340),
    "Tetouan": (35.5785, -5.3684),
}

