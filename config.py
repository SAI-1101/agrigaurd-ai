"""AgriGuard AI — central configuration and environment loading."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "agriguard_history.db"
MODEL_DIR = BASE_DIR / "models"
SAMPLE_IMAGES_DIR = BASE_DIR / "sample_images"

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
APP_NAME = "AgriGuard AI"
APP_TAGLINE = "Real-time crop health & climate resilience advisory"
APP_VERSION = "1.0.0"

# Demo mode uses curated sample data for hackathon presentations (no API key needed).
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# Weather API (OpenWeatherMap — https://openweathermap.org/api)
# ---------------------------------------------------------------------------
WEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
WEATHER_API_BASE = "https://api.openweathermap.org/data/2.5"
WEATHER_UNITS = "metric"
WEATHER_TIMEOUT = 15

# ---------------------------------------------------------------------------
# Disease detection
# ---------------------------------------------------------------------------
MODEL_PATH = os.getenv("MODEL_PATH", str(MODEL_DIR / "crop_disease_model.h5"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))
USE_MOCK_DETECTOR = os.getenv("USE_MOCK_DETECTOR", "true").lower() in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# Supported crops
# ---------------------------------------------------------------------------
CROP_TYPES = [
    "Tomato",
    "Rice",
    "Wheat",
    "Maize (Corn)",
    "Cotton",
    "Potato",
    "Chilli",
    "Groundnut",
    "Sugarcane",
    "Soybean",
]

# Indian states for quick location selection (demo-friendly)
INDIAN_STATES = [
    "Andhra Pradesh",
    "Telangana",
    "Karnataka",
    "Maharashtra",
    "Punjab",
    "Uttar Pradesh",
    "Tamil Nadu",
    "Gujarat",
    "West Bengal",
    "Rajasthan",
    "Other / Custom",
]

# Default coordinates for demo locations (lat, lon)
DEMO_LOCATIONS: dict[str, tuple[float, float]] = {
    "Andhra Pradesh": (16.5062, 80.6480),      # Vijayawada
    "Telangana": (17.3850, 78.4867),            # Hyderabad
    "Karnataka": (12.9716, 77.5946),            # Bengaluru
    "Maharashtra": (19.0760, 72.8777),          # Mumbai
    "Punjab": (30.9010, 75.8573),               # Ludhiana
    "Uttar Pradesh": (26.8467, 80.9462),        # Lucknow
    "Tamil Nadu": (13.0827, 80.2707),           # Chennai
    "Gujarat": (23.0225, 72.5714),              # Ahmedabad
    "West Bengal": (22.5726, 88.3639),          # Kolkata
    "Rajasthan": (26.9124, 75.7873),            # Jaipur
}

# ---------------------------------------------------------------------------
# UI languages
# ---------------------------------------------------------------------------
LANGUAGES = {
    "English": "en",
    "Telugu": "te",
}
