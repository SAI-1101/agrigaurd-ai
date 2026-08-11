"""AgriGuard AI — weather data fetching and agricultural risk assessment."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import requests

from config import (
    DEMO_MODE,
    WEATHER_API_BASE,
    WEATHER_API_KEY,
    WEATHER_TIMEOUT,
    WEATHER_UNITS,
)

logger = logging.getLogger(__name__)


class WeatherAPIError(Exception):
    """Raised when weather data cannot be retrieved."""


@dataclass
class WeatherData:
    """Normalized weather snapshot for advisory generation."""

    location_name: str
    latitude: float
    longitude: float
    temperature_c: float
    feels_like_c: float
    humidity_pct: float
    wind_speed_ms: float
    description: str
    icon: str
    pressure_hpa: float
    visibility_m: float | None
    cloudiness_pct: float
    rain_1h_mm: float
    is_demo: bool = False
    forecast: list[dict[str, Any]] = field(default_factory=list)
    agricultural_risks: list[str] = field(default_factory=list)
    risk_level: str = "low"  # low | moderate | high


# ---------------------------------------------------------------------------
# Demo weather (clearly labelled — never presented as live API data)
# ---------------------------------------------------------------------------
def get_demo_weather(location_name: str, lat: float, lon: float) -> WeatherData:
    """Return curated demo weather for hackathon presentations."""
    return WeatherData(
        location_name=location_name,
        latitude=lat,
        longitude=lon,
        temperature_c=32.5,
        feels_like_c=36.0,
        humidity_pct=78.0,
        wind_speed_ms=3.2,
        description="Partly cloudy with high humidity",
        icon="02d",
        pressure_hpa=1008.0,
        visibility_m=8000.0,
        cloudiness_pct=45.0,
        rain_1h_mm=0.0,
        is_demo=True,
        forecast=[
            {"day": "Today", "temp_min": 26, "temp_max": 34, "description": "Humid, partly cloudy", "rain_mm": 0},
            {"day": "Tomorrow", "temp_min": 25, "temp_max": 33, "description": "Light showers possible", "rain_mm": 4.2},
            {"day": "Day 3", "temp_min": 24, "temp_max": 31, "description": "Overcast, moderate rain", "rain_mm": 12.0},
        ],
        agricultural_risks=[
            "High humidity favours fungal disease spread",
            "Avoid spraying during peak afternoon heat",
        ],
        risk_level="moderate",
    )


def _assess_agricultural_risks(
    temp: float,
    humidity: float,
    rain_mm: float,
    wind_ms: float,
    description: str,
) -> tuple[list[str], str]:
    """Derive farmer-relevant weather risks from current conditions."""
    risks: list[str] = []
    desc_lower = description.lower()

    if humidity >= 75:
        risks.append("High humidity increases fungal and bacterial disease pressure")
    if temp >= 38:
        risks.append("Extreme heat stress — avoid midday field work and spraying")
    elif temp >= 34:
        risks.append("High temperature — spray early morning or late evening only")
    if rain_mm > 5 or "rain" in desc_lower or "drizzle" in desc_lower:
        risks.append("Rain expected — delay fungicide/pesticide application")
    if wind_ms > 8:
        risks.append("Strong wind — spraying may drift; wait for calmer conditions")
    if humidity >= 70 and temp >= 28:
        risks.append("Warm + humid conditions accelerate leaf spot and blight spread")

    if len(risks) >= 3:
        level = "high"
    elif len(risks) >= 1:
        level = "moderate"
    else:
        level = "low"
        risks.append("Weather conditions are generally favourable for field treatment")

    return risks, level


def _geocode_location(query: str) -> tuple[float, float, str]:
    """Resolve a place name to coordinates using OpenWeather geocoding."""
    if not WEATHER_API_KEY:
        raise WeatherAPIError(
            "OPENWEATHER_API_KEY is not set. Add it to your .env file or enable Demo Mode."
        )
    url = "https://api.openweathermap.org/geo/1.0/direct"
    params = {"q": query, "limit": 1, "appid": WEATHER_API_KEY}
    try:
        resp = requests.get(url, params=params, timeout=WEATHER_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        raise WeatherAPIError(f"Geocoding request failed: {exc}") from exc

    if not data:
        raise WeatherAPIError(f"Location not found: '{query}'. Try city name or lat,lon.")

    item = data[0]
    name = item.get("name", query)
    country = item.get("country", "")
    state = item.get("state", "")
    display = ", ".join(p for p in [name, state, country] if p)
    return float(item["lat"]), float(item["lon"]), display


def _parse_coordinates(query: str) -> tuple[float, float, str] | None:
    """Parse 'lat,lon' strings."""
    parts = [p.strip() for p in query.split(",")]
    if len(parts) == 2:
        try:
            lat, lon = float(parts[0]), float(parts[1])
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return lat, lon, f"{lat:.4f}, {lon:.4f}"
        except ValueError:
            pass
    return None


def resolve_location(location_input: str) -> tuple[float, float, str]:
    """
    Resolve location from coordinates string or place name.
    Returns (latitude, longitude, display_name).
    """
    coords = _parse_coordinates(location_input)
    if coords:
        return coords
    return _geocode_location(location_input)


def fetch_current_weather(lat: float, lon: float, location_name: str) -> WeatherData:
    """Fetch current weather from OpenWeatherMap."""
    if not WEATHER_API_KEY:
        raise WeatherAPIError(
            "OPENWEATHER_API_KEY is not set. Add it to your .env file or enable Demo Mode."
        )

    url = f"{WEATHER_API_BASE}/weather"
    params = {
        "lat": lat,
        "lon": lon,
        "appid": WEATHER_API_KEY,
        "units": WEATHER_UNITS,
    }
    try:
        resp = requests.get(url, params=params, timeout=WEATHER_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        raise WeatherAPIError(f"Weather API request failed: {exc}") from exc

    rain_mm = 0.0
    if "rain" in data and "1h" in data["rain"]:
        rain_mm = float(data["rain"]["1h"])

    main = data.get("main", {})
    wind = data.get("wind", {})
    weather_list = data.get("weather", [{}])
    w0 = weather_list[0] if weather_list else {}

    temp = float(main.get("temp", 0))
    humidity = float(main.get("humidity", 0))
    wind_ms = float(wind.get("speed", 0))
    description = w0.get("description", "Unknown")

    risks, risk_level = _assess_agricultural_risks(temp, humidity, rain_mm, wind_ms, description)

    return WeatherData(
        location_name=location_name,
        latitude=lat,
        longitude=lon,
        temperature_c=temp,
        feels_like_c=float(main.get("feels_like", temp)),
        humidity_pct=humidity,
        wind_speed_ms=wind_ms,
        description=description.title(),
        icon=w0.get("icon", ""),
        pressure_hpa=float(main.get("pressure", 0)),
        visibility_m=float(data.get("visibility", 0)) if data.get("visibility") else None,
        cloudiness_pct=float(data.get("clouds", {}).get("all", 0)),
        rain_1h_mm=rain_mm,
        is_demo=False,
        agricultural_risks=risks,
        risk_level=risk_level,
    )


def fetch_forecast(lat: float, lon: float) -> list[dict[str, Any]]:
    """Fetch 5-day / 3-hour forecast and aggregate to daily summaries."""
    if not WEATHER_API_KEY:
        return []

    url = f"{WEATHER_API_BASE}/forecast"
    params = {"lat": lat, "lon": lon, "appid": WEATHER_API_KEY, "units": WEATHER_UNITS}
    try:
        resp = requests.get(url, params=params, timeout=WEATHER_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        logger.warning("Forecast fetch failed: %s", exc)
        return []

    daily: dict[str, dict[str, Any]] = {}
    for entry in data.get("list", [])[:24]:
        dt_txt = entry.get("dt_txt", "")
        day = dt_txt.split(" ")[0] if dt_txt else "Unknown"
        main = entry.get("main", {})
        weather = entry.get("weather", [{}])[0]
        rain = entry.get("rain", {}).get("3h", 0)

        if day not in daily:
            daily[day] = {
                "day": day,
                "temp_min": main.get("temp_min", 0),
                "temp_max": main.get("temp_max", 0),
                "description": weather.get("description", ""),
                "rain_mm": rain,
            }
        else:
            daily[day]["temp_min"] = min(daily[day]["temp_min"], main.get("temp_min", 0))
            daily[day]["temp_max"] = max(daily[day]["temp_max"], main.get("temp_max", 0))
            daily[day]["rain_mm"] = float(daily[day]["rain_mm"]) + float(rain)

    result = list(daily.values())[:3]
    for i, item in enumerate(result):
        if i == 0:
            item["day"] = "Today"
        elif i == 1:
            item["day"] = "Tomorrow"
        else:
            item["day"] = f"Day {i + 1}"
    return result


def get_weather_for_location(
    location_input: str,
    lat: float | None = None,
    lon: float | None = None,
    location_name: str | None = None,
    force_demo: bool = False,
) -> WeatherData:
    """
    Main entry point: resolve location and return weather data.
    Uses demo data when DEMO_MODE or force_demo is True.
    """
    if force_demo or DEMO_MODE:
        if lat is None or lon is None:
            parsed = _parse_coordinates(location_input)
            if parsed:
                lat, lon, location_name = parsed[0], parsed[1], parsed[2]
            else:
                lat, lon = 17.3850, 78.4867
                location_name = location_name or location_input or "Demo Location"
        else:
            location_name = location_name or location_input or "Demo Location"
        return get_demo_weather(location_name, lat, lon)

    if lat is not None and lon is not None:
        display = location_name or location_input
    else:
        lat, lon, display = resolve_location(location_input)

    weather = fetch_current_weather(lat, lon, display)
    weather.forecast = fetch_forecast(lat, lon)
    return weather
