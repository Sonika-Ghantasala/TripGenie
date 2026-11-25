"""Weather tool using Open-Meteo API for TripGenie.

Fetches live weather conditions and 7-day forecasts without requiring an API key.
Includes WMO weather code mapping, caching, error handling, and CC BY 4.0 attribution.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .cache import get_cached, set_cached

OPEN_METEO_BASE_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"

# Official WMO Weather interpretation codes (WW)
WMO_CODE_MAP: Dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


@dataclass
class DailyWeatherForecast:
    """Daily forecast item."""

    date: str
    max_temp_c: float
    min_temp_c: float
    condition: str
    precipitation_prob_pct: Optional[int] = None


@dataclass
class WeatherReport:
    """Structured weather report containing current conditions and forecast."""

    destination: str
    latitude: float
    longitude: float
    current_temp_c: float
    current_windspeed_kmh: float
    current_condition: str
    forecast_days: List[DailyWeatherForecast]
    source: str
    attribution: str = OPEN_METEO_ATTRIBUTION
    is_live: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "destination": self.destination,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "current_temp_c": self.current_temp_c,
            "current_windspeed_kmh": self.current_windspeed_kmh,
            "current_condition": self.current_condition,
            "forecast_days": [
                {
                    "date": d.date,
                    "max_temp_c": d.max_temp_c,
                    "min_temp_c": d.min_temp_c,
                    "condition": d.condition,
                    "precipitation_prob_pct": d.precipitation_prob_pct,
                }
                for d in self.forecast_days
            ],
            "source": self.source,
            "attribution": self.attribution,
            "is_live": self.is_live,
        }


def get_weather(
    destination_name: str,
    latitude: float,
    longitude: float,
) -> Optional[WeatherReport]:
    """Fetch live and 7-day forecast weather from Open-Meteo for given coordinates.

    Args:
        destination_name: Name of the destination (e.g. 'Goa', 'Jaipur').
        latitude: Latitude coordinate.
        longitude: Longitude coordinate.

    Returns:
        WeatherReport with current weather and daily forecasts, or None if unreachable.
    """
    cache_key = f"weather:{round(latitude, 3)}:{round(longitude, 3)}"
    cached = get_cached(cache_key)
    if cached:
        forecast_items = [
            DailyWeatherForecast(
                date=f["date"],
                max_temp_c=f["max_temp_c"],
                min_temp_c=f["min_temp_c"],
                condition=f["condition"],
                precipitation_prob_pct=f.get("precipitation_prob_pct"),
            )
            for f in cached.get("forecast_days", [])
        ]
        return WeatherReport(
            destination=destination_name,
            latitude=latitude,
            longitude=longitude,
            current_temp_c=cached["current_temp_c"],
            current_windspeed_kmh=cached["current_windspeed_kmh"],
            current_condition=cached["current_condition"],
            forecast_days=forecast_items,
            source="Open-Meteo Forecast API (Cached)",
            is_live=True,
        )

    params = urllib.parse.urlencode({
        "latitude": round(latitude, 4),
        "longitude": round(longitude, 4),
        "current_weather": "true",
        "daily": "temperature_2m_max,temperature_2m_min,weathercode,precipitation_probability_max",
        "timezone": "auto",
    })
    url = f"{OPEN_METEO_BASE_URL}?{params}"

    headers = {"User-Agent": "TripGenie-Travel-Agent/1.0"}

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                current = data.get("current_weather", {})
                curr_temp = current.get("temperature", 0.0)
                curr_wind = current.get("windspeed", 0.0)
                w_code = current.get("weathercode", 0)
                curr_cond = WMO_CODE_MAP.get(w_code, "Partly cloudy")

                daily = data.get("daily", {})
                dates = daily.get("time", [])
                max_temps = daily.get("temperature_2m_max", [])
                min_temps = daily.get("temperature_2m_min", [])
                codes = daily.get("weathercode", [])
                precips = daily.get("precipitation_probability_max", [])

                forecast_items: List[DailyWeatherForecast] = []
                for i in range(min(5, len(dates))):
                    c = WMO_CODE_MAP.get(codes[i] if i < len(codes) else 0, "Fair")
                    p = precips[i] if i < len(precips) else None
                    forecast_items.append(DailyWeatherForecast(
                        date=dates[i],
                        max_temp_c=max_temps[i] if i < len(max_temps) else curr_temp,
                        min_temp_c=min_temps[i] if i < len(min_temps) else curr_temp - 5,
                        condition=c,
                        precipitation_prob_pct=p,
                    ))

                report = WeatherReport(
                    destination=destination_name,
                    latitude=latitude,
                    longitude=longitude,
                    current_temp_c=curr_temp,
                    current_windspeed_kmh=curr_wind,
                    current_condition=curr_cond,
                    forecast_days=forecast_items,
                    source="Open-Meteo Live API",
                    is_live=True,
                )

                # Cache for 1 hour (3600 seconds)
                set_cached(cache_key, report.to_dict(), ttl_seconds=3600)
                return report
    except Exception:
        pass

    return None
