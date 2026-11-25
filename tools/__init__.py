"""TripGenie External Travel Tools Package.

Provides clean, free-tier integrations for:
1. Geocoding (OpenStreetMap Nominatim)
2. Weather (Open-Meteo API)
3. Routing & Distance (Project OSRM)
4. Budget Calculation (Deterministic Python functions)
"""

from .budget import BudgetReport, calculate_budget
from .geocoding import (
    NOMINATIM_ATTRIBUTION,
    GeocodingResult,
    geocode_location,
)
from .routing import (
    OSRM_ATTRIBUTION,
    RouteEstimate,
    calculate_route,
)
from .weather import (
    OPEN_METEO_ATTRIBUTION,
    DailyWeatherForecast,
    WeatherReport,
    get_weather,
)

__all__ = [
    "geocode_location",
    "GeocodingResult",
    "NOMINATIM_ATTRIBUTION",
    "get_weather",
    "WeatherReport",
    "DailyWeatherForecast",
    "OPEN_METEO_ATTRIBUTION",
    "calculate_route",
    "RouteEstimate",
    "OSRM_ATTRIBUTION",
    "calculate_budget",
    "BudgetReport",
]
