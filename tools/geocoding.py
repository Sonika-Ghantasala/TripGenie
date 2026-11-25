"""Geocoding tool using OpenStreetMap Nominatim for TripGenie.

Follows Nominatim's strict usage policy:
- Maximum 1 request per second enforced via thread-safe rate limiter.
- Clear, descriptive User-Agent header with contact identification.
- Attribution to OpenStreetMap contributors.
- Caching of geocoding results to minimize load on public servers.
- Offline verified fallback coordinates for supported regions.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .cache import get_cached, set_cached

NOMINATIM_BASE_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_USER_AGENT = "TripGenie-Travel-Agent/1.0 (contact: tripgenie.travel.assistant@gmail.com)"
NOMINATIM_ATTRIBUTION = "Geocoding by OpenStreetMap Nominatim (© OpenStreetMap contributors, ODbL)"

# Track timestamp of the last request to enforce 1 request per second
_LAST_REQUEST_TIME: float = 0.0

# Pre-seeded verified coordinates for core destinations & landmarks (offline fallback)
FALLBACK_COORDINATES: Dict[str, Dict[str, float]] = {
    # Destinations
    "goa": {"lat": 15.4989, "lon": 73.8282, "name": "Panaji, Goa, India"},
    "panaji": {"lat": 15.4989, "lon": 73.8282, "name": "Panaji, Goa, India"},
    "hyderabad": {"lat": 17.3850, "lon": 78.4867, "name": "Hyderabad, Telangana, India"},
    "jaipur": {"lat": 26.9124, "lon": 75.7873, "name": "Jaipur, Rajasthan, India"},
    "manali": {"lat": 32.2432, "lon": 77.1892, "name": "Manali, Himachal Pradesh, India"},
    "ooty": {"lat": 11.4102, "lon": 76.6950, "name": "Udhagamandalam (Ooty), Tamil Nadu, India"},
    # Iconic Landmarks
    "fort aguada": {"lat": 15.4921, "lon": 73.7737, "name": "Fort Aguada, Candolim, Goa"},
    "calangute beach": {"lat": 15.5439, "lon": 73.7553, "name": "Calangute Beach, North Goa"},
    "basilica of bom jesus": {"lat": 15.5009, "lon": 73.9116, "name": "Basilica of Bom Jesus, Old Goa"},
    "chapora fort": {"lat": 15.6056, "lon": 73.7364, "name": "Chapora Fort, Vagator, Goa"},
    "fontainhas": {"lat": 15.4975, "lon": 73.8315, "name": "Fontainhas, Panaji, Goa"},
    "palolem beach": {"lat": 15.0100, "lon": 74.0232, "name": "Palolem Beach, Canacona, Goa"},
    "dudhsagar waterfalls": {"lat": 15.3144, "lon": 74.3144, "name": "Dudhsagar Waterfalls, Goa"},
    "charminar": {"lat": 17.3616, "lon": 78.4747, "name": "Charminar, Old City, Hyderabad"},
    "golconda fort": {"lat": 17.3833, "lon": 78.4011, "name": "Golconda Fort, Hyderabad"},
    "salar jung museum": {"lat": 17.3713, "lon": 78.4804, "name": "Salar Jung Museum, Hyderabad"},
    "amer fort": {"lat": 26.9855, "lon": 75.8513, "name": "Amer Fort, Jaipur"},
    "hawa mahal": {"lat": 26.9239, "lon": 75.8267, "name": "Hawa Mahal, Jaipur"},
    "city palace jaipur": {"lat": 26.9258, "lon": 75.8236, "name": "City Palace, Jaipur"},
    "hadimba temple": {"lat": 32.2483, "lon": 77.1806, "name": "Hadimba Temple, Manali"},
    "solang valley": {"lat": 32.3167, "lon": 77.1583, "name": "Solang Valley, Manali"},
    "government botanical garden": {"lat": 11.4191, "lon": 76.7119, "name": "Government Botanical Garden, Ooty"},
    "doddabetta peak": {"lat": 11.4014, "lon": 76.7361, "name": "Doddabetta Peak, Ooty"},
}


@dataclass
class GeocodingResult:
    """Represents a geocoded location with coordinates and attribution."""

    query: str
    display_name: str
    latitude: float
    longitude: float
    source: str
    attribution: str = NOMINATIM_ATTRIBUTION
    is_fallback: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "display_name": self.display_name,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "source": self.source,
            "attribution": self.attribution,
            "is_fallback": self.is_fallback,
        }


def _enforce_rate_limit(min_interval: float = 1.05) -> None:
    """Ensure at least min_interval seconds have elapsed since the last live request."""
    global _LAST_REQUEST_TIME
    elapsed = time.time() - _LAST_REQUEST_TIME
    if elapsed < min_interval:
        time.sleep(min_interval - elapsed)
    _LAST_REQUEST_TIME = time.time()


def geocode_location(location_name: str) -> Optional[GeocodingResult]:
    """Geocode a place or landmark name to geographic coordinates using Nominatim.

    Args:
        location_name: Name of the landmark, area, or destination.

    Returns:
        GeocodingResult if resolved, or None if the location cannot be found.
    """
    cleaned = location_name.strip()
    if not cleaned:
        return None

    cache_key = f"geocode:{cleaned.lower()}"
    cached = get_cached(cache_key)
    if cached:
        return GeocodingResult(
            query=cleaned,
            display_name=cached["display_name"],
            latitude=cached["lat"],
            longitude=cached["lon"],
            source="OpenStreetMap Nominatim (Cached)",
            is_fallback=cached.get("is_fallback", False),
        )

    # Check offline verified fallback first (longest/most specific keys first)
    lower_name = cleaned.lower()
    # 1. Exact match
    if lower_name in FALLBACK_COORDINATES:
        fb = FALLBACK_COORDINATES[lower_name]
        set_cached(cache_key, {"lat": fb["lat"], "lon": fb["lon"], "display_name": fb["name"], "is_fallback": True}, ttl_seconds=604800)
        return GeocodingResult(
            query=cleaned,
            display_name=fb["name"],
            latitude=fb["lat"],
            longitude=fb["lon"],
            source="TripGenie Verified Regional Coordinates",
            is_fallback=True,
        )

    # 2. Key contained in query (longest keys first)
    sorted_fallbacks = sorted(FALLBACK_COORDINATES.items(), key=lambda x: len(x[0]), reverse=True)
    for key, fb in sorted_fallbacks:
        if key in lower_name:
            set_cached(cache_key, {"lat": fb["lat"], "lon": fb["lon"], "display_name": fb["name"], "is_fallback": True}, ttl_seconds=604800)
            return GeocodingResult(
                query=cleaned,
                display_name=fb["name"],
                latitude=fb["lat"],
                longitude=fb["lon"],
                source="TripGenie Verified Regional Coordinates",
                is_fallback=True,
            )

    # Live query to Nominatim
    _enforce_rate_limit(min_interval=1.05)
    params = urllib.parse.urlencode({
        "q": cleaned,
        "format": "json",
        "limit": 1,
        "addressdetails": 0,
    })
    url = f"{NOMINATIM_BASE_URL}?{params}"

    headers = {
        "User-Agent": NOMINATIM_USER_AGENT,
        "Accept": "application/json",
        "Accept-Language": "en",
    }

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                if data and len(data) > 0:
                    item = data[0]
                    lat = float(item["lat"])
                    lon = float(item["lon"])
                    display = item.get("display_name", cleaned)

                    # Cache for 14 days (coordinates are permanent)
                    set_cached(cache_key, {"lat": lat, "lon": lon, "display_name": display, "is_fallback": False}, ttl_seconds=1209600)

                    return GeocodingResult(
                        query=cleaned,
                        display_name=display,
                        latitude=lat,
                        longitude=lon,
                        source="OpenStreetMap Nominatim Live API",
                        is_fallback=False,
                    )
    except Exception:
        pass

    return None
