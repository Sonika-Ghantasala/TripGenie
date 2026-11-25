"""Routing tool using Project OSRM public service for TripGenie.

Calculates road driving distance (km) and estimated travel duration between
attractions and transit hubs using OpenStreetMap road network data.
Includes caching, offline Haversine fallback, and ODbL attribution.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .cache import get_cached, set_cached

OSRM_BASE_URL = "http://router.project-osrm.org/route/v1/driving"
OSRM_ATTRIBUTION = "Routing by Project OSRM (© OpenStreetMap contributors, ODbL)"


@dataclass
class RouteEstimate:
    """Represents a calculated driving route between two points."""

    origin_name: str
    destination_name: str
    distance_km: float
    duration_minutes: int
    duration_formatted: str
    source: str
    attribution: str = OSRM_ATTRIBUTION
    is_live_osrm: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "origin": self.origin_name,
            "destination": self.destination_name,
            "distance_km": self.distance_km,
            "duration_minutes": self.duration_minutes,
            "duration_formatted": self.duration_formatted,
            "source": self.source,
            "attribution": self.attribution,
            "is_live_osrm": self.is_live_osrm,
        }


def format_duration(minutes: int) -> str:
    """Format minutes into human-readable hours and minutes string."""
    if minutes < 60:
        return f"{minutes} mins"
    hours = minutes // 60
    rem_mins = minutes % 60
    return f"{hours} hr {rem_mins} mins" if rem_mins > 0 else f"{hours} hr"


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance between two geographic coordinates in kilometers."""
    r = 6371.0  # Earth's radius in km
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (math.sin(delta_phi / 2) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c


def calculate_route(
    origin_name: str,
    origin_lat: float,
    origin_lon: float,
    dest_name: str,
    dest_lat: float,
    dest_lon: float,
) -> RouteEstimate:
    """Calculate driving distance and duration between two coordinates using OSRM.

    Args:
        origin_name: Label for origin point.
        origin_lat: Latitude of origin.
        origin_lon: Longitude of origin.
        dest_name: Label for destination point.
        dest_lat: Latitude of destination.
        dest_lon: Longitude of destination.

    Returns:
        RouteEstimate object with distance, duration, and attribution.
    """
    cache_key = f"osrm:{round(origin_lon, 4)},{round(origin_lat, 4)}:{round(dest_lon, 4)},{round(dest_lat, 4)}"
    cached = get_cached(cache_key)
    if cached:
        return RouteEstimate(
            origin_name=origin_name,
            destination_name=dest_name,
            distance_km=cached["distance_km"],
            duration_minutes=cached["duration_minutes"],
            duration_formatted=format_duration(cached["duration_minutes"]),
            source="Project OSRM Routing (Cached)",
            is_live_osrm=cached.get("is_live_osrm", True),
        )

    # Note: OSRM expects coordinates in {longitude},{latitude} order!
    url = f"{OSRM_BASE_URL}/{origin_lon:.5f},{origin_lat:.5f};{dest_lon:.5f},{dest_lat:.5f}?overview=false"
    headers = {"User-Agent": "TripGenie-Travel-Agent/1.0"}

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                routes = data.get("routes", [])
                if routes and len(routes) > 0:
                    r = routes[0]
                    dist_meters = float(r.get("distance", 0.0))
                    dur_seconds = float(r.get("duration", 0.0))

                    dist_km = round(dist_meters / 1000.0, 1)
                    dur_mins = max(1, round(dur_seconds / 60.0))

                    est = RouteEstimate(
                        origin_name=origin_name,
                        destination_name=dest_name,
                        distance_km=dist_km,
                        duration_minutes=dur_mins,
                        duration_formatted=format_duration(dur_mins),
                        source="Project OSRM Live Road Network",
                        is_live_osrm=True,
                    )
                    set_cached(cache_key, est.to_dict(), ttl_seconds=604800)  # 7 days
                    return est
    except Exception:
        pass

    # Offline fallback: Haversine distance with 1.35x road curvature factor
    air_dist = haversine_distance_km(origin_lat, origin_lon, dest_lat, dest_lon)
    road_est_km = round(air_dist * 1.35, 1)
    # Assume 35 km/h average speed in urban/hilly Indian routes
    est_mins = max(5, round((road_est_km / 35.0) * 60))

    fallback = RouteEstimate(
        origin_name=origin_name,
        destination_name=dest_name,
        distance_km=road_est_km,
        duration_minutes=est_mins,
        duration_formatted=format_duration(est_mins),
        source="TripGenie Estimated Road Factor (OSRM Offline Fallback)",
        is_live_osrm=False,
    )
    return fallback
