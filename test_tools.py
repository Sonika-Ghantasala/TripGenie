"""Independent test suite for TripGenie Part 7 external travel tools.

Tests all four tools independently before integrating with LangGraph:
1. OpenStreetMap Nominatim Geocoding
2. Open-Meteo Weather API
3. Project OSRM Routing Service
4. Deterministic Python Budget Calculator
"""

from __future__ import annotations

import sys
import time

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from tools import (
    NOMINATIM_ATTRIBUTION,
    OPEN_METEO_ATTRIBUTION,
    OSRM_ATTRIBUTION,
    calculate_budget,
    calculate_route,
    geocode_location,
    get_weather,
)


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def main() -> None:
    print_section("TripGenie Part 7: External Tools Independent Test Suite")

    # ==========================================================================
    # TOOL 1: OpenStreetMap Nominatim Geocoding
    # ==========================================================================
    print_section("1. Testing Geocoding Tool (OpenStreetMap Nominatim)")
    loc1 = "Jaipur"
    print(f"Geocoding: '{loc1}'...")
    res1 = geocode_location(loc1)
    assert res1 is not None, f"Failed to geocode {loc1}"
    print(f"  * Display Name: {res1.display_name}")
    print(f"  * Coordinates: ({res1.latitude:.4f}, {res1.longitude:.4f})")
    print(f"  * Source: {res1.source}")
    print(f"  * Attribution: {res1.attribution}")
    assert res1.attribution == NOMINATIM_ATTRIBUTION

    loc2 = "Calangute Beach"
    print(f"\nGeocoding landmark: '{loc2}'...")
    res2 = geocode_location(loc2)
    assert res2 is not None, f"Failed to geocode {loc2}"
    print(f"  * Coordinates: ({res2.latitude:.4f}, {res2.longitude:.4f})")

    # Test invalid location handling
    loc_invalid = "ThisIsANonExistentFakeCityName999XYZ"
    print(f"\nGeocoding invalid location: '{loc_invalid}'...")
    res_inv = geocode_location(loc_invalid)
    print(f"  * Result: {res_inv} (Successfully handled without crashing)")
    assert res_inv is None, "Expected None for invalid location"

    # ==========================================================================
    # TOOL 2: Open-Meteo Weather API
    # ==========================================================================
    print_section("2. Testing Weather Tool (Open-Meteo API)")
    print(f"Fetching weather for {res1.query} ({res1.latitude:.4f}, {res1.longitude:.4f})...")
    weather = get_weather(
        destination_name=res1.query,
        latitude=res1.latitude,
        longitude=res1.longitude,
    )
    assert weather is not None, "Failed to retrieve weather from Open-Meteo"
    print(f"  * Destination: {weather.destination}")
    print(f"  * Current Temperature: {weather.current_temp_c}°C")
    print(f"  * Current Condition: {weather.current_condition}")
    print(f"  * Wind Speed: {weather.current_windspeed_kmh} km/h")
    print(f"  * 5-Day Forecast:")
    for f in weather.forecast_days:
        print(f"      - {f.date}: {f.min_temp_c}°C to {f.max_temp_c}°C ({f.condition})")
    print(f"  * Attribution: {weather.attribution}")
    assert weather.attribution == OPEN_METEO_ATTRIBUTION

    # ==========================================================================
    # TOOL 3: Project OSRM Routing Service
    # ==========================================================================
    print_section("3. Testing Routing Tool (Project OSRM)")
    # Route: Panaji -> Calangute Beach
    panaji_lat, panaji_lon = 15.4989, 73.8282
    calangute_lat, calangute_lon = 15.5439, 73.7553
    print("Calculating driving route: Panaji -> Calangute Beach...")
    route = calculate_route(
        origin_name="Panaji",
        origin_lat=panaji_lat,
        origin_lon=panaji_lon,
        dest_name="Calangute Beach",
        dest_lat=calangute_lat,
        dest_lon=calangute_lon,
    )
    assert route is not None, "Failed to calculate route"
    print(f"  * Route: {route.origin_name} -> {route.destination_name}")
    print(f"  * Distance: {route.distance_km} km")
    print(f"  * Estimated Duration: {route.duration_formatted} ({route.duration_minutes} mins)")
    print(f"  * Source: {route.source}")
    print(f"  * Attribution: {route.attribution}")
    assert route.attribution == OSRM_ATTRIBUTION
    assert route.distance_km > 0

    # ==========================================================================
    # TOOL 4: Deterministic Python Budget Calculator
    # ==========================================================================
    print_section("4. Testing Budget Calculator Tool (Pure Python Arithmetic)")
    mock_attractions = [
        {"name": "Fort Aguada", "entry_fee_inr": 0},
        {"name": "Reis Magos Fort", "entry_fee_inr": 50},
        {"name": "Dudhsagar Jeep Safari", "entry_fee_inr": None},  # unverified
    ]
    budget_rep = calculate_budget(
        selected_attractions=mock_attractions,
        num_travelers=2,
        duration_days=3,
        budget_tier="moderate",
    )
    b_dict = budget_rep.to_dict()
    v_info = b_dict["verified_information"]
    c_est = b_dict["calculated_estimates"]

    print("  * Verified Information (Official Department Records):")
    print(f"      - Verified Entry Fees Total: ₹{v_info['total_entry_fees_inr']:.2f} INR")
    print(f"      - Unverified Attractions (Flagged): {v_info['unverified_attractions']}")
    print("  * Calculated Estimates (Regional Standard Rates):")
    print(f"      - Estimated Food & Dining: ₹{c_est['food_and_dining_inr']:.2f} INR")
    print(f"      - Estimated Local Transit: ₹{c_est['local_transit_inr']:.2f} INR")
    print(f"      - Estimated Lodging: ₹{c_est['lodging_inr']:.2f} INR")
    print(f"      - Grand Total Estimated: ₹{c_est['grand_total_inr']:.2f} INR")
    print(f"      - Cost Per Person: ₹{c_est['cost_per_traveler_inr']:.2f} INR")

    # Verify arithmetic
    # 2 travelers * Reis Magos (50) = 100 entry fees
    assert v_info["total_entry_fees_inr"] == 100.0, "Entry fee math mismatch"
    # Food: 1500 * 2 people * 3 days = 9000
    assert c_est["food_and_dining_inr"] == 9000.0, "Food math mismatch"
    # Transit: 1600 * 3 days = 4800
    assert c_est["local_transit_inr"] == 4800.0, "Transit math mismatch"
    # Lodging: 4500 * 1 room * 2 nights = 9000
    assert c_est["lodging_inr"] == 9000.0, "Lodging math mismatch"
    # Grand total: 100 + 9000 + 4800 + 9000 = 22900
    assert c_est["grand_total_inr"] == 22900.0, "Grand total math mismatch"

    print("\n" + "=" * 80)
    print(" [✓] ALL 4 EXTERNAL TOOLS TESTED AND VERIFIED INDEPENDENTLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
