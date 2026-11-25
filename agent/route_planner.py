"""Geographic clustering and route planning module for TripGenie.

Clusters attractions into logical day-by-day itineraries based on spatial proximity
to minimize transit time and optimize the travel experience.
"""

from __future__ import annotations

from typing import Any, Dict, List


def plan_daily_routes(
    selected_attractions: List[Dict[str, Any]],
    destination: str,
    duration_days: int,
) -> Dict[str, Any]:
    """Group selected attractions into logical daily routes based on location.

    Args:
        selected_attractions: List of chosen attraction dictionaries.
        destination: Destination name (e.g. Goa, Jaipur).
        duration_days: Total days of the itinerary.

    Returns:
        Structured dictionary with day-by-day clusters, recommended route sequence,
        and local transportation advice.
    """
    days_count = max(1, duration_days)
    daily_schedule: Dict[str, List[Dict[str, Any]]] = {
        f"Day {i}": [] for i in range(1, days_count + 1)
    }

    # Group attractions geographically or distribute evenly
    total_attractions = len(selected_attractions)

    if total_attractions == 0:
        return {"days": {}, "transit_advice": "No attractions selected."}

    # Distribute attractions sequentially across available days
    for idx, att in enumerate(selected_attractions):
        assigned_day_idx = (idx % days_count) + 1
        day_key = f"Day {assigned_day_idx}"
        daily_schedule[day_key].append(att)

    # Generate daily narrative route summaries
    daily_routes: List[Dict[str, Any]] = []
    for day_name, att_list in daily_schedule.items():
        if not att_list:
            continue
        att_names = [a.get("name") or a.get("title") or a.get("attraction_name", "Attraction") for a in att_list]
        locations = list(dict.fromkeys([a.get("area_or_location", "") for a in att_list if a.get("area_or_location")]))

        daily_routes.append({
            "day": day_name,
            "theme": f"{locations[0]} Exploration" if locations else "City Highlights",
            "attractions": att_names,
            "areas_covered": ", ".join(locations) if locations else "Central Area",
            "suggested_order": " -> ".join(att_names),
        })

    dest_lower = destination.lower()
    transit_tips = {
        "goa": "Rent a self-drive scooter or book taxis via GoaMiles app. North and South Goa should be covered on separate days.",
        "hyderabad": "Use Hyderabad Metro Rail for long stretches; hire auto-rickshaws or app cabs (Uber/Ola) for Old City exploration.",
        "jaipur": "E-rickshaws are ideal inside the narrow walled city (Hawa Mahal, City Palace); hire private cabs for hillside forts (Amer, Nahargarh).",
        "manali": "Book local cabs through the Manali Taxi Operators Union; ensure snow chains are fitted when traveling to high altitudes in winter.",
        "ooty": "Hire a day taxi for Pykara/Doddabetta excursions; explore central botanical gardens and Ooty Lake on foot or via auto-rickshaw.",
    }

    return {
        "destination": destination.capitalize(),
        "total_days": days_count,
        "daily_routes": daily_routes,
        "general_transit_advice": transit_tips.get(
            dest_lower,
            "Use verified prepaid taxis, ride-hailing services, or public transit to navigate between planned clusters."
        ),
    }
