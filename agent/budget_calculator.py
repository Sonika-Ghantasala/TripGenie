"""Deterministic Python budget calculator for TripGenie.

Performs all financial calculations using Python functions rather than asking
the LLM to perform arithmetic, ensuring mathematical accuracy and transparency.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

# Standardized daily per-person food cost by tier (INR)
MEAL_RATES_PER_PERSON_PER_DAY: Dict[str, float] = {
    "budget": 600.0,     # Local eateries, thalis, street food
    "moderate": 1500.0,  # Mid-range cafes and regional dining restaurants
    "luxury": 3500.0,    # Fine-dining and luxury hotel restaurants
}

# Standardized daily group local transit cost by tier (INR)
TRANSIT_RATES_PER_GROUP_PER_DAY: Dict[str, float] = {
    "budget": 600.0,     # Scooter rental or state bus passes
    "moderate": 1600.0,  # Auto-rickshaws and app cabs
    "luxury": 3500.0,    # Dedicated private AC tourist cab
}

# Standardized nightly room rate by tier (INR)
LODGING_RATES_PER_ROOM_PER_NIGHT: Dict[str, float] = {
    "budget": 2000.0,    # Budget guest house or homestay
    "moderate": 4500.0,  # 3-4 star boutique or heritage hotel
    "luxury": 12000.0,   # 5-star luxury resort or heritage palace
}


def calculate_trip_budget(
    selected_attractions: List[Dict[str, Any]],
    num_travelers: int = 2,
    duration_days: int = 3,
    budget_tier: str = "moderate",
) -> Dict[str, Any]:
    """Calculate an itemized, mathematically exact trip budget in INR.

    Args:
        selected_attractions: List of attraction dictionaries with entry_fee_inr.
        num_travelers: Number of people traveling (minimum 1).
        duration_days: Duration of the trip in days (minimum 1).
        budget_tier: One of 'budget', 'moderate', 'luxury'.

    Returns:
        Structured dictionary containing exact line-item breakdowns and grand totals.
    """
    travelers = max(1, num_travelers)
    days = max(1, duration_days)
    tier = budget_tier.lower() if budget_tier.lower() in MEAL_RATES_PER_PERSON_PER_DAY else "moderate"

    # 1. Entry Fees Calculation
    total_entry_fees = 0.0
    known_entry_fees: List[Dict[str, Any]] = []
    unverified_entry_fees: List[str] = []

    for att in selected_attractions:
        name = att.get("name") or att.get("attraction_name", "Attraction")
        fee = att.get("entry_fee_inr")

        if fee is None or (isinstance(fee, (int, float)) and fee < 0):
            unverified_entry_fees.append(name)
        elif fee == 0:
            known_entry_fees.append({
                "attraction": name,
                "fee_per_person": 0.0,
                "total_group_fee": 0.0,
                "note": "Free entry",
            })
        else:
            fee_float = float(fee)
            group_fee = round(fee_float * travelers, 2)
            total_entry_fees += group_fee
            known_entry_fees.append({
                "attraction": name,
                "fee_per_person": fee_float,
                "total_group_fee": group_fee,
                "note": f"₹{int(fee_float)} x {travelers} travelers",
            })

    # 2. Food & Dining Calculation
    daily_meal_rate = MEAL_RATES_PER_PERSON_PER_DAY[tier]
    total_food = round(daily_meal_rate * travelers * days, 2)

    # 3. Local Transportation Calculation
    daily_transit_rate = TRANSIT_RATES_PER_GROUP_PER_DAY[tier]
    total_transit = round(daily_transit_rate * days, 2)

    # 4. Lodging Calculation
    rooms_needed = max(1, math.ceil(travelers / 2))
    nights = max(1, days - 1)
    nightly_room_rate = LODGING_RATES_PER_ROOM_PER_NIGHT[tier]
    total_lodging = round(nightly_room_rate * rooms_needed * nights, 2)

    # 5. Grand Totals
    grand_total = round(total_entry_fees + total_food + total_transit + total_lodging, 2)
    cost_per_person = round(grand_total / travelers, 2)

    return {
        "budget_tier": tier,
        "num_travelers": travelers,
        "duration_days": days,
        "nights": nights,
        "rooms_needed": rooms_needed,
        "currency": "INR",
        "entry_fees": {
            "total_inr": total_entry_fees,
            "known_breakdown": known_entry_fees,
            "unverified_attractions": unverified_entry_fees,
        },
        "food_and_dining": {
            "rate_per_person_day_inr": daily_meal_rate,
            "total_inr": total_food,
            "description": f"₹{int(daily_meal_rate)}/person/day for {travelers} traveler(s) over {days} days",
        },
        "local_transit": {
            "rate_per_group_day_inr": daily_transit_rate,
            "total_inr": total_transit,
            "description": f"₹{int(daily_transit_rate)}/group/day for {days} days",
        },
        "accommodation": {
            "rate_per_room_night_inr": nightly_room_rate,
            "rooms_count": rooms_needed,
            "nights_count": nights,
            "total_inr": total_lodging,
            "description": f"₹{int(nightly_room_rate)}/room/night for {rooms_needed} room(s) over {nights} night(s)",
        },
        "summary": {
            "total_entry_fees_inr": total_entry_fees,
            "total_food_inr": total_food,
            "total_transit_inr": total_transit,
            "total_accommodation_inr": total_lodging,
            "grand_total_inr": grand_total,
            "cost_per_traveler_inr": cost_per_person,
        },
    }
