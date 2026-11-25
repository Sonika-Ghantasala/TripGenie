"""Deterministic Python budget calculator tool for TripGenie.

Performs all financial calculations using Python functions, clearly distinguishing
between verified information (e.g. official monument entry fees) and calculated
estimates (food, local transit, and lodging).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

# Standardized daily per-person meal estimates (INR)
DAILY_MEAL_ESTIMATES: Dict[str, float] = {
    "budget": 600.0,     # Local thalis, beach shacks, street food
    "moderate": 1500.0,  # Mid-range restaurants, cafes, regional dining
    "luxury": 3500.0,    # Premium restaurants, fine dining
}

# Standardized daily group transit estimates (INR)
DAILY_TRANSIT_ESTIMATES: Dict[str, float] = {
    "budget": 600.0,     # Self-drive two-wheeler or local bus
    "moderate": 1600.0,  # Auto-rickshaws, shared taxis, app cabs
    "luxury": 3500.0,    # Dedicated private AC tourist taxi / chauffeur
}

# Standardized nightly room rates (INR)
NIGHTLY_LODGING_ESTIMATES: Dict[str, float] = {
    "budget": 2000.0,    # Homestays, budget hotels
    "moderate": 4500.0,  # 3-4 star boutique or heritage hotels
    "luxury": 12000.0,   # 5-star luxury resorts or heritage palaces
}


@dataclass
class BudgetReport:
    """Structured budget report distinguishing verified data from calculated estimates."""

    num_travelers: int
    duration_days: int
    nights: int
    rooms: int
    budget_tier: str
    verified_entry_fees_total: float
    verified_fees_breakdown: List[Dict[str, Any]]
    unverified_attractions: List[str]
    estimated_food_total: float
    estimated_transit_total: float
    estimated_lodging_total: float
    grand_total_estimated: float
    cost_per_person: float
    currency: str = "INR"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_travelers": self.num_travelers,
            "duration_days": self.duration_days,
            "nights": self.nights,
            "rooms": self.rooms,
            "budget_tier": self.budget_tier,
            "verified_information": {
                "total_entry_fees_inr": self.verified_entry_fees_total,
                "entry_fees_breakdown": self.verified_fees_breakdown,
                "unverified_attractions": self.unverified_attractions,
                "note": "Attraction entry fees are verified from official state tourism department records.",
            },
            "calculated_estimates": {
                "food_and_dining_inr": self.estimated_food_total,
                "local_transit_inr": self.estimated_transit_total,
                "lodging_inr": self.estimated_lodging_total,
                "grand_total_inr": self.grand_total_estimated,
                "cost_per_traveler_inr": self.cost_per_person,
                "note": "Dining, transit, and lodging are calculated estimates based on standard regional rates.",
            },
        }


def calculate_budget(
    selected_attractions: List[Dict[str, Any]],
    num_travelers: int = 2,
    duration_days: int = 3,
    budget_tier: str = "moderate",
) -> BudgetReport:
    """Calculate trip budget using pure Python arithmetic.

    Args:
        selected_attractions: List of attractions with entry_fee_inr metadata.
        num_travelers: Number of people (minimum 1).
        duration_days: Total days of trip (minimum 1).
        budget_tier: 'budget', 'moderate', or 'luxury'.

    Returns:
        BudgetReport with itemized lines and transparent distinction between verified and estimated costs.
    """
    travelers = max(1, num_travelers)
    days = max(1, duration_days)
    tier = budget_tier.lower() if budget_tier.lower() in DAILY_MEAL_ESTIMATES else "moderate"

    # 1. Verified Entry Fees
    total_entry_fees = 0.0
    verified_fees: List[Dict[str, Any]] = []
    unverified_names: List[str] = []

    for att in selected_attractions:
        name = att.get("name") or att.get("title") or att.get("attraction_name", "Attraction")
        fee = att.get("entry_fee_inr")

        if fee is None or (isinstance(fee, (int, float)) and fee < 0):
            unverified_names.append(name)
        elif fee == 0:
            verified_fees.append({
                "attraction": name,
                "fee_per_person_inr": 0.0,
                "total_group_fee_inr": 0.0,
                "status": "Verified Free",
            })
        else:
            fee_f = float(fee)
            group_f = round(fee_f * travelers, 2)
            total_entry_fees += group_f
            verified_fees.append({
                "attraction": name,
                "fee_per_person_inr": fee_f,
                "total_group_fee_inr": group_f,
                "status": f"Verified (₹{int(fee_f)} x {travelers})",
            })

    # 2. Calculated Estimates
    food_total = round(DAILY_MEAL_ESTIMATES[tier] * travelers * days, 2)
    transit_total = round(DAILY_TRANSIT_ESTIMATES[tier] * days, 2)

    rooms = max(1, math.ceil(travelers / 2))
    nights = max(1, days - 1)
    lodging_total = round(NIGHTLY_LODGING_ESTIMATES[tier] * rooms * nights, 2)

    grand_total = round(total_entry_fees + food_total + transit_total + lodging_total, 2)
    per_person = round(grand_total / travelers, 2)

    return BudgetReport(
        num_travelers=travelers,
        duration_days=days,
        nights=nights,
        rooms=rooms,
        budget_tier=tier,
        verified_entry_fees_total=total_entry_fees,
        verified_fees_breakdown=verified_fees,
        unverified_attractions=unverified_names,
        estimated_food_total=food_total,
        estimated_transit_total=transit_total,
        estimated_lodging_total=lodging_total,
        grand_total_estimated=grand_total,
        cost_per_person=per_person,
    )
