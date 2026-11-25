"""Test suite for TripGenie LangGraph AI Travel-Planning Agent with External Tools.

Evaluates:
1. Complete End-to-End Itinerary Generation (Goa, 3 Days, Moderate Budget)
   - Integrates Open-Meteo live weather
   - Integrates OpenStreetMap Nominatim geocoding
   - Integrates Project OSRM driving distance and duration
   - Integrates Python Budget Calculator (Verified vs Calculated Estimates)
2. Handling Missing Information (Clarification prompt when destination is omitted)
3. Handling Invalid/Unsupported Destination Requests (Paris -> Supported destinations guide)
4. Itinerary Modification (User requests changes to duration and theme)
"""

from __future__ import annotations

import sys
import time

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from agent import TripGenieAgent


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def test_agent_workflow() -> None:
    print_section("TripGenie Part 7: LangGraph Agent + External Tools Test Suite")
    print("Initializing TripGenieAgent (compiling LangGraph StateGraph)...")

    agent = TripGenieAgent()
    print("LangGraph StateGraph compiled successfully with External Travel Tools!\n")

    # ==========================================================================
    # TEST CASE 1: Missing Information Handling
    # ==========================================================================
    print_section("TEST 1: Missing Information Handling (Omitted Destination)")
    q1 = "I want to plan a 3-day trip for 2 people with a moderate budget."
    print(f"User Query: \"{q1}\"")

    state1 = agent.plan_trip(user_query=q1)
    print(f"Workflow Status: {state1.get('status')}")
    print(f"Missing Fields: {state1.get('missing_fields')}")
    print("Agent Clarification Response:\n")
    print(state1.get("generated_itinerary"))
    assert state1.get("status") == "needs_clarification", "Expected needs_clarification status"

    # ==========================================================================
    # TEST CASE 2: Invalid / Unsupported Destination Handling
    # ==========================================================================
    print_section("TEST 2: Invalid Destination Handling (Unsupported Destination)")
    q2 = "Plan a 4-day trip to Paris for a couple."
    print(f"User Query: \"{q2}\"")

    state2 = agent.plan_trip(user_query=q2)
    print(f"Workflow Status: {state2.get('status')}")
    print("Agent Clarification Response:\n")
    print(state2.get("generated_itinerary"))
    assert state2.get("status") == "invalid_request", "Expected invalid_request status"

    # ==========================================================================
    # TEST CASE 3: Full End-to-End Generation with External Tools (Goa)
    # ==========================================================================
    print_section("TEST 3: Full End-to-End Itinerary with External Travel Tools (Goa, 3 Days)")
    q3 = "Plan a 3-day trip to Goa for 2 travelers interested in history and beaches with a moderate budget."
    print(f"User Query: \"{q3}\"")

    start_time = time.time()
    state3 = agent.plan_trip(user_query=q3)
    elapsed = time.time() - start_time

    print(f"\nExecution Time: {elapsed:.2f}s")
    print(f"Workflow Status: {state3.get('status')}")
    print(f"Destination: {state3.get('destination')}")
    print(f"Coordinates: {state3.get('destination_coordinates')}")

    # Inspect Open-Meteo Weather
    weather = state3.get("weather_information", {})
    print("\n--- External Tool: Open-Meteo Weather Report ---")
    print(f"  * Temperature: {weather.get('current_temperature')} ({weather.get('current_condition')})")
    print(f"  * Windspeed: {weather.get('windspeed')}")
    print(f"  * Attribution: {weather.get('attribution')}")

    # Inspect OSRM Route Legs
    print("\n--- External Tool: Project OSRM Routing & Distance Legs ---")
    route_info = state3.get("route_information", {})
    for r in route_info.get("daily_routes", []):
        print(f"  * {r.get('day')}: {r.get('theme')}")
        for leg in r.get("route_legs", []):
            print(f"      - Leg: {leg['from']} -> {leg['to']}: {leg['distance_km']} km (~{leg['duration_formatted']} driving)")
            print(f"        Attribution: {leg['attribution']}")

    # Inspect Python Budget Calculations
    print("\n--- External Tool: Python Budget Calculator (Verified vs Estimates) ---")
    b_calc = state3.get("budget_calculation", {})
    v_info = b_calc.get("verified_information", {})
    c_est = b_calc.get("calculated_estimates", {})
    print(f"  * Verified Entry Fees: ₹{v_info.get('total_entry_fees_inr', 0):.2f} INR")
    print(f"  * Estimated Food & Dining: ₹{c_est.get('food_and_dining_inr', 0):.2f} INR")
    print(f"  * Estimated Local Transit: ₹{c_est.get('local_transit_inr', 0):.2f} INR")
    print(f"  * Estimated Lodging: ₹{c_est.get('lodging_inr', 0):.2f} INR")
    print(f"  * Grand Total Estimated: ₹{c_est.get('grand_total_inr', 0):.2f} INR")
    print(f"  * Cost Per Person: ₹{c_est.get('cost_per_traveler_inr', 0):.2f} INR")

    print("\n--- Generated Itinerary Preview ---")
    itinerary_lines = state3.get("generated_itinerary", "").split("\n")
    print("\n".join(itinerary_lines[:30]))
    if len(itinerary_lines) > 30:
        print("  ... [Full itinerary continued] ...")

    print("\n--- Validation & Tool Attributions ---")
    print(f"Validation Passed: {state3.get('validation_passed')}")
    for note in state3.get("validation_notes", []):
        print(f"  * {note}")

    print("\nTool Attributions Included in State:")
    for attr in state3.get("tool_attributions", []):
        print(f"  * {attr}")

    assert state3.get("status") == "completed", "Expected completed status"
    assert state3.get("validation_passed") is True, "Expected validation to pass"

    # ==========================================================================
    # TEST CASE 4: Itinerary Modification
    # ==========================================================================
    print_section("TEST 4: Itinerary Modification (Reduce to 2 Days, Focus on Beaches)")
    q4 = "Can you modify this trip to 2 days instead and focus only on relaxing beaches?"
    print(f"Modification Query: \"{q4}\"")

    start_time = time.time()
    state4 = agent.plan_trip(user_query=q4, current_state=state3)
    elapsed = time.time() - start_time

    print(f"\nExecution Time: {elapsed:.2f}s")
    print(f"Workflow Status: {state4.get('status')}")
    print(f"Is Modification: {state4.get('is_modification')}")
    print(f"New Duration: {state4.get('duration_days')} Days")

    new_calc = state4.get("budget_calculation", {}).get("calculated_estimates", {})
    print(f"Recalculated Grand Total: ₹{new_calc.get('grand_total_inr', 0):.2f} INR")

    print("\n--- Modified Itinerary Preview ---")
    mod_lines = state4.get("generated_itinerary", "").split("\n")
    print("\n".join(mod_lines[:25]))

    assert state4.get("duration_days") == 2, "Expected duration to be updated to 2 days"
    assert state4.get("status") == "completed", "Expected completed status on modification"

    print_section("[✓] ALL LANGGRAPH AGENT + EXTERNAL TOOLS TESTS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    test_agent_workflow()
