"""Workflow node implementations for the TripGenie LangGraph agent.

Integrates:
- ChromaDB Travel RAG retrieval
- OpenStreetMap Nominatim Geocoding
- Open-Meteo Weather API
- Project OSRM Routing Service
- Deterministic Python Budget Calculator
- Ollama Qwen2.5 3B local LLM
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag.embeddings import get_embedding_model
from rag.retriever import TripGenieRetriever
from rag.vector_store import load_vector_store
from llm.ollama_client import get_ollama_llm

from tools.geocoding import (
    NOMINATIM_ATTRIBUTION,
    geocode_location,
)
from tools.weather import (
    OPEN_METEO_ATTRIBUTION,
    get_weather,
)
from tools.routing import (
    OSRM_ATTRIBUTION,
    calculate_route,
)
from tools.budget import (
    calculate_budget,
)

from .state import TravelPlanningState
from .weather import get_seasonal_weather
from .route_planner import plan_daily_routes

SUPPORTED_DESTINATIONS = {
    "goa": "Goa",
    "hyderabad": "Hyderabad",
    "jaipur": "Jaipur",
    "manali": "Manali",
    "ooty": "Ooty",
}


# ==============================================================================
# Helper Parsing Functions
# ==============================================================================

def extract_destination(query: str) -> Optional[str]:
    """Identify if a supported destination is present in the query."""
    q_lower = query.lower()
    for key, name in SUPPORTED_DESTINATIONS.items():
        if re.search(rf"\b{key}\b", q_lower):
            return name
    return None


def extract_unsupported_destination(query: str) -> Optional[str]:
    """Detect if an obvious non-supported destination is requested."""
    common_other_cities = [
        "paris", "london", "new york", "tokyo", "rome", "dubai", "singapore",
        "bangkok", "mumbai", "delhi", "bengaluru", "bangalore", "kolkata",
        "chennai", "kerala", "kashmir", "ladakh", "agra", "shimla", "rishikesh"
    ]
    q_lower = query.lower()
    for city in common_other_cities:
        if re.search(rf"\b{city}\b", q_lower):
            return city.capitalize()
    return None


def extract_duration(query: str, current_days: int = 3) -> int:
    """Extract trip duration in days using regex pattern matching."""
    q_lower = query.lower()
    match = re.search(r"\b(\d+)\s*(?:-| )*(?:day|days)\b", q_lower)
    if match:
        return max(1, min(14, int(match.group(1))))

    if "weekend" in q_lower:
        return 2
    if "week" in q_lower:
        return 7

    return current_days or 3


def extract_travelers(query: str, current_travelers: int = 2) -> int:
    """Extract number of travelers."""
    q_lower = query.lower()
    match = re.search(r"\b(\d+)\s*(?:people|persons|travelers|friends|adults)\b", q_lower)
    if match:
        return max(1, min(20, int(match.group(1))))

    if "solo" in q_lower or "alone" in q_lower or "myself" in q_lower:
        return 1
    if "couple" in q_lower or "partner" in q_lower or "honeymoon" in q_lower:
        return 2
    if "family of 4" in q_lower or "family of four" in q_lower:
        return 4
    if "family of 3" in q_lower or "family of three" in q_lower:
        return 3

    return current_travelers or 2


def extract_budget_tier(query: str, current_tier: str = "moderate") -> str:
    """Extract budget tier ('budget', 'moderate', 'luxury')."""
    q_lower = query.lower()
    # Check luxury and moderate first so phrases like "switch budget to luxury" resolve correctly
    if any(k in q_lower for k in ["luxury", "5 star", "five star", "premium", "luxurious", "expensive"]):
        return "luxury"
    if any(k in q_lower for k in ["moderate", "medium", "standard", "normal"]):
        return "moderate"
    if any(k in q_lower for k in ["cheap", "low cost", "pocket friendly", "affordable", "backpacking", "budget-friendly", "on a budget"]):
        return "budget"
    if re.search(r"\bbudget\b", q_lower) and not any(k in q_lower for k in ["luxury", "moderate"]):
        return "budget"

    return current_tier or "moderate"


def extract_interests(query: str, current_interests: Optional[List[str]] = None) -> List[str]:
    """Extract visitor interest tags from query."""
    q_lower = query.lower()
    interests = set(current_interests or [])
    keywords_map = {
        "history": ["history", "historical", "heritage", "fort", "palace", "monument", "ancient"],
        "nature": ["nature", "scenic", "view", "greenery", "hills", "mountain", "valley", "lake", "waterfall"],
        "beach": ["beach", "sea", "coastal", "ocean", "sand", "coast"],
        "adventure": ["adventure", "trek", "trekking", "water sports", "paragliding", "skiing"],
        "food": ["food", "cuisine", "dishes", "eating", "culinary", "specialties"],
        "religious": ["religious", "spiritual", "temple", "church", "cathedral", "shrine", "monastery"],
        "relaxation": ["relax", "peaceful", "quiet", "leisure", "unwind", "calm"],
    }

    for tag, keywords in keywords_map.items():
        if any(k in q_lower for k in keywords):
            interests.add(tag)

    return list(interests) if interests else ["general sightseeing"]


# ==============================================================================
# Workflow Nodes
# ==============================================================================

def understand_request(state: TravelPlanningState) -> Dict[str, Any]:
    """Node 1: Extract intent, validate destination, and detect modification requests."""
    query = state.get("user_query", "").strip()
    is_mod = state.get("is_modification", False)

    mod_keywords = [
        "change", "modify", "update", "instead", "rather", "remove", "add",
        "switch", "make", "reduce", "extend", "focus", "adjust", "convert",
        "shorten", "lengthen", "replace"
    ]
    if (
        any(w in query.lower() for w in mod_keywords)
        or state.get("status") == "completed"
        or (state.get("destination") and state.get("generated_itinerary"))
    ):
        is_mod = True

    dest = extract_destination(query) or state.get("destination")
    unsupported = extract_unsupported_destination(query)

    if unsupported and not dest:
        supported_list = ", ".join(SUPPORTED_DESTINATIONS.values())
        return {
            "status": "invalid_request",
            "destination": None,
            "clarification_message": (
                f"TripGenie currently specializes in verified Indian destinations: {supported_list}.\n"
                f"We do not yet have verified records for '{unsupported}'. "
                f"Please choose one of our supported destinations to generate a complete itinerary."
            ),
        }

    if not dest:
        supported_list = ", ".join(SUPPORTED_DESTINATIONS.values())
        return {
            "status": "needs_clarification",
            "destination": None,
            "clarification_message": (
                f"I'd be thrilled to help plan your trip! Which destination would you like to explore?\n"
                f"TripGenie currently features complete, verified travel guides for: {supported_list}."
            ),
            "missing_fields": ["destination"],
        }

    duration = extract_duration(query, current_days=state.get("duration_days", 3))
    travelers = extract_travelers(query, current_travelers=state.get("num_travelers", 2))
    budget = extract_budget_tier(query, current_tier=state.get("budget_tier", "moderate"))
    interests = extract_interests(query, current_interests=state.get("interests", []))

    return {
        "status": "in_progress",
        "destination": dest,
        "duration_days": duration,
        "num_travelers": travelers,
        "budget_tier": budget,
        "interests": interests,
        "is_modification": is_mod,
        "missing_fields": [],
        "clarification_message": None,
    }


def retrieve_context(state: TravelPlanningState) -> Dict[str, Any]:
    """Node 2: Retrieve travel documents from ChromaDB, geocode destination, and fetch weather from Open-Meteo."""
    dest = state.get("destination", "Goa")
    interests = state.get("interests", ["general sightseeing"])
    travel_dates = state.get("travel_dates")

    # 1. Connect to ChromaDB Vector Store
    embeddings = get_embedding_model()
    vector_store = load_vector_store(embeddings=embeddings)
    retriever = TripGenieRetriever(vector_store=vector_store)

    # 2. Retrieve Destination Guide Overview
    guide_results = retriever.retrieve(
        query=f"{dest} travel guide overview, local food, transportation, travel tips",
        top_k=2,
        destination=dest,
    )

    # 3. Retrieve Attractions matching Interests
    interests_str = " ".join(interests)
    attraction_results = retriever.retrieve(
        query=f"Best attractions for {interests_str} in {dest}",
        top_k=8,
        destination=dest,
    )

    retrieved_docs: List[Dict[str, Any]] = []
    seen_ids = set()

    for r in guide_results + attraction_results:
        aid = r.metadata.get("attraction_id") or r.metadata.get("destination")
        if aid not in seen_ids:
            seen_ids.add(aid)
            retrieved_docs.append({
                "title": r.attraction_name or r.metadata.get("destination"),
                "category": r.category,
                "destination": r.destination,
                "area_or_location": r.area_or_location,
                "entry_fee_inr": r.entry_fee_inr,
                "opening_hours": r.opening_hours,
                "source_url": r.source_url,
                "score": r.score,
                "text": r.text,
                "metadata": r.metadata,
            })

    # 4. Geocoding Tool: Resolve destination coordinates via OpenStreetMap Nominatim
    geo_res = geocode_location(dest)
    dest_coords = None
    if geo_res:
        dest_coords = {"latitude": geo_res.latitude, "longitude": geo_res.longitude}

    # 5. Weather Tool: Open-Meteo API
    weather_dict = {}
    seasonal_profile = get_seasonal_weather(destination=dest, dates_or_month=travel_dates)

    if dest_coords:
        live_weather = get_weather(
            destination_name=dest,
            latitude=dest_coords["latitude"],
            longitude=dest_coords["longitude"],
        )
        if live_weather:
            w_data = live_weather.to_dict()
            weather_dict = {
                "destination": dest,
                "is_live_open_meteo": True,
                "current_temperature": f"{live_weather.current_temp_c}°C",
                "current_condition": live_weather.current_condition,
                "windspeed": f"{live_weather.current_windspeed_kmh} km/h",
                "forecast_days": [
                    f"{f.date}: {f.min_temp_c}°C to {f.max_temp_c}°C ({f.condition})"
                    for f in live_weather.forecast_days[:3]
                ],
                "seasonal_context": seasonal_profile.get("season_name"),
                "attire": seasonal_profile.get("attire"),
                "advisory": seasonal_profile.get("advisory"),
                "attribution": OPEN_METEO_ATTRIBUTION,
            }

    if not weather_dict:
        # Fallback to verified seasonal climate profile
        weather_dict = {
            "destination": dest,
            "is_live_open_meteo": False,
            "current_temperature": seasonal_profile.get("temperature_range"),
            "current_condition": seasonal_profile.get("conditions"),
            "forecast_days": ["Refer to regional seasonal pattern"],
            "seasonal_context": seasonal_profile.get("season_name"),
            "attire": seasonal_profile.get("attire"),
            "advisory": seasonal_profile.get("advisory"),
            "attribution": "TripGenie Verified Regional Seasonal Guidelines (Open-Meteo Offline Fallback)",
        }

    return {
        "retrieved_travel_information": retrieved_docs,
        "destination_coordinates": dest_coords,
        "weather_information": weather_dict,
    }


def select_attractions(state: TravelPlanningState) -> Dict[str, Any]:
    """Node 3: Filter attractions, cluster geographically, and calculate OSRM driving routes."""
    retrieved = state.get("retrieved_travel_information", [])
    duration = state.get("duration_days", 3)
    dest = state.get("destination", "Goa")
    interests = [i.lower() for i in state.get("interests", [])]

    attractions = [
        d for d in retrieved
        if d.get("metadata", {}).get("doc_type") == "attraction"
    ]

    def get_match_score(att):
        score = att.get("score", 0.0)
        cat = str(att.get("category", "")).lower()
        text = att.get("text", "").lower()
        for interest in interests:
            if interest in cat or interest in text:
                score += 0.2
        return score

    sorted_attractions = sorted(attractions, key=get_match_score, reverse=True)
    target_count = min(len(sorted_attractions), max(2, duration * 2))
    selected = sorted_attractions[:target_count]

    # Geocluster routes
    base_routes = plan_daily_routes(
        selected_attractions=selected,
        destination=dest,
        duration_days=duration,
    )

    # 4. Routing Tool: Calculate OSRM driving distance & duration for daily legs
    enhanced_daily_routes = []
    dest_coords = state.get("destination_coordinates") or {"latitude": 15.4989, "longitude": 73.8282}

    for day_route in base_routes.get("daily_routes", []):
        att_names = day_route.get("attractions", [])
        legs = []

        if len(att_names) >= 2:
            name1 = att_names[0]
            name2 = att_names[1]

            geo1 = geocode_location(f"{name1}, {dest}")
            geo2 = geocode_location(f"{name2}, {dest}")

            lat1 = geo1.latitude if geo1 else dest_coords["latitude"]
            lon1 = geo1.longitude if geo1 else dest_coords["longitude"]
            lat2 = geo2.latitude if geo2 else dest_coords["latitude"] + 0.04
            lon2 = geo2.longitude if geo2 else dest_coords["longitude"] + 0.04

            route_est = calculate_route(name1, lat1, lon1, name2, lat2, lon2)
            legs.append({
                "from": name1,
                "to": name2,
                "distance_km": route_est.distance_km,
                "duration_formatted": route_est.duration_formatted,
                "source": route_est.source,
                "attribution": route_est.attribution,
            })

        day_copy = dict(day_route)
        day_copy["route_legs"] = legs
        enhanced_daily_routes.append(day_copy)

    base_routes["daily_routes"] = enhanced_daily_routes

    return {
        "selected_attractions": selected,
        "route_information": base_routes,
    }


def estimate_budget(state: TravelPlanningState) -> Dict[str, Any]:
    """Node 4: Perform deterministic financial calculations via tools.budget."""
    selected = state.get("selected_attractions", [])
    travelers = state.get("num_travelers", 2)
    duration = state.get("duration_days", 3)
    tier = state.get("budget_tier", "moderate")

    budget_rep = calculate_budget(
        selected_attractions=selected,
        num_travelers=travelers,
        duration_days=duration,
        budget_tier=tier,
    )

    return {
        "budget_calculation": budget_rep.to_dict(),
    }


def generate_itinerary(state: TravelPlanningState) -> Dict[str, Any]:
    """Node 5: Invoke local Ollama Qwen2.5 3B with external tool data and strict grounding."""
    dest = state.get("destination", "Goa")
    duration = state.get("duration_days", 3)
    travelers = state.get("num_travelers", 2)
    tier = state.get("budget_tier", "moderate")
    interests = ", ".join(state.get("interests", []))
    weather = state.get("weather_information", {})
    route_info = state.get("route_information", {})
    budget = state.get("budget_calculation", {})
    is_mod = state.get("is_modification", False)

    # Format selected attractions details
    selected = state.get("selected_attractions", [])
    attractions_text_list = []
    source_urls = []

    for idx, att in enumerate(selected, start=1):
        name = att.get("title")
        area = att.get("area_or_location", "N/A")
        fee = att.get("entry_fee_inr")
        fee_str = f"₹{int(fee)} INR" if fee is not None and fee > 0 else ("Free entry" if fee == 0 else "Unavailable / Not specified in verified records")
        hours = att.get("opening_hours") or "Not specified / Unavailable"
        url = att.get("source_url")
        if url and url not in source_urls and url != "N/A":
            source_urls.append(url)

        attractions_text_list.append(
            f"{idx}. {name} ({area})\n"
            f"   - Category: {att.get('category')}\n"
            f"   - Verified Entry Fee: {fee_str}\n"
            f"   - Opening Hours: {hours}\n"
            f"   - Official Source: {url}"
        )

    attractions_context = "\n".join(attractions_text_list)

    # Format Python-calculated budget breakdown (separating verified vs estimated)
    v_info = budget.get("verified_information", {})
    c_est = budget.get("calculated_estimates", {})

    budget_context = f"""
1. VERIFIED MONUMENT FEES (from Department Records):
   - Total Admission Fees: ₹{int(v_info.get('total_entry_fees_inr', 0))} INR
   - Unverified Admission Fees (Flagged): {', '.join(v_info.get('unverified_attractions', [])) or 'None'}

2. CALCULATED ESTIMATES (based on standard regional rates for {tier.capitalize()} tier):
   - Estimated Food & Dining: ₹{int(c_est.get('food_and_dining_inr', 0))} INR ({travelers} travelers x {duration} days)
   - Estimated Local Transit: ₹{int(c_est.get('local_transit_inr', 0))} INR ({duration} days)
   - Estimated Lodging: ₹{int(c_est.get('lodging_inr', 0))} INR ({budget.get('rooms', 1)} rooms x {budget.get('nights', 1)} nights)
   - GRAND TOTAL ESTIMATED: ₹{int(c_est.get('grand_total_inr', 0))} INR (approx. ₹{int(c_est.get('cost_per_traveler_inr', 0))} INR per traveler)
""".strip()

    # Route clusters and OSRM transit legs
    daily_routes = route_info.get("daily_routes", [])
    routes_text_lines = []
    for r in daily_routes:
        line = f"- {r.get('day')}: {r.get('theme')} ({r.get('suggested_order')})"
        for leg in r.get("route_legs", []):
            line += f"\n    * Transit Leg: {leg['from']} -> {leg['to']}: {leg['distance_km']} km (~{leg['duration_formatted']} driving via OSRM)"
        routes_text_lines.append(line)
    routes_context = "\n".join(routes_text_lines)

    # Weather details (Open-Meteo)
    weather_summary = f"""
- Destination: {weather.get('destination')}
- Current Temperature: {weather.get('current_temperature')} ({weather.get('current_condition', 'Clear')})
- Wind Speed: {weather.get('windspeed', 'Normal')}
- Seasonal Climate: {weather.get('seasonal_context')}
- Attire Advice: {weather.get('attire')}
- Travel Advisory: {weather.get('advisory')}
- Weather Attribution: {weather.get('attribution', OPEN_METEO_ATTRIBUTION)}
""".strip()

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are TripGenie, an expert AI Travel Planner.
Your task is to generate a personalized, day-by-day travel itinerary using the verified facts, external tool calculations, and official sources provided to you.

STRICT ACCURACY RULES:
1. USE EXACT FIGURES: Use the EXACT Python-calculated financial figures below. Clearly distinguish between VERIFIED admission fees and CALCULATED estimates for dining, transit, and lodging.
2. USE REAL ROUTE METRICS: Incorporate the OSRM driving distances (km) and driving durations provided for each leg.
3. GROUNDING: Do NOT invent or guess entry fees, opening hours, or weather conditions. State missing details as unavailable.
4. REQUIRED ATTRIBUTIONS: In a dedicated 'Data & Tool Attributions' section at the end, explicitly include:
   - Open-Meteo attribution
   - OpenStreetMap Nominatim attribution
   - Project OSRM attribution
   - Official Tourism Department source URLs
5. STRUCTURE:
   - Trip Overview (Destination, Travelers, Duration, Budget Tier)
   - Live Weather & Attire Advisory
   - Day-by-Day Itinerary (with route sequence, distance, and transit times)
   - Detailed Financial Breakdown (Verified fees vs Calculated estimates)
   - Practical Tips
   - Data & Tool Attributions
"""),
        ("human", """User Query: {user_query}
Modification Mode: {is_mod}

Destination: {destination}
Duration: {duration} Days
Travelers: {travelers}
Interests: {interests}

External Weather Tool (Open-Meteo):
{weather_summary}

Planned Daily Routes & OSRM Distance Legs:
{routes_context}

Selected Attractions Details:
{attractions_context}

Deterministic Python Budget Calculation:
{budget_context}

General Transit Advice:
{transit_advice}

Please generate the complete, engaging, personalized travel itinerary now.
""")
    ])

    tool_attributions = [
        OPEN_METEO_ATTRIBUTION,
        NOMINATIM_ATTRIBUTION,
        OSRM_ATTRIBUTION,
    ]

    try:
        if state.get("fast_mode") or state.get("skip_llm"):
            raise ValueError("Fast mode requested: using deterministic template generator")

        llm = get_ollama_llm(model_name="qwen2.5:3b", temperature=0.2)
        chain = prompt | llm | StrOutputParser()

        itinerary_text = chain.invoke({
            "user_query": state.get("user_query"),
            "is_mod": "Yes (Itinerary Modification)" if is_mod else "No (New Itinerary)",
            "destination": dest,
            "duration": duration,
            "travelers": travelers,
            "interests": interests,
            "weather_summary": weather_summary,
            "routes_context": routes_context,
            "attractions_context": attractions_context,
            "budget_context": budget_context,
            "transit_advice": route_info.get("general_transit_advice", ""),
        })
    except Exception as exc:
        # Build clean structured fallback itinerary grounded strictly in verified data
        fallback_lines = [
            f"### Trip Overview: {dest} ({duration} Days, {travelers} Travelers, {tier.capitalize()} Tier)",
            f"*Interests:* {interests or 'General sightseeing'}",
            f"*Note:* Structured directly from verified State Tourism records and tool calculations (LLM offline/fallback mode active: {exc}).\n",
            "### Live Weather & Travel Advisory",
            weather_summary,
            "\n### Day-by-Day Route Plan",
            routes_context,
            "\n### Selected Verified Attractions",
            attractions_context,
            "\n### Itemized Budget Breakdown",
            budget_context,
            "\n### Transit Guidelines",
            route_info.get("general_transit_advice", "Use verified pre-paid taxis or local transit."),
        ]
        itinerary_text = "\n\n".join(fallback_lines)

    return {
        "generated_itinerary": itinerary_text.strip(),
        "source_urls": source_urls,
        "tool_attributions": tool_attributions,
    }


def validate_itinerary(state: TravelPlanningState) -> Dict[str, Any]:
    """Node 6: Validate the generated itinerary against duration, budget, and tool attributions."""
    itinerary = state.get("generated_itinerary", "")
    duration = state.get("duration_days", 3)
    notes: List[str] = []

    missing_days = []
    for day in range(1, duration + 1):
        if f"Day {day}" not in itinerary:
            missing_days.append(f"Day {day}")

    if missing_days:
        notes.append(f"Notice: Heading for {', '.join(missing_days)} not explicitly tagged.")
    else:
        notes.append(f"Validated: All {duration} days are represented in the itinerary.")

    if "₹" in itinerary or "INR" in itinerary:
        notes.append("Validated: Financial figures (INR) are clearly presented.")

    sources = state.get("source_urls", [])
    if sources:
        notes.append(f"Validated: {len(sources)} official source URLs are linked.")

    # Check for external tool mentions or attributions
    if any(k in itinerary.lower() for k in ["open-meteo", "osrm", "openstreetmap", "attribution"]):
        notes.append("Validated: External tool attributions are included.")

    return {
        "validation_passed": len(missing_days) == 0,
        "validation_notes": notes,
        "status": "completed",
    }


def handle_clarification_or_error(state: TravelPlanningState) -> Dict[str, Any]:
    """Fallback node for missing information or unsupported destination requests."""
    message = state.get("clarification_message", "Please provide more details about your trip.")
    return {
        "generated_itinerary": message,
        "status": state.get("status", "needs_clarification"),
    }
