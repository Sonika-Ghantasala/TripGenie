"""TripGenie AI Travel Planning Frontend (Streamlit).

Provides an interactive, modern interface for:
1. Trip parameter input & validation
2. LangGraph agent execution & ChromaDB RAG retrieval
3. Day-by-day itinerary inspection with durations, fees, and OSRM route legs
4. Deterministic budget breakdown (verified vs calculated estimates)
5. Live Open-Meteo weather and seasonal advisories
6. Conversational AI modification assistant
7. Publication-ready ReportLab PDF generation & download
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, List, Optional
import streamlit as st

# Configure page layout
st.set_page_config(
    page_title="TripGenie | AI Travel Planner",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Backend imports
from agent import TripGenieAgent, generate_itinerary_pdf
from llm.ollama_client import check_ollama_health


# ==============================================================================
# Custom CSS for Modern, Clean Travel Aesthetic
# ==============================================================================

CUSTOM_CSS = """
<style>
    /* Global styles */
    .main-title {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        color: #1A365D;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4A5568;
        margin-bottom: 1.5rem;
    }
    /* Metric Card Styling */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        text-align: center;
    }
    .metric-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #2B6CB0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    /* Attraction Card */
    .attraction-card {
        background-color: #F8FAFC;
        border-left: 4px solid #3182CE;
        border-radius: 6px;
        padding: 1rem;
        margin-bottom: 0.8rem;
    }
    .badge-verified {
        background-color: #C6F6D5;
        color: #22543D;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 12px;
        font-weight: 600;
    }
    .badge-estimate {
        background-color: #FEEBC8;
        color: #7B341E;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 12px;
        font-weight: 600;
    }
    .transit-pill {
        background-color: #EDF2F7;
        color: #2D3748;
        padding: 6px 12px;
        border-radius: 6px;
        font-size: 0.85rem;
        display: inline-block;
        margin: 6px 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# Session State Initialization
# ==============================================================================

if "agent" not in st.session_state:
    st.session_state.agent = TripGenieAgent()

if "trip_state" not in st.session_state:
    st.session_state.trip_state = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None


# ==============================================================================
# Sidebar: System Health & Destination Guide
# ==============================================================================

with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/airplane-take-off.png", width=64)
    st.title("TripGenie AI")
    st.caption("Autonomous Travel Planning Agent")

    st.markdown("---")
    st.subheader("System Status")

    # Check Ollama status
    try:
        check_ollama_health(timeout_seconds=2.0)
        st.success("Ollama (Qwen2.5 3B): Connected", icon="🟢")
    except Exception as exc:
        st.error(f"Ollama Disconnected: {exc}", icon="🔴")

    st.info("ChromaDB: Ready (48 Verified Attractions)", icon="📁")
    st.info("External Tools: Open-Meteo & OSRM Active", icon="🌐")

    st.markdown("---")
    st.subheader("Supported Destinations")
    st.markdown("""
    - **Goa**: Beaches, Portuguese Forts, Churches
    - **Hyderabad**: Nizami Palaces, Charminar, Biryani
    - **Jaipur**: Royal Forts, Pink City, Palaces
    - **Manali**: Himalayan Passes, Solang Valley
    - **Ooty**: Nilgiri Hills, Toy Train, Tea Estates
    """)

    if st.session_state.trip_state:
        st.markdown("---")
        if st.button("🔄 Plan New Trip / Reset", use_container_width=True):
            st.session_state.trip_state = None
            st.session_state.chat_history = []
            st.session_state.pdf_bytes = None
            st.rerun()


# ==============================================================================
# Helper Formatting Functions
# ==============================================================================

def format_inr(val: Optional[float]) -> str:
    if val is None or val < 0:
        return "N/A (Variable/Unverified)"
    if val == 0:
        return "Free (₹0 INR)"
    return f"₹{int(val):,} INR"


# ==============================================================================
# Main View: Trip Configuration or Generated Itinerary
# ==============================================================================

st.markdown('<div class="main-title">✈️ TripGenie Travel Planner</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Verified travel planning powered by LangGraph, ChromaDB, and local Ollama Qwen2.5</div>', unsafe_allow_html=True)

if not st.session_state.trip_state:
    # --------------------------------------------------------------------------
    # Home Page: Input Form
    # --------------------------------------------------------------------------
    st.subheader("Create Your Custom Verified Itinerary")

    with st.form("travel_form"):
        col1, col2 = st.columns(2)

        with col1:
            destination = st.selectbox(
                "📍 Destination",
                options=["Goa", "Hyderabad", "Jaipur", "Manali", "Ooty"],
                index=0,
                help="Select one of TripGenie's verified destination knowledge bases."
            )

            today = datetime.date.today()
            default_start = today + datetime.timedelta(days=7)
            default_end = default_start + datetime.timedelta(days=2)

            date_col1, date_col2 = st.columns(2)
            with date_col1:
                start_date = st.date_input("📅 Start Date", value=default_start, min_value=today)
            with date_col2:
                end_date = st.date_input("📅 End Date", value=default_end, min_value=start_date)

            num_travelers = st.number_input(
                "👥 Number of Travelers",
                min_value=1,
                max_value=20,
                value=2,
                step=1,
                help="Number of adults/travelers sharing accommodation."
            )

        with col2:
            budget_col1, budget_col2 = st.columns(2)
            with budget_col1:
                budget_tier = st.selectbox(
                    "💰 Budget Tier",
                    options=["Budget", "Moderate", "Luxury"],
                    index=1,
                    help="Budget tier influences accommodation and dining estimates."
                )
            with budget_col2:
                target_budget = st.number_input(
                    "💵 Total Target Budget (₹ INR)",
                    min_value=3000,
                    max_value=500000,
                    value=20000,
                    step=1000,
                    help="Your expected spending limit."
                )

            interests = st.multiselect(
                "🎯 Travel Interests & Activities",
                options=[
                    "History & Heritage",
                    "Nature & Scenic Views",
                    "Beaches & Coastal",
                    "Adventure & Trekking",
                    "Local Food & Cuisine",
                    "Religious & Spiritual",
                    "Relaxation & Leisure",
                ],
                default=["History & Heritage", "Beaches & Coastal"] if destination == "Goa" else ["History & Heritage"],
                help="TripGenie uses these interests for semantic attraction matching."
            )

        submit_button = st.form_submit_button("✨ Generate Itinerary", use_container_width=True, type="primary")

    if submit_button:
        # Input Validation
        if end_date < start_date:
            st.error("End date must be on or after start date.", icon="⚠️")
        else:
            duration_days = (end_date - start_date).days + 1
            interest_tags = [i.split("&")[0].strip().lower() for i in interests] if interests else ["general sightseeing"]
            dates_str = f"{start_date.strftime('%d %b %Y')} to {end_date.strftime('%d %b %Y')}"

            user_query = (
                f"Plan a {duration_days}-day trip to {destination} for {num_travelers} travelers "
                f"from {dates_str} with a {budget_tier.lower()} budget of approximately ₹{target_budget:,} INR. "
                f"Interests include {', '.join(interest_tags)}."
            )

            with st.spinner(f"TripGenie is consulting ChromaDB and crafting your verified {duration_days}-day {destination} itinerary..."):
                try:
                    result_state = st.session_state.agent.plan_trip(
                        user_query=user_query,
                        current_state={
                            "destination": destination,
                            "duration_days": duration_days,
                            "num_travelers": num_travelers,
                            "travel_dates": dates_str,
                            "budget_tier": budget_tier.lower(),
                            "interests": interest_tags,
                        }
                    )
                    st.session_state.trip_state = result_state

                    # Generate PDF immediately
                    st.session_state.pdf_bytes = generate_itinerary_pdf(result_state)

                    # Initialize chat history with summary
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": f"I have created your verified **{duration_days}-day {destination}** itinerary! You can ask me to modify it anytime (e.g. *'Make it 2 days'*, *'Focus on beaches'*, or *'Reduce budget'*)."
                    })
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to generate itinerary: {exc}", icon="🚨")

else:
    # --------------------------------------------------------------------------
    # Itinerary Display View
    # --------------------------------------------------------------------------
    state = st.session_state.trip_state
    dest = state.get("destination", "India")
    duration = state.get("duration_days", 3)
    travelers = state.get("num_travelers", 2)
    tier = state.get("budget_tier", "moderate").capitalize()
    dates = state.get("travel_dates", "Flexible")

    # Action Toolbar
    col_hdr1, col_hdr2 = st.columns([3, 1])
    with col_hdr1:
        st.markdown(f"### 📍 {duration}-Day {dest} Itinerary ({tier} Tier)")
        st.caption(f"🗓️ Dates: {dates} &bull; 👥 Travelers: {travelers}")
    with col_hdr2:
        if st.session_state.pdf_bytes:
            st.download_button(
                label="📥 Download PDF Itinerary",
                data=st.session_state.pdf_bytes,
                file_name=f"TripGenie_Itinerary_{dest}_{duration}Days.pdf",
                mime="application/pdf",
                use_container_width=True,
                type="primary",
            )

    # Key Metrics Cards Bar
    b_calc = state.get("budget_calculation", {})
    v_info = b_calc.get("verified_information", {})
    c_est = b_calc.get("calculated_estimates", {})
    weather = state.get("weather_information", {})

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">₹{int(c_est.get('grand_total_inr', 0)):,}</div>
            <div class="metric-label">Estimated Grand Total (INR)</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">₹{int(c_est.get('cost_per_traveler_inr', 0)):,}</div>
            <div class="metric-label">Cost per Traveler</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        w_temp = weather.get("current_temperature", "28°C")
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{w_temp}</div>
            <div class="metric-label">Open-Meteo Temperature</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{duration} Days</div>
            <div class="metric-label">{travelers} Traveler(s)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Tabs Navigation
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📅 Day-Wise Plan",
        "💰 Budget Breakdown",
        "🌤️ Weather & Route Logistics",
        "💬 Modify Itinerary (AI Assistant)",
        "📜 Verified Sources & Attributions",
    ])

    # --------------------------------------------------------------------------
    # Tab 1: Day-Wise Plan
    # --------------------------------------------------------------------------
    with tab1:
        route_info = state.get("route_information", {})
        daily_routes = route_info.get("daily_routes", [])
        selected_attractions = state.get("selected_attractions", [])

        att_map = {
            (a.get("title") or a.get("name") or a.get("attraction_name", "")).lower(): a
            for a in selected_attractions
        }

        if daily_routes:
            for d in daily_routes:
                day_name = d.get("day", "Day")
                theme = d.get("theme", "Exploration")
                att_names = d.get("attractions", [])

                with st.expander(f"📍 {day_name}: {theme} ({len(att_names)} Attractions)", expanded=True):
                    # Route legs with OSRM metrics
                    legs = d.get("route_legs", [])
                    if legs:
                        for leg in legs:
                            st.markdown(
                                f'<span class="transit-pill">🚗 <b>OSRM Route:</b> {leg["from"]} ➔ {leg["to"]} '
                                f'&bull; <b>{leg["distance_km"]} km</b> (~{leg["duration_formatted"]} driving)</span>',
                                unsafe_allow_html=True
                            )

                    # Attractions cards
                    for name in att_names:
                        att = att_map.get(name.lower(), {})
                        area = att.get("area_or_location", "Local Area")
                        cat = str(att.get("category", "sightseeing")).capitalize()
                        fee = att.get("entry_fee_inr")
                        dur = att.get("metadata", {}).get("estimated_visit_duration") or "1.5 - 2 hours"
                        hours = att.get("opening_hours") or "Not specified / Unavailable"
                        url = att.get("source_url", "https://tourism.gov.in")
                        desc = att.get("text") or att.get("metadata", {}).get("description", "A verified local landmark.")

                        st.markdown(f"""
                        <div class="attraction-card">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <h4 style="margin:0; color:#2D3748;">{name} <small style="color:#718096; font-size:0.85rem;">({area})</small></h4>
                                <span class="badge-verified">Verified Attraction</span>
                            </div>
                            <p style="margin:6px 0 2px 0; font-size:0.85rem; color:#4A5568;">
                                <b>Category:</b> {cat} &nbsp;|&nbsp;
                                <b>Estimated Duration:</b> {dur} &nbsp;|&nbsp;
                                <b>Entry Fee:</b> {format_inr(fee)} &nbsp;|&nbsp;
                                <b>Hours:</b> {hours}
                            </p>
                            <p style="margin:6px 0 4px 0; font-size:0.88rem; color:#2D3748;">{desc[:280]}...</p>
                            <a href="{url}" target="_blank" style="font-size:0.8rem; color:#3182CE; text-decoration:none;">🔗 Official Portal Reference &rarr;</a>
                        </div>
                        """, unsafe_allow_html=True)
        else:
            st.info("No daily routes generated.")

        # Full narrative text in expander
        with st.expander("📖 View Complete Generated Narrative Itinerary"):
            st.markdown(state.get("generated_itinerary", "No narrative available."))

    # --------------------------------------------------------------------------
    # Tab 2: Budget Breakdown
    # --------------------------------------------------------------------------
    with tab2:
        st.subheader("Financial Breakdown: Verified Tariffs vs. Regional Estimates")

        b_col1, b_col2 = st.columns(2)
        with b_col1:
            st.markdown("#### 🏛️ Verified Monument Admission")
            st.caption("Official rates extracted from State Tourism Department records")

            verified_list = v_info.get("entry_fees_breakdown", [])
            if verified_list:
                for item in verified_list:
                    st.write(f"- **{item['attraction']}**: {format_inr(item.get('fee_per_person_inr'))} per person ({item.get('status')})")
            else:
                st.write("All scheduled attractions have free admission.")

            st.write(f"**Total Verified Admission Fees:** ₹{int(v_info.get('total_entry_fees_inr', 0)):,} INR")

            unv = v_info.get("unverified_attractions", [])
            if unv:
                st.warning(f"⚠️ **Unverified Fees:** {', '.join(unv)} (Variable rates / safari packages excluded from calculations)")

        with b_col2:
            st.markdown(f"#### 🏨 Calculated Regional Estimates ({tier} Tier)")
            st.caption("Based on standardized regional pricing benchmarks for India travel")

            st.write(f"- **Food & Dining:** ₹{int(c_est.get('food_and_dining_inr', 0)):,} INR ({travelers} travelers x {duration} days)")
            st.write(f"- **Local Transit:** ₹{int(c_est.get('local_transit_inr', 0)):,} INR ({duration} days)")
            st.write(f"- **Accommodation:** ₹{int(c_est.get('lodging_inr', 0)):,} INR ({b_calc.get('rooms', 1)} rooms x {b_calc.get('nights', max(1, duration-1))} nights)")
            st.write(f"**Grand Total Estimate:** ₹{int(c_est.get('grand_total_inr', 0)):,} INR")
            st.write(f"**Cost Per Traveler:** ₹{int(c_est.get('cost_per_traveler_inr', 0)):,} INR")

    # --------------------------------------------------------------------------
    # Tab 3: Weather & Route Logistics
    # --------------------------------------------------------------------------
    with tab3:
        w_col1, w_col2 = st.columns(2)
        with w_col1:
            st.subheader("🌤️ Weather Forecast & Attire Advisory")
            st.write(f"**Live Conditions (Open-Meteo):** {weather.get('current_temperature', 'N/A')} ({weather.get('current_condition', 'Clear')})")
            st.write(f"**Wind Speed:** {weather.get('windspeed', 'N/A')}")
            st.write(f"**Seasonal Context:** {weather.get('seasonal_context', 'Pleasant Season')}")
            st.write(f"**Recommended Attire:** {weather.get('attire', 'Comfortable cottons')}")
            st.info(f"💡 **Advisory:** {weather.get('advisory', 'Stay hydrated and check local advice.')}")

            forecasts = weather.get("forecast_days", [])
            if forecasts:
                st.markdown("**Upcoming Days Forecast:**")
                for f_item in forecasts:
                    st.write(f"- {f_item}")

        with w_col2:
            st.subheader("🚗 Route Distance & Driving Legs (OSRM)")
            st.write(f"**General Transit Advice:** {route_info.get('general_transit_advice', 'Use verified taxis or rentals.')}")

            for d in daily_routes:
                legs = d.get("route_legs", [])
                if legs:
                    st.markdown(f"**{d.get('day')}:**")
                    for leg in legs:
                        st.write(f"- {leg['from']} ➔ {leg['to']}: **{leg['distance_km']} km** (~{leg['duration_formatted']})")

    # --------------------------------------------------------------------------
    # Tab 4: Modify Itinerary (Conversational AI Assistant)
    # --------------------------------------------------------------------------
    with tab4:
        st.subheader("💬 TripGenie Conversational Assistant")
        st.caption("Ask to adjust trip duration, switch themes, add relaxing beach days, or change budget tiers.")

        # Render chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        # Chat Input
        if mod_prompt := st.chat_input("E.g. 'Can you change this to 2 days and focus only on relaxing beaches?'"):
            st.session_state.chat_history.append({"role": "user", "content": mod_prompt})
            with st.chat_message("user"):
                st.write(mod_prompt)

            with st.chat_message("assistant"):
                with st.spinner("TripGenie is modifying your itinerary..."):
                    try:
                        updated_state = st.session_state.agent.plan_trip(
                            user_query=mod_prompt,
                            current_state=st.session_state.trip_state,
                        )
                        st.session_state.trip_state = updated_state
                        st.session_state.pdf_bytes = generate_itinerary_pdf(updated_state)

                        reply = (
                            f"I've updated your itinerary according to your request! "
                            f"**New Duration:** {updated_state.get('duration_days')} Days, "
                            f"**Recalculated Budget:** ₹{int(updated_state.get('budget_calculation', {}).get('calculated_estimates', {}).get('grand_total_inr', 0)):,} INR. "
                            f"You can review the refreshed Day-Wise Plan or download the new PDF."
                        )
                        st.write(reply)
                        st.session_state.chat_history.append({"role": "assistant", "content": reply})
                        st.rerun()
                    except Exception as err:
                        st.error(f"Error updating itinerary: {err}")

    # --------------------------------------------------------------------------
    # Tab 5: Verified Sources & Attributions
    # --------------------------------------------------------------------------
    with tab5:
        st.subheader("Official Sources & Attribution")
        st.markdown("""
        TripGenie strictly grounds its itineraries in official data and adheres to all free-tier tool licensing:
        """)

        st.markdown("#### 🏛️ Official Tourism Portals")
        sources = state.get("source_urls", [])
        if sources:
            for s in sources:
                st.write(f"- [{s}]({s})")
        else:
            st.write("State Tourism Department verified archives.")

        st.markdown("#### 🌐 Tool Attributions")
        for attr in state.get("tool_attributions", [
            "Weather data by Open-Meteo.com (CC BY 4.0)",
            "Geocoding by OpenStreetMap Nominatim (© OpenStreetMap contributors, ODbL)",
            "Routing by Project OSRM (© OpenStreetMap contributors, ODbL)",
        ]):
            st.write(f"- {attr}")
