"""TripGenie Agent State Definition.

Defines the typed dictionary state shared across all LangGraph workflow nodes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict


class TravelPlanningState(TypedDict, total=False):
    """The central state dictionary for the TripGenie LangGraph travel planning agent."""

    # 1. User Input & Intent
    user_query: str
    destination: Optional[str]
    duration_days: int
    travel_dates: Optional[str]
    num_travelers: int
    budget_tier: str  # "budget", "moderate", "luxury"
    interests: List[str]

    # 2. Workflow Control & Modification State
    status: str  # "in_progress", "completed", "needs_clarification", "invalid_request"
    is_modification: bool
    modification_instructions: Optional[str]
    clarification_message: Optional[str]
    missing_fields: List[str]
    fast_mode: bool
    skip_llm: bool

    # 3. Context & Artifacts (RAG + External Tools)
    retrieved_travel_information: List[Dict[str, Any]]
    destination_coordinates: Optional[Dict[str, float]]
    weather_information: Dict[str, Any]
    selected_attractions: List[Dict[str, Any]]
    route_information: Dict[str, Any]
    budget_calculation: Dict[str, Any]
    generated_itinerary: str

    # 4. Validation & Attributions
    validation_passed: bool
    validation_notes: List[str]
    source_urls: List[str]
    tool_attributions: List[str]
