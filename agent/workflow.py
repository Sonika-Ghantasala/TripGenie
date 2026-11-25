"""LangGraph workflow assembly for the TripGenie AI travel planning agent.

Constructs the StateGraph with conditional routing for missing info and invalid requests,
integrating all deterministic calculation nodes, vector retrieval, and LLM generation.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
from langgraph.graph import END, START, StateGraph

from .nodes import (
    estimate_budget,
    generate_itinerary,
    handle_clarification_or_error,
    retrieve_context,
    select_attractions,
    understand_request,
    validate_itinerary,
)
from .state import TravelPlanningState


def route_after_understanding(state: TravelPlanningState) -> str:
    """Conditional router checking if user query requires clarification or is invalid."""
    status = state.get("status", "")
    if status in ("needs_clarification", "invalid_request"):
        return "handle_clarification_or_error"
    return "retrieve_context"


def create_travel_agent_workflow():
    """Build and compile the LangGraph StateGraph workflow for TripGenie."""
    workflow = StateGraph(TravelPlanningState)

    # 1. Register All Nodes
    workflow.add_node("understand_request", understand_request)
    workflow.add_node("retrieve_context", retrieve_context)
    workflow.add_node("select_attractions", select_attractions)
    workflow.add_node("estimate_budget", estimate_budget)
    workflow.add_node("generate_itinerary", generate_itinerary)
    workflow.add_node("validate_itinerary", validate_itinerary)
    workflow.add_node("handle_clarification_or_error", handle_clarification_or_error)

    # 2. Add Edges & Conditional Routing
    workflow.add_edge(START, "understand_request")

    workflow.add_conditional_edges(
        "understand_request",
        route_after_understanding,
        {
            "handle_clarification_or_error": "handle_clarification_or_error",
            "retrieve_context": "retrieve_context",
        },
    )

    workflow.add_edge("retrieve_context", "select_attractions")
    workflow.add_edge("select_attractions", "estimate_budget")
    workflow.add_edge("estimate_budget", "generate_itinerary")
    workflow.add_edge("generate_itinerary", "validate_itinerary")
    workflow.add_edge("validate_itinerary", END)
    workflow.add_edge("handle_clarification_or_error", END)

    # Compile the graph
    return workflow.compile()


class TripGenieAgent:
    """High-level interface for the TripGenie LangGraph travel planning agent."""

    def __init__(self):
        self.app = create_travel_agent_workflow()

    def plan_trip(
        self,
        user_query: str,
        current_state: Optional[TravelPlanningState] = None,
        **kwargs: Any,
    ) -> TravelPlanningState:
        """Run the travel planning workflow on a new or follow-up modification request.

        Args:
            user_query: Natural language travel request or modification instruction.
            current_state: Optional previous state for itinerary modification.
            **kwargs: Additional parameters (e.g. fast_mode=True, skip_llm=True).

        Returns:
            Updated TravelPlanningState with generated itinerary, budget, and validation.
        """
        initial_state: TravelPlanningState = dict(current_state or {})
        initial_state["user_query"] = user_query
        initial_state.update(kwargs)

        # Execute the LangGraph StateGraph
        final_state = self.app.invoke(initial_state)
        return final_state
