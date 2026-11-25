"""Document loader module for TripGenie RAG.

Reads destination JSON files and converts destination-level guides and
attractions into structured LangChain Document objects with rich metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

from langchain_core.documents import Document


def _format_destination_guide(data: dict[str, Any], file_path: Path) -> Document:
    """Format destination-level information into a comprehensive document."""
    destination = data.get("destination", "Unknown")
    state = data.get("state_or_region", "")
    country = data.get("country", "India")
    general_info = data.get("general_information", "")

    # Format local foods
    food_lines = []
    for food in data.get("local_food", []):
        food_lines.append(f"- **{food.get('name')}**: {food.get('description')}")
    food_section = "\n".join(food_lines) if food_lines else "None listed."

    # Format transportation
    trans = data.get("transportation_options", {})
    arrival = trans.get("arrival", {})
    airports = ", ".join(arrival.get("airports", [])) or "N/A"
    railway = ", ".join(arrival.get("railway_stations", [])) or "N/A"
    buses = ", ".join(arrival.get("bus_terminals", [])) or "N/A"
    local_transit = "\n".join([f"- {t}" for t in trans.get("local_transit", [])]) or "N/A"

    # Format travel tips
    tips_lines = "\n".join([f"- {tip}" for tip in data.get("travel_tips", [])]) or "None."

    content = f"""# Destination Overview: {destination}, {state}, {country}

## General Information
{general_info}

## Local Culinary Specialties & Cuisine
{food_section}

## How to Arrive & Local Transportation
- **Airports**: {airports}
- **Railway Stations**: {railway}
- **Bus Terminals**: {buses}

### Getting Around Locally:
{local_transit}

## Travel Tips & Local Advice
{tips_lines}
""".strip()

    metadata = {
        "doc_type": "destination_guide",
        "destination": destination,
        "state_or_region": state,
        "country": country,
        "category": "destination_guide",
        "source": str(file_path.resolve()),
    }

    return Document(page_content=content, metadata=metadata)


def _format_attraction(attraction: dict[str, Any], file_path: Path) -> Document:
    """Format a single tourist attraction into a structured document with metadata."""
    name = attraction.get("name", "Unknown Attraction")
    destination = attraction.get("destination", "Unknown")
    area = attraction.get("area_or_location", "")
    category = str(attraction.get("category", "attraction")).lower()
    description = attraction.get("description", "")
    interests = attraction.get("visitor_interests", [])
    duration = attraction.get("estimated_visit_duration", "Not specified")
    fee = attraction.get("entry_fee_inr")
    hours = attraction.get("opening_hours")
    transport = attraction.get("transportation_information", "")
    budget = str(attraction.get("budget_category", "budget")).lower()
    source_url = attraction.get("source_url", "")
    status = attraction.get("verification_status", "verified")

    fee_str = f"₹{fee} INR" if fee is not None and fee > 0 else ("Free entry" if fee == 0 else "Variable / Not reliably known")
    hours_str = hours if hours is not None else "Not specified / Varies seasonally"
    interests_str = ", ".join(interests) if isinstance(interests, list) else str(interests)

    content = f"""# Tourist Attraction: {name}
Destination: {destination} ({area})
Category: {category}
Visitor Interests: {interests_str}
Estimated Duration: {duration}
Entry Fee: {fee_str}
Opening Hours: {hours_str}
Budget Category: {budget}

## Description
{description}

## Transportation & How to Reach
{transport}

Source: {source_url}
Verification Status: {status}
""".strip()

    metadata = {
        "doc_type": "attraction",
        "attraction_id": str(attraction.get("attraction_id", "")),
        "name": name,
        "attraction_name": name,
        "destination": destination,
        "area_or_location": area,
        "category": category,
        "budget_category": budget,
        "entry_fee_inr": float(fee) if fee is not None else -1.0,
        "opening_hours": str(hours or "Not specified"),
        "estimated_visit_duration": str(duration),
        "visitor_interests": interests_str,
        "source_url": str(source_url),
        "last_verified": str(attraction.get("last_verified", "")),
        "verification_status": str(status),
        "source": str(file_path.resolve()),
    }

    return Document(page_content=content, metadata=metadata)


def load_destination_file(file_path: str | Path) -> List[Document]:
    """Load and parse a single destination JSON file into LangChain Documents."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Destination JSON file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs: List[Document] = []

    # 1. Destination Guide Document
    guide_doc = _format_destination_guide(data, path)
    docs.append(guide_doc)

    # 2. Attraction Documents
    for att in data.get("attractions", []):
        att_doc = _format_attraction(att, path)
        docs.append(att_doc)

    return docs


def load_all_destinations(data_dir: str | Path = "data/destinations") -> List[Document]:
    """Automatically find and parse all destination JSON files in a directory."""
    directory = Path(data_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Destinations directory not found: {directory}")

    json_files = sorted(directory.glob("*.json"))
    if not json_files:
        raise ValueError(f"No JSON files found in {directory}")

    all_docs: List[Document] = []
    for json_file in json_files:
        docs = load_destination_file(json_file)
        all_docs.extend(docs)

    return all_docs
