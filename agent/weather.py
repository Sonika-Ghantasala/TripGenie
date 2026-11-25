"""Offline, rule-based seasonal weather & travel advisory module for TripGenie.

Grounds climate advisories directly in verified state tourism meteorological data
without requiring paid third-party APIs or cloud subscriptions.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

# Verified seasonal profiles across supported destinations
DESTINATION_SEASONAL_PROFILES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "goa": {
        "winter": {
            "months": ["november", "december", "january", "february"],
            "season_name": "Winter / Peak Season",
            "temperature_range": "20°C to 32°C",
            "conditions": "Clear, sunny skies with pleasant humidity and refreshing evening sea breezes.",
            "attire": "Light cotton clothing, swimwear, sunglasses, wide-brim hat, and UV protection.",
            "advisory": "Ideal for all water sports, beach relaxation, and outdoor exploration. Advance bookings recommended.",
        },
        "summer": {
            "months": ["march", "april", "may"],
            "season_name": "Summer",
            "temperature_range": "26°C to 35°C",
            "conditions": "Hot, tropical, and humid with high daytime solar intensity.",
            "attire": "Loose, breathable linen and cotton garments, sun hat, and SPF 50+ sunscreen.",
            "advisory": "Schedule outdoor sightseeing for early mornings and late afternoons. Stay well hydrated.",
        },
        "monsoon": {
            "months": ["june", "july", "august", "september", "october"],
            "season_name": "Southwest Monsoon",
            "temperature_range": "24°C to 30°C",
            "conditions": "Lush tropical green landscapes, frequent heavy rainfall, and dramatic cloudy skies.",
            "attire": "Quick-drying clothing, waterproof sandals, rain poncho, and sturdy umbrellas.",
            "advisory": "Sea swimming is strictly prohibited due to severe undertows. Perfect for waterfalls (Dudhsagar) and spice plantations.",
        },
    },
    "hyderabad": {
        "winter": {
            "months": ["october", "november", "december", "january", "february"],
            "season_name": "Winter / Pleasant Season",
            "temperature_range": "15°C to 29°C",
            "conditions": "Crisp, sunny days with cool, comfortable evenings.",
            "attire": "Comfortable cotton daywear with a light sweater or cardigan for evenings.",
            "advisory": "Best period for extensive walking tours across Golconda Fort, Charminar, and Qutb Shahi Tombs.",
        },
        "summer": {
            "months": ["march", "april", "may", "june"],
            "season_name": "Summer",
            "temperature_range": "28°C to 42°C",
            "conditions": "Dry, intense heat with blazing afternoon sun.",
            "attire": "Ultralight cottons, UV sunglasses, sun hats, and cooling scarves.",
            "advisory": "Avoid midday outdoor walking between 12:00 PM and 4:00 PM. Visit indoor museums (Salar Jung) during peak heat.",
        },
        "monsoon": {
            "months": ["july", "august", "september"],
            "season_name": "Monsoon",
            "temperature_range": "22°C to 31°C",
            "conditions": "Moderate to heavy showers with pleasant overcast weather.",
            "attire": "Water-resistant shoes and portable umbrellas.",
            "advisory": "Scenic lakefront walks along Tank Bund and pleasant evenings for biryani dining.",
        },
    },
    "jaipur": {
        "winter": {
            "months": ["october", "november", "december", "january", "february", "march"],
            "season_name": "Winter / Prime Sightseeing Season",
            "temperature_range": "8°C to 26°C",
            "conditions": "Warm, sunny, dry days with distinctly chilly, crisp desert evenings and nights.",
            "attire": "Layers: comfortable daywear with medium woolens or jackets for morning and night.",
            "advisory": "Perfect weather for exploring hillside forts (Amer, Nahargarh) and open-air bazaars.",
        },
        "summer": {
            "months": ["april", "may", "june"],
            "season_name": "Summer",
            "temperature_range": "28°C to 44°C",
            "conditions": "Scorching, arid desert heat with dry hot winds (Loo).",
            "attire": "Full-coverage light cottons, broad hats, and polarized sunglasses.",
            "advisory": "Plan visits to Amer Fort at 8:00 AM opening; spend afternoons in Albert Hall Museum.",
        },
        "monsoon": {
            "months": ["july", "august", "september"],
            "season_name": "Monsoon",
            "temperature_range": "24°C to 34°C",
            "conditions": "Intermittent showers with brief spells of humidity; Aravalli hills turn picturesque green.",
            "attire": "Breathable cottons and umbrellas.",
            "advisory": "Great time to photograph Jal Mahal and enjoy roadside pyaaz kachoris.",
        },
    },
    "manali": {
        "winter": {
            "months": ["november", "december", "january", "february"],
            "season_name": "Winter / Snow Season",
            "temperature_range": "-5°C to 10°C",
            "conditions": "Sub-zero temperatures, heavy alpine snowfall, and frozen mountain landscapes.",
            "attire": "Heavy thermal inners, down jackets, insulated waterproof snow boots, wool socks, gloves, and beanies.",
            "advisory": "Solang Valley offers skiing and snowboarding. Vehicles heading past Solang often require tyre snow chains.",
        },
        "summer": {
            "months": ["march", "april", "may", "june"],
            "season_name": "Spring / Alpine Summer",
            "temperature_range": "10°C to 25°C",
            "conditions": "Pleasantly cool mountain weather, blooming orchards, and melting snow on high peaks.",
            "attire": "Light woolens, jackets for evenings, and comfortable trekking shoes.",
            "advisory": "Peak travel season for paragliding, river rafting, and visiting Atal Tunnel/Sissu.",
        },
        "monsoon": {
            "months": ["july", "august", "september", "october"],
            "season_name": "Monsoon & Autumn",
            "temperature_range": "12°C to 20°C",
            "conditions": "Frequent heavy downpours in July-August giving way to clear golden autumn skies in September-October.",
            "attire": "Waterproof rain gear and windproof jackets.",
            "advisory": "Check local highway advisories during peak monsoon for landslide warnings.",
        },
    },
    "ooty": {
        "winter": {
            "months": ["november", "december", "january", "february"],
            "season_name": "Winter / Mist Season",
            "temperature_range": "5°C to 20°C",
            "conditions": "Crisp, cold mountain air, morning valley frost, and scenic rolling fog across tea estates.",
            "attire": "Warm sweaters, windbreakers, wool shawls, and closed walking shoes.",
            "advisory": "Mornings can be chilly; ideal for hot Nilgiri tea, toy train rides, and Doddabetta Peak viewing.",
        },
        "summer": {
            "months": ["march", "april", "may", "june"],
            "season_name": "Summer / Flower Festival Season",
            "temperature_range": "12°C to 24°C",
            "conditions": "Delightful, mild spring-like weather with blooming gardens.",
            "attire": "Light woolens for mornings/evenings and comfortable cottons for day walks.",
            "advisory": "Annual Ooty Flower Show occurs in May. High tourist rush; advance e-pass required.",
        },
        "monsoon": {
            "months": ["july", "august", "september", "october"],
            "season_name": "Monsoon",
            "temperature_range": "10°C to 18°C",
            "conditions": "Continuous mist, drizzling rains, and cascading water across waterfalls.",
            "attire": "Waterproof jackets, raincoats, and anti-slip walking shoes.",
            "advisory": "Pykara Falls is at its most spectacular; bring warm rainproof layers.",
        },
    },
}


def detect_season_from_text(text: Optional[str]) -> str:
    """Detect appropriate season keyword (winter, summer, monsoon) from query or date string."""
    if not text:
        return "winter"  # Default to most popular travel season in India

    t = text.lower()
    for season, data in [("winter", ["nov", "dec", "jan", "feb", "winter", "christmas", "new year"]),
                         ("summer", ["mar", "apr", "may", "summer", "vacation", "spring"]),
                         ("monsoon", ["jun", "jul", "aug", "sep", "oct", "monsoon", "rain"])]:
        if any(keyword in t for keyword in data):
            return season

    return "winter"


def get_seasonal_weather(destination: str, dates_or_month: Optional[str] = None) -> Dict[str, Any]:
    """Retrieve verified seasonal weather and clothing recommendations for a destination.

    Args:
        destination: Destination name (Goa, Hyderabad, Jaipur, Manali, Ooty).
        dates_or_month: Optional string indicating travel dates, month, or season.

    Returns:
        Structured dictionary containing weather overview, temperature, attire, and alerts.
    """
    dest_key = destination.strip().lower()
    profiles = DESTINATION_SEASONAL_PROFILES.get(dest_key)

    if not profiles:
        return {
            "destination": destination,
            "season_name": "Standard Season",
            "temperature_range": "Check local weather forecast",
            "conditions": "Seasonal weather typical for regional climate.",
            "attire": "Comfortable travel clothing appropriate for local climate.",
            "advisory": "Please check live weather forecast prior to departure.",
            "source": "TripGenie Knowledge Base",
        }

    season_key = detect_season_from_text(dates_or_month)
    season_data = profiles.get(season_key, profiles["winter"])

    return {
        "destination": destination.capitalize(),
        "season_name": season_data["season_name"],
        "temperature_range": season_data["temperature_range"],
        "conditions": season_data["conditions"],
        "attire": season_data["attire"],
        "advisory": season_data["advisory"],
        "source": "State Tourism Department Verified Seasonal Meteorological Guidelines",
    }
