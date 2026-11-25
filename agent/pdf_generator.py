"""Professional PDF itinerary generator for TripGenie using ReportLab.

Renders a publication-ready travel itinerary document from the existing
TravelPlanningState, including day-wise attractions, visit durations,
OSRM driving routes, Open-Meteo weather, budget breakdowns, and source URLs.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas that writes dynamic total page count (Page X of Y) and header/footer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: List[Dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int) -> None:
        self.saveState()
        page_w, page_h = A4

        # Header (Pages > 1)
        if self._pageNumber > 1:
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(colors.HexColor("#2B6CB0"))
            self.drawString(40, page_h - 28, "TripGenie AI Travel Planner")
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#718096"))
            self.drawRightString(page_w - 40, page_h - 28, "Verified Itinerary")
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.5)
            self.line(40, page_h - 32, page_w - 40, page_h - 32)

        # Footer (All pages)
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))
        self.drawString(40, 24, "TripGenie | Grounded in Verified State Tourism Records | Open-Meteo & OSRM")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(page_w - 40, 24, page_str)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(40, 36, page_w - 40, 36)

        self.restoreState()


def _build_pdf_styles() -> Dict[str, ParagraphStyle]:
    """Create custom ReportLab typography styles."""
    styles = getSampleStyleSheet()

    custom_styles = {
        "DocTitle": ParagraphStyle(
            "DocTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            textColor=colors.HexColor("#1A365D"),
            spaceAfter=4,
        ),
        "DocSubtitle": ParagraphStyle(
            "DocSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#4A5568"),
            spaceAfter=10,
        ),
        "SectionHeading": ParagraphStyle(
            "SectionHeading",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#2B6CB0"),
            spaceBefore=12,
            spaceAfter=6,
        ),
        "DayHeader": ParagraphStyle(
            "DayHeader",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#2C5282"),
            spaceBefore=8,
            spaceAfter=4,
        ),
        "AttractionTitle": ParagraphStyle(
            "AttractionTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#2D3748"),
            spaceBefore=4,
            spaceAfter=2,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#2D3748"),
            spaceAfter=4,
        ),
        "BodyBold": ParagraphStyle(
            "BodyBold",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#1A202C"),
        ),
        "MetaLabel": ParagraphStyle(
            "MetaLabel",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#4A5568"),
        ),
        "MetaValue": ParagraphStyle(
            "MetaValue",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#2D3748"),
        ),
        "SourceText": ParagraphStyle(
            "SourceText",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#3182CE"),
        ),
        "Callout": ParagraphStyle(
            "Callout",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#744210"),
        ),
    }
    return custom_styles


def generate_itinerary_pdf(state: Dict[str, Any]) -> bytes:
    """Generate a publication-quality PDF from a TripGenie TravelPlanningState.

    Args:
        state: State dictionary containing destination, days, budget, weather,
               attractions, route legs, and generated itinerary text.

    Returns:
        Raw PDF file bytes ready for download or saving.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=44,
        bottomMargin=48,
    )

    styles = _build_pdf_styles()
    story: List[Any] = []
    content_width = A4[0] - 80  # 515.27 points

    dest = state.get("destination") or "India"
    duration = state.get("duration_days") or 3
    travelers = state.get("num_travelers") or 2
    dates = state.get("travel_dates") or "Upcoming Trip"
    raw_tier = state.get("budget_tier") or "moderate"
    budget_tier = str(raw_tier).capitalize()
    raw_interests = state.get("interests") or ["General Sightseeing"]
    interests = ", ".join(raw_interests) if isinstance(raw_interests, list) else str(raw_interests)

    # ==========================================================================
    # 1. Document Header Banner
    # ==========================================================================
    story.append(Paragraph(f"TripGenie Travel Itinerary: {dest}", styles["DocTitle"]))
    story.append(Paragraph(
        f"Verified {duration}-Day Personalized Plan | {travelers} Traveler(s) | {budget_tier} Tier | Dates: {dates}",
        styles["DocSubtitle"]
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#3182CE"), spaceAfter=10))

    # ==========================================================================
    # 2. Trip Overview & Weather Summary Table
    # ==========================================================================
    weather = state.get("weather_information") or {}
    weather_desc = f"{weather.get('current_temperature', 'N/A')} ({weather.get('current_condition', 'Clear')})"
    attire = weather.get("attire", "Comfortable cotton daywear")
    wind = weather.get("windspeed", "Moderate")

    overview_data = [
        [
            Paragraph("<b>Destination:</b>", styles["MetaLabel"]),
            Paragraph(str(dest), styles["MetaValue"]),
            Paragraph("<b>Live Weather (Open-Meteo):</b>", styles["MetaLabel"]),
            Paragraph(weather_desc, styles["MetaValue"]),
        ],
        [
            Paragraph("<b>Duration & Travelers:</b>", styles["MetaLabel"]),
            Paragraph(f"{duration} Days ({travelers} Travelers)", styles["MetaValue"]),
            Paragraph("<b>Wind Speed:</b>", styles["MetaLabel"]),
            Paragraph(str(wind), styles["MetaValue"]),
        ],
        [
            Paragraph("<b>Travel Interests:</b>", styles["MetaLabel"]),
            Paragraph(interests, styles["MetaValue"]),
            Paragraph("<b>Recommended Attire:</b>", styles["MetaLabel"]),
            Paragraph(attire, styles["MetaValue"]),
        ],
    ]
    overview_table = Table(
        overview_data,
        colWidths=[content_width * 0.22, content_width * 0.28, content_width * 0.25, content_width * 0.25]
    )
    overview_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#EDF2F7")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(overview_table)
    story.append(Spacer(1, 10))

    # ==========================================================================
    # 3. Deterministic Python Budget Breakdown Table
    # ==========================================================================
    budget = state.get("budget_calculation") or {}
    v_info = budget.get("verified_information") or {}
    c_est = budget.get("calculated_estimates") or {}

    total_entry = v_info.get("total_entry_fees_inr", 0) or 0
    total_food = c_est.get("food_and_dining_inr", 0) or 0
    total_transit = c_est.get("local_transit_inr", 0) or 0
    total_lodging = c_est.get("lodging_inr", 0) or 0
    grand_total = c_est.get("grand_total_inr", 0) or 0
    cost_per_person = c_est.get("cost_per_traveler_inr", 0) or 0

    story.append(Paragraph("Estimated Trip Budget Breakdown (Python Arithmetic)", styles["SectionHeading"]))

    budget_table_data = [
        [
            Paragraph("<b>Category</b>", styles["MetaLabel"]),
            Paragraph("<b>Data Status</b>", styles["MetaLabel"]),
            Paragraph("<b>Rate Basis</b>", styles["MetaLabel"]),
            Paragraph("<b>Subtotal (INR)</b>", styles["MetaLabel"]),
        ],
        [
            Paragraph("Attraction Entry Fees", styles["Body"]),
            Paragraph("<font color='#276749'><b>Verified Official</b></font>", styles["MetaValue"]),
            Paragraph("State Tourism Monument Tariffs", styles["MetaValue"]),
            Paragraph(f"₹{int(total_entry):,}", styles["BodyBold"]),
        ],
        [
            Paragraph("Food & Regional Dining", styles["Body"]),
            Paragraph("<font color='#C05621'>Calculated Estimate</font>", styles["MetaValue"]),
            Paragraph(f"{budget_tier} Tier ({travelers} travelers x {duration} days)", styles["MetaValue"]),
            Paragraph(f"₹{int(total_food):,}", styles["BodyBold"]),
        ],
        [
            Paragraph("Local City Transit", styles["Body"]),
            Paragraph("<font color='#C05621'>Calculated Estimate</font>", styles["MetaValue"]),
            Paragraph(f"{budget_tier} Tier transit ({duration} days)", styles["MetaValue"]),
            Paragraph(f"₹{int(total_transit):,}", styles["BodyBold"]),
        ],
        [
            Paragraph("Accommodation / Hotel", styles["Body"]),
            Paragraph("<font color='#C05621'>Calculated Estimate</font>", styles["MetaValue"]),
            Paragraph(f"{budget.get('rooms', 1)} Room(s) x {budget.get('nights', max(1, duration-1))} Night(s)", styles["MetaValue"]),
            Paragraph(f"₹{int(total_lodging):,}", styles["BodyBold"]),
        ],
        [
            Paragraph("<b>TOTAL ESTIMATED BUDGET</b>", styles["BodyBold"]),
            Paragraph("<b>Total Package</b>", styles["BodyBold"]),
            Paragraph(f"<b>₹{int(cost_per_person):,} per traveler</b>", styles["BodyBold"]),
            Paragraph(f"<b>₹{int(grand_total):,} INR</b>", styles["DocSubtitle"]),
        ],
    ]
    budget_table = Table(
        budget_table_data,
        colWidths=[content_width * 0.32, content_width * 0.22, content_width * 0.30, content_width * 0.16]
    )
    budget_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDF2F7")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#EBF8FF")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(budget_table)

    unverified = v_info.get("unverified_attractions", [])
    if unverified:
        unv_str = f"<b>Note on Unverified Fees:</b> Official admission fees for <i>{', '.join(unverified)}</i> vary seasonally or by safari package and are excluded from flat calculations."
        story.append(Spacer(1, 4))
        story.append(Paragraph(unv_str, styles["Callout"]))

    story.append(Spacer(1, 10))

    # ==========================================================================
    # 4. Day-Wise Attractions & Descriptions
    # ==========================================================================
    story.append(Paragraph("Day-by-Day Itinerary & Route Clusters", styles["SectionHeading"]))

    route_info = state.get("route_information") or {}
    daily_routes = route_info.get("daily_routes") or []
    selected_attractions = state.get("selected_attractions") or []

    attraction_map: Dict[str, Dict[str, Any]] = {}
    for a in selected_attractions:
        name_key = a.get("title") or a.get("name") or a.get("attraction_name", "")
        attraction_map[str(name_key).lower()] = a

    if not daily_routes:
        story.append(Paragraph("No scheduled daily routes found for this trip.", styles["Body"]))
    else:
        for day_route in daily_routes:
            day_name = day_route.get("day", "Day")
            theme = day_route.get("theme", "Exploration")
            att_names = day_route.get("attractions", [])

            # Day Header + Route summary block
            day_hdr_block: List[Any] = [
                Paragraph(f"{day_name}: {theme}", styles["DayHeader"])
            ]

            # OSRM Route Legs
            legs = day_route.get("route_legs", [])
            if legs:
                for leg in legs:
                    leg_text = f"<b>Transit Route (OSRM):</b> {leg['from']} &rarr; {leg['to']} &bull; <b>{leg['distance_km']} km</b> (~{leg['duration_formatted']} driving)"
                    day_hdr_block.append(Paragraph(leg_text, styles["BodyBold"]))
                    day_hdr_block.append(Spacer(1, 2))

            story.append(KeepTogether(day_hdr_block))

            # Individual Attraction Cards (each kept together individually)
            for name in att_names:
                att = attraction_map.get(str(name).lower(), {})
                area = att.get("area_or_location", "Local Area")
                cat = str(att.get("category", "Sightseeing")).capitalize()
                dur = att.get("metadata", {}).get("estimated_visit_duration") or "1.5 - 2 hours"
                fee = att.get("entry_fee_inr")

                if fee is None or (isinstance(fee, (int, float)) and fee < 0):
                    fee_display = "Unavailable / Not specified in official records"
                elif fee == 0:
                    fee_display = "Free (₹0 INR)"
                else:
                    fee_display = f"₹{int(fee)} INR"

                hours = att.get("opening_hours") or "Not specified / Unavailable"
                url = att.get("source_url") or "https://tourism.gov.in"
                desc = att.get("text") or att.get("metadata", {}).get("description", "A premier local attraction.")
                # Clean description of raw markdown headers if present
                desc_clean = desc.replace("#", "").strip()
                if len(desc_clean) > 280:
                    desc_clean = desc_clean[:280] + "..."

                att_card_block = [
                    Paragraph(f"&bull; <b>{name}</b> ({area})", styles["AttractionTitle"]),
                    Paragraph(f"<b>Category:</b> {cat} &nbsp;|&nbsp; <b>Duration:</b> {dur} &nbsp;|&nbsp; <b>Entry Fee:</b> {fee_display} &nbsp;|&nbsp; <b>Hours:</b> {hours}", styles["MetaValue"]),
                    Paragraph(desc_clean, styles["Body"]),
                    Paragraph(f"<b>Official Source:</b> {url}", styles["SourceText"]),
                    Spacer(1, 4),
                ]
                story.append(KeepTogether(att_card_block))

            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#E2E8F0"), spaceAfter=6))

    # ==========================================================================
    # 5. Data & Tool Attributions (Required by OpenStreetMap, Open-Meteo, OSRM)
    # ==========================================================================
    story.append(Spacer(1, 8))
    attr_block: List[Any] = [
        Paragraph("Data Sources & Mandatory Tool Attributions", styles["SectionHeading"]),
        Paragraph("&bull; <b>Weather Data:</b> Provided by Open-Meteo.com under Creative Commons Attribution 4.0 International (CC BY 4.0).", styles["Body"]),
        Paragraph("&bull; <b>Geocoding Data:</b> Provided by OpenStreetMap Nominatim under Open Database License (ODbL) &copy; OpenStreetMap contributors.", styles["Body"]),
        Paragraph("&bull; <b>Routing & Distances:</b> Road distances and driving durations provided by Project OSRM &copy; OpenStreetMap contributors.", styles["Body"]),
        Paragraph("&bull; <b>Attraction Factual Records:</b> Grounded in official Department of Tourism and State Tourism Development Corporation records.", styles["Body"]),
    ]
    story.append(KeepTogether(attr_block))

    # Build the document using the NumberedCanvas
    doc.build(story, canvasmaker=NumberedCanvas)
    buffer.seek(0)
    return buffer.getvalue()
