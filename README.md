# ✈️ TripGenie — Autonomous AI Travel Planning Agent

TripGenie is an intelligent, verified travel planning assistant built with **LangGraph**, **ChromaDB (RAG)**, **Ollama (local Qwen2.5 3B)**, **free external travel tools** (Open-Meteo, OpenStreetMap Nominatim, Project OSRM), and a **Streamlit** frontend with publication-ready **ReportLab PDF** generation.

---

## 🌟 Key Features

- **100% Free & Open Source**: Zero paid API keys or cloud subscriptions.
- **Verified Knowledge Base (RAG)**: Official State Tourism records for 5 premier Indian destinations (**Goa, Hyderabad, Jaipur, Manali, Ooty**).
- **Anti-Hallucination Guardrails**: Strictly separates verified monument admission fees from calculated regional estimates.
- **Autonomous Multi-Agent Workflow (LangGraph)**:
  - `understand_request`: Intent classification, entity extraction, and modification detection.
  - `retrieve_context`: Semantic search via ChromaDB + HuggingFace embeddings (`all-MiniLM-L6-v2`).
  - `select_attractions`: Spatial clustering and interest matching.
  - `estimate_budget`: Pure Python deterministic financial arithmetic (no LLM math hallucinations).
  - `generate_itinerary`: Grounded narrative generation with local Ollama (`qwen2.5:3b`).
  - `validate_itinerary`: Day counts, financial figures, and attribution integrity checks.
- **Real-Time Free External Tools**:
  - 🌤️ **Open-Meteo**: Live temperatures, weather conditions, wind speed, and seasonal attire advisories.
  - 📍 **OpenStreetMap Nominatim**: Geocoding and landmark coordinates (1.05s rate-limit compliant).
  - 🚗 **Project OSRM**: Real road network distances (km) and driving durations between daily attractions.
  - 💰 **Deterministic Budget Calculator**: Transparent cost per traveler broken down by lodging, dining, transit, and official monument tariffs.
- **Interactive Streamlit Web UI**:
  - Customizable trip parameters (dates, travelers, budget tier, travel interests).
  - Day-wise expandable tabs with OSRM driving legs and official links.
  - Conversational AI assistant to modify itineraries in natural language.
- **Publication-Ready PDF Export**:
  - Two-pass `NumberedCanvas` (Page X of Y) with running headers and footers.
  - Formatted tables for budgets, weather, route clusters, and legal attributions.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    User["Traveler (Web UI)"] -->|Trip Preferences| Streamlit["Streamlit UI (app.py)"]
    Streamlit -->|plan_trip()| LangGraph["LangGraph Workflow (TripGenieAgent)"]
    
    subgraph Core Engine
        LangGraph --> ChromaDB["ChromaDB RAG (rag/)"]
        LangGraph --> OpenMeteo["Open-Meteo Weather API"]
        LangGraph --> Nominatim["OpenStreetMap Nominatim"]
        LangGraph --> OSRM["Project OSRM Routing"]
        LangGraph --> BudgetCalc["Python Budget Engine"]
        LangGraph --> Ollama["Local Ollama LLM (Qwen2.5 3B)"]
    end
    
    LangGraph -->|TravelPlanningState| Streamlit
    Streamlit -->|Export| PDFEngine["ReportLab Engine (generate_itinerary_pdf)"]
    PDFEngine -->|Download| PDFDoc["📥 Itinerary PDF Document"]
    
    Streamlit -->|Chat Modification| LangGraph
```

---

## 📋 Prerequisites

1. **Python 3.10 to 3.13** installed.
2. **Git** installed.
3. **Ollama** installed locally:
   - Download from [ollama.com](https://ollama.com).
   - Pull the model:
     ```bash
     ollama pull qwen2.5:3b
     ```

---

## 🚀 Quick Start Guide

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/TripGenie.git
cd TripGenie
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv .venv

# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# On Linux/macOS:
source .venv/bin/activate

# Install dependencies:
pip install -r requirements.txt
```

### 3. Build the Vector Store (ChromaDB)
*(Optional if `chroma_db/` is already present)*
```bash
python build_vector_store.py
```

### 4. Start Local Ollama Server
Make sure Ollama is running in the background:
```bash
ollama run qwen2.5:3b
```

### 5. Launch the Streamlit Frontend
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running Automated Tests

TripGenie includes an automated test suite covering all 9 subsystems (37 test cases):

```bash
# Run end-to-end test suite:
python -u test_end_to_end.py

# Run independent tools test suite:
python test_tools.py

# Run RAG retrieval verification:
python test_rag_pipeline.py
```

---

## 📂 Project Structure

```text
TripGenie/
├── data/                       # Verified travel knowledge base
│   ├── destinations/           # JSON destination archives (Goa, Hyderabad, Jaipur, etc.)
│   └── README.md               # Dataset schema and source links
├── rag/                        # RAG ingestion, embeddings, and vector store
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── retriever.py
├── llm/                        # Ollama client and anti-hallucination prompts
│   ├── ollama_client.py
│   ├── prompts.py
│   └── rag_chain.py
├── tools/                      # Free external tools
│   ├── cache.py                # Disk/memory TTL cache
│   ├── geocoding.py            # Nominatim client (1.05s rate limiter)
│   ├── weather.py              # Open-Meteo weather API client
│   ├── routing.py              # Project OSRM road distance client
│   └── budget.py               # Deterministic Python budget calculator
├── agent/                      # LangGraph autonomous planning agent
│   ├── state.py                # TravelPlanningState TypedDict
│   ├── nodes.py                # 6 workflow nodes + error handlers
│   ├── workflow.py             # Compiled StateGraph and TripGenieAgent
│   ├── weather.py              # Rule-based seasonal advisories
│   ├── route_planner.py        # Spatial day clustering
│   ├── budget_calculator.py    # Line-item financial calculator
│   └── pdf_generator.py        # ReportLab publication-ready PDF generator
├── app.py                      # Modern interactive Streamlit frontend
├── build_vector_store.py       # Script to build/rebuild ChromaDB index
├── test_end_to_end.py          # 37-point automated test runner
├── requirements.txt            # Tested and pinned dependency versions
└── README.md
```

---

## 📜 Legal & Licensing Attributions

TripGenie strictly complies with open data licenses:
- **Weather Data**: Provided by [Open-Meteo.com](https://open-meteo.com) under Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Geocoding Data**: Provided by OpenStreetMap Nominatim under Open Database License (ODbL) © OpenStreetMap contributors.
- **Routing & Distances**: Road network routing provided by Project OSRM © OpenStreetMap contributors.
- **Attraction Information**: Grounded in official Department of Tourism and State Tourism Development Corporation records.
