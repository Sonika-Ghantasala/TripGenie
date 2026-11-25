# TripGenie Travel Knowledge Base

This directory contains the foundational destination and attraction knowledge base for **TripGenie**, an AI Travel Planning Agent. The dataset provides structured, verified travel information across top tourist destinations in India.

---

## 1. Directory Structure

```text
data/
├── README.md
└── destinations/
    ├── goa.json           # 10 attractions + destination guide
    ├── hyderabad.json     # 10 attractions + destination guide
    ├── jaipur.json        # 10 attractions + destination guide
    ├── manali.json        # 9 attractions + destination guide
    └── ooty.json          # 9 attractions + destination guide
```

---

## 2. Dataset Schema

Each destination file in `data/destinations/<destination_id>.json` contains two tiers of structured data:
1. **Destination-Level Metadata & Guides**
2. **Attraction-Level Records**

### 2.1 Destination-Level Schema

| Field | Type | Description | Example |
| :--- | :--- | :--- | :--- |
| `destination` | string | Name of the city/territory | `"Goa"` |
| `state_or_region` | string | State or regional territory | `"Goa"` |
| `country` | string | Country name | `"India"` |
| `general_information` | string | Overview covering geography, climate, culture, best travel seasons | `"Goa is India's smallest state..."` |
| `local_food` | array[object] | List of iconic culinary specialties with detailed descriptions (`name`, `description`) | `[{"name": "Bebinca", "description": "..."}]` |
| `transportation_options` | object | Transit options including `arrival` (airports, rail, bus) and `local_transit` (cabs, rental bikes, metro, ferries) | `{"arrival": {...}, "local_transit": [...]}` |
| `travel_tips` | array[string] | Crucial advisory notes (permits, safety, weather, dress codes, etiquette) | `["Always wear helmets...", ...]` |
| `attractions` | array[object] | Collection of 8–10 verified attraction records | *(See schema below)* |

---

### 2.2 Attraction-Level Schema

Every attraction record adheres strictly to the following 15-attribute schema:

| Field | Type | Nullable | Description & Allowed Values |
| :--- | :--- | :---: | :--- |
| `attraction_id` | string | No | Unique identifier prefixed by destination abbreviation (e.g., `goa_001`, `hyd_001`, `jpr_001`, `man_001`, `oot_001`). |
| `name` | string | No | Common and official name of the landmark. |
| `destination` | string | No | Associated destination name (must match parent `destination`). |
| `area_or_location` | string | No | Specific neighborhood, district, or sub-region. |
| `category` | string | No | Primary categorization: `historical`, `nature`, `beach`, `adventure`, `religious`, `museum`, `food`, `cultural`. |
| `description` | string | No | Detailed historical, cultural, or experiential background. |
| `visitor_interests` | array[string] | No | Relevant traveler interest tags (e.g. `["history", "architecture", "photography"]`). |
| `estimated_visit_duration` | string | No | Estimated time recommended for an average visit (e.g. `"1.5 - 2 hours"`). |
| `entry_fee_inr` | integer / float | **Yes** | Standard adult admission in Indian Rupees (INR). Set to `0` for free public attractions. Must be set to `null` if admission is bundled, variable, or not reliably verifiable. |
| `opening_hours` | string | **Yes** | Verified operating hours. Must be set to `null` if variable, seasonal, or unverified. |
| `transportation_information` | string | No | Instructions on reaching the site, nearby metro/rail/bus stops, road access, and parking. |
| `budget_category` | string | No | Categorization tier: `free` (INR 0), `budget` (<= INR 100), `moderate` (> INR 100 or paid safari/activity packages), `luxury`. |
| `source_url` | string | No | Verifiable official tourism board or institutional URL. |
| `last_verified` | string | No | Date on which details were verified (ISO 8601 `YYYY-MM-DD`). |
| `verification_status` | string | No | Data fidelity flag: `"verified"` (sourced directly from official records) or `"demo_data"` (seed or synthetic estimations). |

---

## 3. Data Sources

All attraction factual records and destination guidelines are grounded in official state tourism department portals and statutory heritage authorities:

- **Goa**: Department of Tourism, Government of Goa & Goa Tourism Development Corporation (GTDC) — [goatourism.gov.in](https://goatourism.gov.in/)
- **Hyderabad**: Telangana State Tourism Development Corporation (TSTDC) — [tourism.telangana.gov.in](https://tourism.telangana.gov.in/) & [salarjungmuseum.in](https://salarjungmuseum.in/)
- **Jaipur**: Department of Tourism, Government of Rajasthan — [tourism.rajasthan.gov.in](https://www.tourism.rajasthan.gov.in/) & Online Booking Monument System ([obms-tourist.rajasthan.gov.in](https://obms-tourist.rajasthan.gov.in/))
- **Manali**: Himachal Pradesh Tourism Development Corporation (HPTDC) & Department of Tourism and Civil Aviation — [himachaltourism.gov.in](https://himachaltourism.gov.in/) & Kullu District Administration ([hpkullu.nic.in](https://hpkullu.nic.in/))
- **Ooty**: Tamil Nadu Tourism Department (TTDC) — [tamilnadutourism.tn.gov.in](https://www.tamilnadutourism.tn.gov.in/) & Nilgiris District Administration ([nilgiris.nic.in](https://nilgiris.nic.in/))

---

## 4. Data Accuracy Rules & Integrity Policy

To maintain high data integrity:
1. **No Inventions**: Ticket prices, seasonal hours, or transit fares are never guessed. Where fees vary widely (e.g., composite packages, private safari vehicles, class of travel on the Nilgiri Mountain Railway), `entry_fee_inr` is explicitly set to `null`.
2. **Standardized Fee Basis**: Stated entry fees reflect baseline adult domestic rates. Foreign tourist rates, camera charges, and sound-and-light show tickets are treated as supplemental and noted in the description.
3. **Verified Source URLs Only**: No synthetic or broken URLs are generated. Every record references the authoritative root or sub-page of the responsible government body.
4. **Data Tagging**: All current 48 records have been vetted against government sources as of November 2026 and tagged as `"verification_status": "verified"`.

---

## 5. Limitations

- **Dynamic Operating Hours & Tariffs**: Monument entry fees, government tax brackets, and opening schedules can change periodically without prior public notices.
- **Weather & Seasonality**: Mountain routes (Rohtang Pass, Atal Tunnel) and coastal water activities (Goan beaches during southwest monsoon) are subject to sudden seasonal closures and government mandates.
- **Variable Package Pricing**: Certain attractions (e.g., Ramoji Film City, Dudhsagar 4x4 safaris, Solang paragliding) rely on third-party operators and bundled ticketing where single flat-rate numbers do not apply.

---

## 6. How to Add a New Destination

Follow these steps to expand the knowledge base with new destinations:

### Step 1: Create the JSON File
Create `data/destinations/<destination_name_lowercase>.json` (e.g., `data/destinations/kochi.json`).

### Step 2: Use the Standard Template
Populate the file with the destination-level metadata and 8–10 attractions following the schema template:

```json
{
  "destination": "City Name",
  "state_or_region": "State / Region",
  "country": "India",
  "general_information": "Detailed overview...",
  "local_food": [
    {
      "name": "Dish Name",
      "description": "Culinary description..."
    }
  ],
  "transportation_options": {
    "arrival": {
      "airports": ["..."],
      "railway_stations": ["..."],
      "bus_terminals": ["..."]
    },
    "local_transit": [
      "..."
    ]
  },
  "travel_tips": [
    "Tip 1...",
    "Tip 2..."
  ],
  "attractions": [
    {
      "attraction_id": "city_001",
      "name": "Attraction Name",
      "destination": "City Name",
      "area_or_location": "Specific Area",
      "category": "historical",
      "description": "Historical context and visitor experience...",
      "visitor_interests": ["history", "architecture", "photography"],
      "estimated_visit_duration": "1 - 2 hours",
      "entry_fee_inr": 50,
      "opening_hours": "09:00 - 17:00",
      "transportation_information": "Nearest transit, bus, or taxi instructions...",
      "budget_category": "budget",
      "source_url": "https://officialtourismboard.gov.in/attraction",
      "last_verified": "YYYY-MM-DD",
      "verification_status": "verified"
    }
  ]
}
```

### Step 3: Run the PowerShell Validation Script
Before committing, validate all destination files by running this PowerShell command:

```powershell
$files = Get-ChildItem -Path "data/destinations/*.json"
$requiredDest = @('destination', 'state_or_region', 'country', 'general_information', 'local_food', 'transportation_options', 'travel_tips', 'attractions')
$requiredAttr = @('attraction_id', 'name', 'destination', 'area_or_location', 'category', 'description', 'visitor_interests', 'estimated_visit_duration', 'entry_fee_inr', 'opening_hours', 'transportation_information', 'budget_category', 'source_url', 'last_verified', 'verification_status')
$allIds = @{}
$errs = @()

foreach ($f in $files) {
    $json = Get-Content -Raw $f.FullName -Encoding UTF8 | ConvertFrom-Json
    foreach ($d in $requiredDest) { if (-not ($json.PSObject.Properties.Name -contains $d)) { $errs += "$($f.Name): Missing $d" } }
    foreach ($a in $json.attractions) {
        foreach ($p in $requiredAttr) { if (-not ($a.PSObject.Properties.Name -contains $p)) { $errs += "$($a.attraction_id): Missing $p" } }
        if ($allIds.ContainsKey($a.attraction_id)) { $errs += "Duplicate ID: $($a.attraction_id)" }
        $allIds[$a.attraction_id] = $f.Name
    }
}
if ($errs.Count -eq 0) { Write-Host "All $($files.Count) destination files passed validation!" -ForegroundColor Green } else { $errs }
```

---

## 7. Current Dataset Summary

| Destination | State | Attractions Count | Verified Sources |
| :--- | :--- | :---: | :--- |
| **Goa** | Goa | 10 | Goa Tourism (`goatourism.gov.in`) |
| **Hyderabad** | Telangana | 10 | Telangana Tourism (`tourism.telangana.gov.in`), Salar Jung Museum (`salarjungmuseum.in`) |
| **Jaipur** | Rajasthan | 10 | Rajasthan Tourism (`tourism.rajasthan.gov.in`) |
| **Manali** | Himachal Pradesh | 9 | Himachal Tourism (`himachaltourism.gov.in`) |
| **Ooty** | Tamil Nadu | 9 | Tamil Nadu Tourism (`tamilnadutourism.tn.gov.in`) |
| **TOTAL** | **5 Destinations** | **48 Attractions** | **100% Validated** |
