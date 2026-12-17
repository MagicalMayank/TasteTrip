# TasteTrip Limitations & Scope

TasteTrip is designed to fail visibly and disclose uncertainty rather than silently hallucinating. Below are the known technical and product limitations of the current system.

## 1. No Live Booking, Pricing, or Seat Availability

- TasteTrip does **not** connect to airline GDS, IRCTC, hotel booking engines, or restaurant reservation APIs.
- Cost estimates in itineraries are derived from the user's `daily_budget`, past `budget_note` memories, and deterministic arithmetic in `calculate_trip_budget`. Real-time seasonal surge pricing may differ significantly.

## 2. Weather Horizon Limits (14 Days)

- `get_weather_forecast` (Open-Meteo) returns hourly/daily live forecasts only within **14 days** of the query date.
- For trips further in the future, the tool falls back to **historical monthly climate averages** from recent years and records this limitation in the itinerary.

## 3. Road-Only Routing & Fallback Approximation

- `get_distance_and_travel_time` uses Nominatim geocoding + OSRM public road routing.
- It does not fetch live train timetables, flight durations, ferry schedules, or mountain road closures.
- When OSRM is unavailable or times out (`8s` cap), the tool falls back to **Haversine great-circle distance** (`road_practical=False`) and discloses the fallback.

## 4. Local 7B Model Constraints

- Small 7B models (`qwen2.5:7b`) can occasionally omit required fields, emit invalid tool arguments, or mis-sum categories on the first draft.
- TasteTrip mitigates this with Pydantic argument validation, planner nudges, 1 JSON repair pass, and deterministic budget overwriting—yet complex multi-city open-ended requests may still hit the 6-step cap or return a structured error if the local Ollama server is overloaded.

## 5. Memory & Retrieval Assumptions

- Semantic retrieval (`all-MiniLM-L6-v2`) works well for short English travel notes, but assumes concise, topical documents.
- Recency weighting (`half_life = 365 days`, `w = 0.18`) boosts newer reflections over older itineraries, though very nuanced preference reversals across unrelated destinations still depend on the planner's reading of the retrieved chunks.

## 6. Deployment & Scope Notes (Demo vs. Local Mode)

- **Vercel Deployment (`NEXT_PUBLIC_MODE=demo`)**: Designed as a zero-backend static/SSR showcase. It replays 6 curated traces and persists Memory/Profile edits locally in `localStorage`.
- **Skipped Backend Phases (3, 4, 5)**: Per project scope, the advanced Phase 3 verifier pass, Phase 4 multi-model eval harness, and Phase 5 FastAPI server/trace recorder were skipped in this workspace. The frontend includes a full SSE/REST Live Mode client wired to the expected `/chat`, `/profile`, `/memories`, `/export`, and `/delete-all` contract so a FastAPI server can be attached without frontend changes.
