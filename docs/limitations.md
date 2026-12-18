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

- Small 7B models (`qwen2.5:7b`, or the local `qwen2.5-coder:7b` stored in `D:\OllamaModels` and selected via `.env`) can occasionally omit required fields, emit invalid tool arguments, or mis-sum categories on the first draft.
- TasteTrip mitigates this with Pydantic argument validation, planner nudges, 1 JSON repair pass, and deterministic budget overwriting—yet complex multi-city open-ended requests may still hit the 6-step cap or return a structured error if the local Ollama server is overloaded.

## 5. Memory & Retrieval Assumptions

- Semantic retrieval (`all-MiniLM-L6-v2`) works well for short English travel notes, but assumes concise, topical documents.
- Recency weighting (`half_life = 365 days`, `w = 0.18`) boosts newer reflections over older itineraries, though very nuanced preference reversals across unrelated destinations still depend on the planner's reading of the retrieved chunks.

## 6. Deployment & Scope Notes (Demo vs. Local Mode)

- **Vercel Deployment (`NEXT_PUBLIC_MODE=demo`)**: Designed as a zero-backend static/SSR showcase. It replays 6 curated traces and persists Memory/Profile edits locally in `localStorage`.
- **Live Backend (`backend/app/api/main.py`)**: FastAPI serves the frontend's full Live Mode contract: `/health`, `/chat` (JSON or SSE: `run_start`, `step`, `tool_result`, `final`), `/profile`, `/memories`, `/export`, and `/delete-all`. Every chat run is also persisted by `TraceRecorder` (`backend/app/trace_store.py`) under `backend/data/traces/` and exposed via `/traces`.
- **Deterministic Verifier Scope**: `backend/app/agent/verifier.py` verifies claim grounding (tool-backed weather/distance/budget), memory/tool citations, and hard profile constraints (early flights, long road drives, dietary restrictions, luggage style, dislikes, requested trip length) without an extra LLM call. Hard violations trigger at most one bounded revision; soft findings (pace cap, crowd timing, profile-derived budget overruns) and unverified claims are disclosed as warnings/limitations. The checks are rule- and keyword-based, so subtle constraint breaches can still pass unnoticed.
- **Evaluation Harness Scope**: `evals/run_evals.py` runs a 6-case scenario dataset with deterministic structural checks against multiple models. `--offline` uses scripted LLM replies and mocked tools for a zero-cost smoke test; live comparison runs require Ollama or hosted provider keys. Pass rates reflect this small sample and are not a guarantee of open-ended planning quality.
