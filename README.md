# TasteTrip: Personal Travel Memory + Grounded LangGraph Planner

TasteTrip is a personal travel-planning agent that combines **structured traveler constraints** (SQLite), **recency-weighted semantic travel memory** (ChromaDB + `all-MiniLM-L6-v2`), and a **bounded 6-step LangGraph tool loop** where weather, distances, and trip budgets are grounded by real deterministic tools rather than LLM guesswork.

---

## Core Capabilities

- **Dual-Layer Personal Memory**:
  - **SQLite (`tastetrip.db`)**: Source of truth for user profiles (`home_city`, `currency`, `daily_budget`, `pace`, `stay_style`, `luggage_style`, `dietary_restrictions`, `dislikes`) and full memory documents.
  - **ChromaDB (`travel_memory`)**: Chunked semantic index (`past_itinerary`, `saved_place`, `packing_list`, `budget_note`, `reflection`) with metadata pushdown filters (`user_id`, `active`, `doc_type`, scalar metadata), list post-filters (`vibe_tags`, `splurge_items`), and bounded recency weighting (`half_life = 365 days`, `w = 0.18`).
- **5 Validated Pydantic Tools**:
  1. `search_personal_memory`: filtered semantic retrieval over the user's vault.
  2. `get_weather_forecast`: Open-Meteo 14-day live forecast or historical monthly climate averages.
  3. `get_distance_and_travel_time`: Nominatim + OSRM road corridor routing (with Haversine great-circle fallback).
  4. `calculate_trip_budget`: deterministic multi-category arithmetic (`transport`, `stay`, `food`, `activities`, `buffer`, `limit` check). The LLM never computes final totals.
  5. `search_travel_web`: DuckDuckGo web search with untrusted tagging and prompt-injection sanitization.
- **Bounded LangGraph Execution (`max_steps = 6`)**:
  - `precheck -> retrieve -> plan -> (tool_call -> observe)* -> draft -> verify -> respond`
  - Deterministic precheck asks one clarifying question when duration or origin is missing (0 LLM tokens).
  - Canonicalizes `memory:<id>` and `tool:T#` references, drops unknown citations, and discloses dropped refs and limitations.
- **Chocolate & Sand Next.js Frontend**:
  - **Demo Mode (Vercel-ready)**: Zero-cost instant replay engine with 6 pre-recorded traces (`Play/Pause`, step-by-step, `0.5x/1x/2x/All`) and `localStorage`-backed Memory Vault and Profile editor seeded with 3 personas (24 memories).
  - **Live Mode**: SSE streaming client (`POST /chat`) and REST CRUD client (`/profile`, `/memories`, `/export`, `/delete-all`).

---

## Project Structure

```text
TasteTrip/
├── backend/
│   ├── app/
│   │   ├── agent/         # LangGraph state machine, prompts, parsers, LLM adapters
│   │   ├── db/            # SQLAlchemy models & session management
│   │   ├── memory/        # Chunking, embeddings, ingestion, retrieval, safety
│   │   ├── schemas/       # Pydantic v2 models (profile, memory, tools, itinerary, trace)
│   │   ├── tools/         # 5 Pydantic tools + HTTP cache + injection sanitizer
│   │   ├── cli.py         # CLI (`plan` and `ask-memory`)
│   │   └── config.py      # TASTETRIP_* pydantic-settings
│   ├── data/seed/         # personas.json (aarav, meera, kabir: 24 memories)
│   └── scripts/           # seed_memory.py
├── frontend/              # Next.js 15 App Router UI (Chocolate & Sand design system)
│   ├── src/app/           # /, /plan, /memory, /profile, /how-it-works, /faq
│   ├── src/components/    # AppShell, HeroPassportVisual, PlannerWorkspace, TraceReplayPanel, ItineraryView, MemoryVault
│   ├── src/data/          # seedPersonas.ts, demoTraces.ts
│   ├── src/lib/api.ts     # Demo localStore + Live SSE/REST client
│   └── vercel.json        # Demo-mode Vercel config
├── docs/                  # architecture.md, model-card.md, limitations.md
└── tests/                 # Offline pytest suite (retrieval, store, tools, LangGraph protocol)
```

---

## Quickstart

### 1. Backend CLI & Memory Retrieval

```powershell
cd backend
.\.venv\Scripts\python.exe scripts\seed_memory.py --reset --verify

# Test Phase 1 semantic + metadata retrieval
.\.venv\Scripts\python.exe -m app.cli ask-memory "What do I always pack for cold weather?" --user aarav

# Run Phase 2 LangGraph CLI (requires Ollama running `qwen2.5:7b` or configured provider)
.\.venv\Scripts\python.exe -m app.cli plan "Plan a 4-day winter trip from Delhi under ₹18,000, similar to my Udaipur trip vibe." --user aarav --show-trace --json
```

### 2. Offline Test Suite

```powershell
# From repository root (set HF_HUB_OFFLINE=1 if running offline with cached MiniLM weights)
$env:HF_HUB_OFFLINE="1"
.\backend\.venv\Scripts\python.exe -m pytest -q
```

### 3. Frontend (Demo Mode / Local Development)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`. By default (`NEXT_PUBLIC_MODE=demo`), the UI runs the interactive trace replay engine and `localStorage`-persisted Memory/Profile manager without needing a running backend.

---

## Deploying to Vercel (Demo Mode)

1. Import the repository in Vercel and set **Root Directory** to `frontend`.
2. `frontend/vercel.json` automatically configures `NEXT_PUBLIC_MODE=demo` and `framework: nextjs`.
3. Deploy: all 6 demo traces, persona switching (`Aarav`, `Meera`, `Kabir`), and memory/profile editing work out of the box with zero backend or LLM API cost.

---

## Documentation

- [Architecture & Data Flow](docs/architecture.md)
- [Model Card](docs/model-card.md)
- [Limitations & Scope](docs/limitations.md)
