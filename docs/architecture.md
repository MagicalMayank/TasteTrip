# TasteTrip Architecture

TasteTrip separates **hard profile constraints**, **semantic travel memories**, **deterministic tool execution**, and **LLM reasoning** so neither personal preferences nor numerical budgets rely on raw prompt memory alone.

## High-Level System Diagram

```mermaid
flowchart TD
    UI["Next.js Frontend (Chocolate & Sand)\nDemo Replay Engine | Live SSE Client"]
    API["Backend Entrypoints\nCLI (app.cli) | FastAPI Contract (/chat, /profile, /memories)"]
    PRE["Precheck Node\nExtract days, origin, budget cap, season"]
    CLARIFY["Clarify Response\n(0 LLM calls)"]
    RET["Retrieve Node\nSQLite + ChromaDB (all-MiniLM-L6-v2)\nMetadata filter + 365d recency boost"]
    PLAN["LangGraph Planner Node\n(max_steps = 6)"]
    TOOLS["5 Pydantic-Validated Tools\nmemory_search | weather | distance | budget | web_search"]
    DRAFT["Draft Node\nJSON-schema constrained itinerary + 1 repair"]
    FINAL["Finalize & Grounding\nCanonical memory:/tool: refs + authoritative budget"]
    RESP["Structured AgentResult & Trace"]

    UI -->|"Demo Mode: local JSON"| UI
    UI -->|"Live Mode: SSE / REST"| API
    API --> PRE
    PRE -->|"Missing duration or origin"| CLARIFY
    PRE -->|"Signals present"| RET
    RET --> PLAN
    PLAN -->|"call_tool (<= 6)"| TOOLS
    TOOLS -->|"Observation T#"| PLAN
    PLAN -->|"finish_research"| DRAFT
    PLAN -->|"refuse"| RESP
    DRAFT --> FINAL
    FINAL --> RESP
```

## Retrieval & Scoring Pipeline

1. **Chunking (`backend/app/memory/chunking.py`)**:
   - `past_itinerary` documents produce one `overview` chunk (`::c0`) plus one `day` chunk per day (`::c1`, ...).
   - `packing_list`, `saved_place`, `budget_note`, and `reflection` produce complete single chunks so checklists and ratings stay intact.
2. **Storage Sync (`backend/app/memory/store.py`)**:
   - Every write/edit/toggle/delete updates SQLite first, then mirrors active chunks and metadata into ChromaDB (`travel_memory`).
3. **Filtered + Recency-Weighted Retrieval (`backend/app/memory/retrieval.py`)**:
   - Applies Chroma `where` pushdown filters (`user_id`, `active=True`, `doc_type`, scalar fields).
   - Applies Python post-filters for list fields (`vibe_tags`, `splurge_items`).
   - Ranks candidates by:

     `score = similarity * ((1 - w) + w * recency)` where `recency = 0.5 ** (age_days / half_life_days)` (`w = 0.18`, `half_life_days = 365`).

   - `resolve_memory_conflicts` deduplicates by `memory_id` (preferring overview `::c0` when present) and caps initial context to `4` memories (max `6` after mid-loop `search_personal_memory` calls).

## Tooling & Grounding Sequence

```mermaid
sequenceDiagram
    participant U as User / UI
    participant G as TripGraph (LangGraph)
    participant DB as SQLite + ChromaDB
    participant T as AgentToolkit (5 Tools)
    participant M as LLM Adapter (Qwen 2.5 7B)

    U->>G: Prompt + user_id
    G->>G: precheck_request()
    G->>DB: retrieve(user_id, query, top_k=6)
    DB-->>G: M1..M4 ranked chunks
    loop up to max_steps = 6
        G->>M: planner prompt + observations
        M-->>G: call_tool | finish_research | clarify | refuse
        opt call_tool
            G->>T: validate Pydantic args + 8s timeout
            T-->>G: Observation T# (sanitized if web)
        end
    end
    G->>M: draft prompt (JSON schema constrained)
    M-->>G: DraftItinerary JSON
    G->>G: resolve refs + overwrite budget with tool:T#
    G-->>U: AgentResult + full Trace
```
