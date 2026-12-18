# TasteTrip Architecture

TasteTrip separates **hard profile constraints**, **semantic travel memories**, **deterministic tool execution**, and **LLM reasoning** so neither personal preferences nor numerical budgets rely on raw prompt memory alone.

## High-Level System Diagram

```mermaid
flowchart TD
    UI["Next.js Frontend (Chocolate & Sand)\nDemo Replay Engine | Live SSE Client"]
    API["Backend Entrypoints\nCLI (app.cli) | FastAPI (/chat JSON+SSE, /profile, /memories, /traces)"]
    PRE["Precheck Node\nExtract days, origin, budget cap, season"]
    CLARIFY["Clarify Response\n(0 LLM calls)"]
    RET["Retrieve Node\nSQLite + ChromaDB (all-MiniLM-L6-v2)\nMetadata filter + 365d recency boost + conflict resolution"]
    PLAN["LangGraph Planner Node\n(max_steps = 6)"]
    TOOLS["5 Pydantic-Validated Tools\nmemory_search | weather | distance | budget | web_search"]
    DRAFT["Draft Node\nJSON-schema constrained itinerary + 1 repair"]
    VERIFY["Verify Node (deterministic)\nClaim grounding + hard profile constraints"]
    REVISE["Revise Node\n(max_revisions = 1, hard violations only)"]
    FINAL["Finalize & Grounding\nCanonical memory:/tool: refs + authoritative budget"]
    RESP["Structured AgentResult & Trace"]
    TRACE["Trace Recorder\nbackend/data/traces/*.json (/traces)"]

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
    DRAFT --> VERIFY
    VERIFY -->|"hard violation & revision budget left"| REVISE
    REVISE -->|"re-draft with feedback"| DRAFT
    VERIFY --> FINAL
    FINAL --> RESP
    RESP --> TRACE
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

   - `resolve_memory_conflicts` deduplicates by `memory_id` (preferring overview `::c0` when present), caps initial context to `4` memories (max `6` after mid-loop `search_personal_memory` calls), detects opposing-stance memories on the same topic, and resolves conflicts in favor of the newer memory (recording a `MemoryConflict` and excluding the superseded one from context).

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
    G->>G: verify_draft (claim grounding + constraints, no LLM)
    opt hard violation and revisions_used < 1
        G->>M: revision prompt + verifier feedback
        M-->>G: revised DraftItinerary JSON
        G->>G: verify_draft (pass 2)
    end
    G->>G: resolve refs + overwrite budget with tool:T# + merge limitations
    G-->>U: AgentResult + full Trace
```

## Verifier & Revision Loop

`backend/app/agent/verifier.py` is a deterministic pass (no extra LLM call):

- **Claim grounding**: weather, distance, and budget claims are tied to successful tool observations (`tool:T#`); when a tool failed or was skipped, the claim is marked unverified and disclosed in `limitations`.
- **Constraint checks**: hard checks cover early flights (flights departing before 09:00), long road drives (>3h non-train/non-flight legs), dietary conflicts, carry-on luggage violations, disliked items, and requested-length mismatches. Soft warnings cover pace cap, crowd timing, and profile-derived budget overruns.
- **Bounded revision**: only hard violations trigger a revision attempt, capped at `max_revisions = 1`; the draft prompt receives actionable feedback. Final findings are merged into itinerary limitations and returned in `AgentResult.verification`.

## API & Trace Recording

- `backend/app/api/main.py` exposes `/health`, `/chat` (returns JSON or an SSE stream with `run_start`, `step`, `tool_result`, `final` events), `/profile`, `/memories`, `/export`, `/delete-all`, plus `/traces` for recorded runs.
- `backend/app/trace_store.py` persists every `/chat` `AgentResult` as JSON under `backend/data/traces/` with atomic writes.
- `evals/run_evals.py` reuses the same `AgentRunner` and deterministic scoring checks across multiple model specs (`--offline` uses scripted replies and mocked tools).
