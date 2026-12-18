# TasteTrip Model Card

## Overview

TasteTrip is a local-first, memory-grounded travel planning agent built on LangGraph. It separates deterministic retrieval and arithmetic from language generation so small open-weight models can produce structured, constraint-respecting itineraries.

## Models Used

| Role | Default Model | Config Key | Notes |
| --- | --- | --- | --- |
| **Planner & Drafter LLM** | `qwen2.5:7b` (Ollama Q4_K_M) | `TASTETRIP_MODEL` | Runs locally via Ollama `/api/chat`; supports hosted adapters (`groq:llama-3.1-8b-instant`, `gemini:gemini-2.0-flash`) through the unified `LLMAdapter` interface. |
| **Embedding Model** | `all-MiniLM-L6-v2` (384-d) | `TASTETRIP_EMBEDDING_MODEL` | CPU-friendly `sentence-transformers` model for ChromaDB cosine similarity over personal travel memories. |

## Inference & Decoding Parameters

- **Temperature**: `0.1` for planner decisions (`llm_num_predict_planner = 500`), `0.25` for draft generation (`llm_num_predict_draft = 3200`), `0.1` for schema repair.
- **Context Window**: `8192` tokens (`TASTETRIP_LLM_NUM_CTX`).
- **Structured Output**: Draft generation passes `DRAFT_JSON_SCHEMA` via Ollama's `format` parameter (`TASTETRIP_LLM_JSON_SCHEMA=true`) with up to `1` automated JSON repair pass (`max_draft_repairs = 1`).
- **Step Budget**: Hard cap of `6` planner tool steps (`TASTETRIP_MAX_STEPS=6`) and `8.0s` per tool call (`TASTETRIP_TOOL_TIMEOUT_S=8.0`).

## Intended Use

- Personal multi-day itinerary drafting anchored in a traveler's own past trips, saved cafes/stays, packing lists, budget notes, and post-trip reflections.
- Interactive inspection of agent reasoning traces, tool observations, and memory citations.
- Educational / portfolio demonstration of grounded RAG + tool-use safety with small local LLMs.

## Out-of-Scope Uses

- Real-time ticket booking, airline/hotel inventory guarantees, or live fare quoting.
- Medical, visa/immigration, or emergency travel advisories.
- Autonomous financial transactions or unsupervised trip execution.

## Safety & Grounding Controls

1. **Deterministic Arithmetic**: `calculate_trip_budget` performs all totals; `_finalize()` replaces any hallucinated draft budget numbers with the tool result and discloses discrepancies in `limitations`.
2. **Citation Hygiene**: Every item's `source_refs` is validated against retrieved `memory:<id>` and executed `tool:T#` records; invented references are stripped and disclosed.
3. **Untrusted Web Sanitization**: `search_travel_web` marks snippets `untrusted=True`, strips suspicious prompt-injection patterns (`backend/app/tools/sanitize.py`), and logs `injection_flags`.
4. **Honest Clarify / Refuse**: Ambiguous prompts short-circuit at `precheck`; impossible budgets refuse rather than fabricating unrealistic prices.
5. **Deterministic Verifier**: `verify_draft()` performs a no-cost LLM-free pass over claim grounding (weather/distance/budget), citation validity, and hard profile constraints (early flights, long drives, dietary, luggage, dislikes, requested trip length), triggering at most one bounded revision and disclosing unverified claims or remaining violations in `limitations`.
6. **Evaluation Harness**: `evals/run_evals.py` runs a 6-case deterministic scoring suite across model specs and writes JSON/Markdown reports, enabling offline regression checks (`--offline`) and live multi-model comparisons.
