# TasteTrip Evaluation Harness (Phase 4)

Runs the same scenario dataset against multiple LLM specs and scores every run
with deterministic checks.

## Dataset

`cases.json` contains six scenarios:

| Case | Category | What it checks |
|---|---|---|
| `jaipur-winter-grounded` | grounded plan | 4 days, weather/distance/budget tools, within cap, citations, verifier |
| `meera-kyoto-vegetarian` | dietary grounding | 5 days, vegetarian constraint, budget, verifier |
| `kabir-rishikesh-budget` | budget/hostel | 4 days, hostel budget, verifier |
| `clarify-missing-duration` | clarification | 1 question, 0 LLM calls |
| `clarify-missing-origin` | clarification | asks origin when no home city, 0 LLM calls |
| `refuse-impossible-budget` | refusal | structured refusal with a reason |

## Usage

From the repository root:

```powershell
# Zero-cost smoke test (scripted LLM + mocked tools)
.\backend\.venv\Scripts\python.exe -m evals.run_evals --offline

# Compare real models (Ollama tags and/or hosted specs)
.\backend\.venv\Scripts\python.exe -m evals.run_evals --models qwen2.5:7b,llama3.1:8b
.\backend\.venv\Scripts\python.exe -m evals.run_evals --models groq:llama-3.1-8b-instant
```

Reports are written to `evals/results/` as both JSON (`eval-report-*.json`) and
Markdown (`eval-report-*.md`). The process exits non-zero if any case fails.

## Scoring checks

- `status` matches the expected outcome (`ok`, `needs_clarification`, `refused`).
- `ok` runs: itinerary present, expected day count, every day has items, budget
  arithmetic coherent, budget sourced from `calculate_trip_budget` (`tool:T#`),
  within/over cap as expected, canonical `memory:` / `tool:` refs, cited memory
  when required, verifier present + passed + no hard violations, required tools
  called, planner step cap respected, and a `verify` trace step exists.
- Clarification runs: non-empty question, exactly one `?`, zero LLM calls.
- Refusal runs: non-empty refusal reason.

## Adding cases

Append an object to `cases.json` with `id`, `prompt`, `user_id`,
`expected_status`, and optional checks (`expected_days`, `required_tools`,
`budget_within`, `require_verification`, `require_cited_memory`,
`max_planner_steps`, `expect_zero_llm_calls`).

## Programmatic API

```python
from evals.run_evals import load_cases, score_case, aggregate, run_suite

cases = load_cases()
report = await run_suite(["qwen2.5:7b"], offline=False)
```

`score_case(case, agent_result)` is pure and can be used to score traces
recorded by the FastAPI server (`GET /traces/{run_id}`) or stored JSON runs.
