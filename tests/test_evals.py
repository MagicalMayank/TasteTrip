"""Phase 4: evaluation harness tests (offline)."""
from __future__ import annotations

import json
from pathlib import Path

from evals.run_evals import aggregate, load_cases, run_suite, score_case


def test_cases_load_and_have_unique_ids():
    cases = load_cases()
    assert len(cases) >= 6
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))
    assert any(c.expected_status == "needs_clarification" for c in cases)
    assert any(c.expected_status == "refused" for c in cases)


def test_score_case_checks_status_and_structure():
    case = load_cases()[0]
    class Dummy:
        status = "error"
        itinerary = None
        verification = None
        trace = None
        error = "boom"
    scored = score_case(case, Dummy())
    assert scored["case_id"] == case.id and scored["passed"] is False
    assert any(c["name"] == "status" and not c["ok"] for c in scored["checks"])


async def test_offline_suite_runs_all_cases_and_aggregates(settings):
    cases = load_cases()
    report = await run_suite(["offline"], cases_path=None, settings=settings, offline=True)
    assert report["offline"] is True and report["cases"] == len(cases)
    assert len(report["rows"]) == len(cases)
    summary = report["summary"]["offline:offline"]
    assert summary["total"] == len(cases)
    # All offline scripted cases should satisfy the deterministic checks.
    failed = [(r["case_id"], [c["name"] for c in r["checks"] if not c["ok"]]) for r in report["rows"] if not r["passed"]]
    assert not failed, failed
    assert summary["passed"] == len(cases)
    agg = aggregate(report["rows"])
    assert agg["offline:offline"]["pass_rate"] == 1.0
