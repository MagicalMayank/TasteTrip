"""TasteTrip offline evaluation harness (Phase 4).

Import the public helpers lazily so ``python -m evals.run_evals`` does not
trigger a runpy double-import warning.
"""
from __future__ import annotations

from typing import Any

__all__ = ["EvalCase", "aggregate", "load_cases", "run_case", "run_suite", "score_case"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from evals import run_evals

        return getattr(run_evals, name)
    raise AttributeError(f"module 'evals' has no attribute {name!r}")
