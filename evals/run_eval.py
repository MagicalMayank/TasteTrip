"""Alias entry point: ``python -m evals.run_eval ...`` -> ``evals.run_evals``."""
from evals.run_evals import (  # noqa: F401
    EvalCase,
    aggregate,
    load_cases,
    main,
    run_case,
    run_suite,
    score_case,
    write_report,
)

if __name__ == "__main__":
    raise SystemExit(main())
