"""Convenience wrapper: `python scripts/seed_memory.py --reset --verify`."""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.memory.ingest import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
