"""Backward-friendly alias: ``uvicorn app.server:app`` -> ``app.api.main:app``."""
from app.api.main import app, create_app

__all__ = ["app", "create_app"]
