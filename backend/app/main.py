"""Uvicorn entry point: ``uvicorn app.main:app`` (alias of ``app.api.main``)."""
from app.api.main import app, create_app

__all__ = ["app", "create_app"]
