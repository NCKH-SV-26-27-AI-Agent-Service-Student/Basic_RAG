"""Compatibility entry point; preferred ASGI app is src.api.main:app."""
from src.api.main import app

__all__ = ["app"]
