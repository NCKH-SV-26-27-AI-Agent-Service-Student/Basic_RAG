"""ASGI entry point: uvicorn src.api.main:app"""
from .http_api import app

__all__ = ["app"]
