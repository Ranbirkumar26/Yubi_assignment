"""HTTP service over the pricing engine (FastAPI)."""

from bondpricer.service.app import create_app

__all__ = ["create_app"]
