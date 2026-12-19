"""Unified storage package (MongoDB with automatic JSON fallback)."""

from .store import BrandPulseStore, COLLECTIONS, store

__all__ = ["BrandPulseStore", "COLLECTIONS", "store"]
