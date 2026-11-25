"""Lightweight cache module for external API requests in TripGenie.

Caches geocoding, weather forecasts, and routing calculations in memory
and on disk to minimize redundant external calls and honor public rate limits.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

CACHE_DIR = Path(".cache/tripgenie_tools")
CACHE_FILE = CACHE_DIR / "api_cache.json"

_MEMORY_CACHE: dict[str, dict[str, Any]] = {}
_INITIALIZED = False


def _init_cache() -> None:
    """Load persistent disk cache into memory if available."""
    global _INITIALIZED, _MEMORY_CACHE
    if _INITIALIZED:
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                _MEMORY_CACHE = json.load(f)
        except Exception:
            _MEMORY_CACHE = {}
    _INITIALIZED = True


def _save_cache() -> None:
    """Save in-memory cache to disk."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(_MEMORY_CACHE, f, indent=2)
    except Exception:
        pass


def get_cached(key: str) -> Optional[Any]:
    """Retrieve an item from cache if it exists and has not expired."""
    _init_cache()
    entry = _MEMORY_CACHE.get(key)
    if not entry:
        return None

    expires_at = entry.get("expires_at", 0)
    if time.time() > expires_at:
        del _MEMORY_CACHE[key]
        _save_cache()
        return None

    return entry.get("value")


def set_cached(key: str, value: Any, ttl_seconds: int = 86400) -> None:
    """Store an item in cache with a time-to-live in seconds."""
    _init_cache()
    _MEMORY_CACHE[key] = {
        "value": value,
        "expires_at": time.time() + ttl_seconds,
        "cached_at": time.time(),
    }
    _save_cache()
