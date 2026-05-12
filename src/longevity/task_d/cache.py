from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from .models import SearchResult


@dataclass
class CacheEntry:
    expires_at: float
    value: SearchResult


class InMemoryCache:
    def __init__(self, ttl_seconds: int) -> None:
        self._ttl_seconds = ttl_seconds
        self._store: dict[str, CacheEntry] = {}

    def make_key(self, method: str, url: str, params: dict[str, Any] | None) -> str:
        payload = {
            "method": method,
            "url": url,
            "params": params or {},
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def get(self, key: str) -> SearchResult | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        if time.monotonic() >= entry.expires_at:
            self._store.pop(key, None)
            return None
        return entry.value

    def set(self, key: str, value: SearchResult) -> None:
        expires_at = time.monotonic() + self._ttl_seconds
        self._store[key] = CacheEntry(expires_at=expires_at, value=value)
