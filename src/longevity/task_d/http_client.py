from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4

import requests

from .cache import InMemoryCache
from .models import Failure, SearchResult, Success


class HttpClient:
    def __init__(
        self,
        timeout_seconds: int = 30,
        cache_ttl_seconds: int = 300,
        max_retries: int = 3,
        user_agent: str = "longevity-evidence-client/1.0",
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._cache = InMemoryCache(cache_ttl_seconds)
        self._max_retries = max_retries
        self._user_agent = user_agent
        self._session = requests.Session()
        self._logger = logging.getLogger("longevity.task_d")

    def get_json(
        self,
        source: str,
        url: str,
        params: dict[str, Any] | None,
        query_id: str | None,
        transform: Callable[[Any], list[Any]],
    ) -> SearchResult:
        if query_id is None:
            query_id = str(uuid4())

        cache_key = self._cache.make_key("GET", url, params)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._log_call(source, url, params, None, 0.0, "cache_hit", query_id)
            return cached

        headers = {"User-Agent": self._user_agent}
        for attempt in range(self._max_retries + 1):
            start = time.perf_counter()
            try:
                response = self._session.get(
                    url,
                    params=params,
                    timeout=self._timeout_seconds,
                    headers=headers,
                )
                latency_ms = (time.perf_counter() - start) * 1000.0

                if response.status_code == 429 and attempt < self._max_retries:
                    wait_seconds = self._retry_after(response, attempt)
                    self._log_call(
                        source,
                        url,
                        params,
                        response.status_code,
                        latency_ms,
                        "retry",
                        query_id,
                    )
                    time.sleep(wait_seconds)
                    continue

                if response.ok:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        result = Failure(
                            source=source,
                            status_code=response.status_code,
                            message=f"Invalid JSON: {exc}",
                            fetched_at=_utc_now(),
                            query_id=query_id,
                        )
                        self._log_call(
                            source, url, params, response.status_code, latency_ms, "error", query_id
                        )
                        return result

                    try:
                        data = transform(payload)
                    except Exception as exc:  # pragma: no cover - defensive
                        result = Failure(
                            source=source,
                            status_code=response.status_code,
                            message=f"Transform error: {exc}",
                            fetched_at=_utc_now(),
                            query_id=query_id,
                        )
                        self._log_call(
                            source, url, params, response.status_code, latency_ms, "error", query_id
                        )
                        return result

                    result = Success(
                        data=data,
                        source=source,
                        fetched_at=_utc_now(),
                        query_id=query_id,
                    )
                    self._cache.set(cache_key, result)
                    self._log_call(
                        source, url, params, response.status_code, latency_ms, "success", query_id
                    )
                    return result

                result = Failure(
                    source=source,
                    status_code=response.status_code,
                    message=response.text[:500],
                    fetched_at=_utc_now(),
                    query_id=query_id,
                )
                self._log_call(
                    source, url, params, response.status_code, latency_ms, "failure", query_id
                )
                return result
            except requests.RequestException as exc:
                latency_ms = (time.perf_counter() - start) * 1000.0
                result = Failure(
                    source=source,
                    status_code=None,
                    message=str(exc),
                    fetched_at=_utc_now(),
                    query_id=query_id,
                )
                self._log_call(source, url, params, None, latency_ms, "error", query_id)
                return result

        return Failure(
            source=source,
            status_code=429,
            message="Max retries exceeded",
            fetched_at=_utc_now(),
            query_id=query_id,
        )

    def _retry_after(self, response: requests.Response, attempt: int) -> float:
        header = response.headers.get("Retry-After")
        if header and header.isdigit():
            return float(header)
        return float(2**attempt)

    def _log_call(
        self,
        source: str,
        url: str,
        params: dict[str, Any] | None,
        status_code: int | None,
        latency_ms: float,
        outcome: str,
        query_id: str,
    ) -> None:
        payload = {
            "source": source,
            "url": url,
            "params": params or {},
            "status_code": status_code,
            "latency_ms": round(latency_ms, 2),
            "outcome": outcome,
            "query_id": query_id,
        }
        self._logger.info(json.dumps(payload, sort_keys=True))


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)
