from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_utc(value: datetime, label: str, allow_naive: bool) -> datetime:
    if value.tzinfo is None:
        if allow_naive:
            return value.replace(tzinfo=timezone.utc)
        raise ValueError(f"{label} must be timezone-aware")
    return value.astimezone(timezone.utc)


def canonical_json(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def prediction_content_hash(model_id: str, dataset_hash: str, prediction: dict[str, Any]) -> str:
    payload = {
        "model_id": model_id,
        "dataset_hash": dataset_hash,
        "prediction": prediction,
    }
    encoded = canonical_json(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
