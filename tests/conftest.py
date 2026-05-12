from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from longevity.task_a.dao import SqlAlchemyPredictionStore
from longevity.task_a.harness import PredictionHarness


@pytest.fixture()
def store() -> SqlAlchemyPredictionStore:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    store = SqlAlchemyPredictionStore(engine)
    store.init_schema()
    return store


@pytest.fixture()
def harness(store: SqlAlchemyPredictionStore) -> PredictionHarness:
    return PredictionHarness(store)
