from __future__ import annotations

import pytest

from longevity.task_a.dao import PredictionModel
from longevity.task_a.errors import ImmutablePredictionError


def test_prediction_update_raises_immutable(harness, store) -> None:
    prediction_id = harness.register_prediction("model-1", "hash-1", {"probability": 0.6})

    with store.new_session() as session:
        model = session.get(PredictionModel, str(prediction_id))
        assert model is not None
        model.dataset_hash = "new-hash"
        with pytest.raises(ImmutablePredictionError):
            session.commit()


def test_prediction_delete_raises_immutable(harness, store) -> None:
    prediction_id = harness.register_prediction("model-1", "hash-1", {"probability": 0.6})

    with store.new_session() as session:
        model = session.get(PredictionModel, str(prediction_id))
        assert model is not None
        session.delete(model)
        with pytest.raises(ImmutablePredictionError):
            session.commit()
