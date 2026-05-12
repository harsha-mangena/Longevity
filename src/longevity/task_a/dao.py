"""Data-access layer for the prospective simulation harness.

Provides an abstract ``PredictionStore`` protocol and a concrete
``SqlAlchemyPredictionStore`` implementation backed by SQLAlchemy.
The storage layer is append-only: predictions cannot be updated or
deleted once written.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from typing import Iterable, Protocol
from uuid import uuid4

from sqlalchemy import JSON, DateTime, ForeignKey, String, create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .errors import ImmutablePredictionError, OutcomeAlreadyRecordedError
from .models import OutcomeRecord, PredictionId, PredictionRecord


class Base(DeclarativeBase):
    pass


class PredictionModel(Base):
    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    model_id: Mapped[str] = mapped_column(String, index=True)
    dataset_hash: Mapped[str] = mapped_column(String)
    prediction_json: Mapped[dict] = mapped_column(JSON)
    content_hash: Mapped[str] = mapped_column(String, index=True)
    registered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class OutcomeModel(Base):
    __tablename__ = "outcomes"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    prediction_id: Mapped[str] = mapped_column(
        String, ForeignKey("predictions.id"), unique=True, index=True
    )
    outcome_json: Mapped[dict] = mapped_column(JSON)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


@event.listens_for(PredictionModel, "before_update", propagate=True)
def _immutable_prediction_update(mapper, connection, target) -> None:
    """Prevent any mutation of prediction rows after insertion."""
    raise ImmutablePredictionError("Predictions are immutable and append-only")


@event.listens_for(PredictionModel, "before_delete", propagate=True)
def _immutable_prediction_delete(mapper, connection, target) -> None:
    """Prevent deletion of prediction rows."""
    raise ImmutablePredictionError("Predictions are immutable and append-only")


class PredictionStore(Protocol):
    def init_schema(self) -> None: ...

    def insert_prediction(
        self,
        prediction_id: PredictionId,
        model_id: str,
        dataset_hash: str,
        prediction: dict,
        content_hash: str,
        registered_at: datetime,
    ) -> PredictionRecord: ...

    def get_prediction(self, prediction_id: PredictionId) -> PredictionRecord | None: ...

    def list_predictions(
        self, model_id: str, start: datetime, end: datetime
    ) -> list[PredictionRecord]: ...

    def insert_outcome(
        self,
        prediction_id: PredictionId,
        outcome: dict,
        observed_at: datetime,
        recorded_at: datetime,
    ) -> OutcomeRecord: ...

    def get_outcome(self, prediction_id: PredictionId) -> OutcomeRecord | None: ...

    def list_outcomes(self, prediction_ids: Iterable[PredictionId]) -> dict[PredictionId, OutcomeRecord]: ...


class SqlAlchemyPredictionStore:
    """SQLAlchemy-backed prediction store.

    Implements the ``PredictionStore`` protocol.  Can be backed by SQLite,
    PostgreSQL, or any other engine supported by SQLAlchemy.
    """

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._Session = sessionmaker(bind=engine, expire_on_commit=False)

    def init_schema(self) -> None:
        """Create all tables if they do not already exist."""
        Base.metadata.create_all(self._engine)

    @contextmanager
    def new_session(self) -> Iterable[Session]:
        session = self._Session()
        try:
            yield session
        finally:
            session.close()

    @contextmanager
    def session_scope(self) -> Iterable[Session]:
        session = self._Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def insert_prediction(
        self,
        prediction_id: PredictionId,
        model_id: str,
        dataset_hash: str,
        prediction: dict,
        content_hash: str,
        registered_at: datetime,
    ) -> PredictionRecord:
        with self.session_scope() as session:
            model = PredictionModel(
                id=str(prediction_id),
                model_id=model_id,
                dataset_hash=dataset_hash,
                prediction_json=prediction,
                content_hash=content_hash,
                registered_at=registered_at,
            )
            session.add(model)
            session.flush()
            return PredictionRecord(
                id=PredictionId(model.id),
                model_id=model.model_id,
                dataset_hash=model.dataset_hash,
                prediction=model.prediction_json,
                content_hash=model.content_hash,
                registered_at=model.registered_at,
            )

    def get_prediction(self, prediction_id: PredictionId) -> PredictionRecord | None:
        with self.new_session() as session:
            model = session.get(PredictionModel, str(prediction_id))
            if model is None:
                return None
            return PredictionRecord(
                id=PredictionId(model.id),
                model_id=model.model_id,
                dataset_hash=model.dataset_hash,
                prediction=model.prediction_json,
                content_hash=model.content_hash,
                registered_at=model.registered_at,
            )

    def list_predictions(self, model_id: str, start: datetime, end: datetime) -> list[PredictionRecord]:
        with self.new_session() as session:
            stmt = (
                select(PredictionModel)
                .where(PredictionModel.model_id == model_id)
                .where(PredictionModel.registered_at >= start)
                .where(PredictionModel.registered_at < end)
                .order_by(PredictionModel.registered_at.asc())
            )
            models = session.execute(stmt).scalars().all()
            return [
                PredictionRecord(
                    id=PredictionId(model.id),
                    model_id=model.model_id,
                    dataset_hash=model.dataset_hash,
                    prediction=model.prediction_json,
                    content_hash=model.content_hash,
                    registered_at=model.registered_at,
                )
                for model in models
            ]

    def insert_outcome(
        self,
        prediction_id: PredictionId,
        outcome: dict,
        observed_at: datetime,
        recorded_at: datetime,
    ) -> OutcomeRecord:
        with self.session_scope() as session:
            model = OutcomeModel(
                id=str(uuid4()),
                prediction_id=str(prediction_id),
                outcome_json=outcome,
                observed_at=observed_at,
                recorded_at=recorded_at,
            )
            session.add(model)
            try:
                session.flush()
            except IntegrityError as exc:
                raise OutcomeAlreadyRecordedError(
                    "Outcome already recorded for prediction"
                ) from exc
            return OutcomeRecord(
                id=model.id,
                prediction_id=PredictionId(model.prediction_id),
                outcome=model.outcome_json,
                observed_at=model.observed_at,
                recorded_at=model.recorded_at,
            )

    def get_outcome(self, prediction_id: PredictionId) -> OutcomeRecord | None:
        with self.new_session() as session:
            stmt = select(OutcomeModel).where(OutcomeModel.prediction_id == str(prediction_id))
            model = session.execute(stmt).scalar_one_or_none()
            if model is None:
                return None
            return OutcomeRecord(
                id=model.id,
                prediction_id=PredictionId(model.prediction_id),
                outcome=model.outcome_json,
                observed_at=model.observed_at,
                recorded_at=model.recorded_at,
            )

    def list_outcomes(self, prediction_ids: Iterable[PredictionId]) -> dict[PredictionId, OutcomeRecord]:
        ids = [str(pid) for pid in prediction_ids]
        if not ids:
            return {}
        with self.new_session() as session:
            stmt = select(OutcomeModel).where(OutcomeModel.prediction_id.in_(ids))
            models = session.execute(stmt).scalars().all()
            return {
                PredictionId(model.prediction_id): OutcomeRecord(
                    id=model.id,
                    prediction_id=PredictionId(model.prediction_id),
                    outcome=model.outcome_json,
                    observed_at=model.observed_at,
                    recorded_at=model.recorded_at,
                )
                for model in models
            }


def create_sqlite_engine(url: str, echo: bool = False) -> Engine:
    return create_engine(url, echo=echo, future=True)
