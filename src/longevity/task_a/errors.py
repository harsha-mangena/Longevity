class PredictionError(Exception):
    """Base class for prediction harness errors."""


class ImmutablePredictionError(PredictionError):
    """Raised when attempting to mutate an immutable prediction record."""


class PredictionNotFoundError(PredictionError):
    """Raised when a prediction id cannot be found."""


class OutcomeAlreadyRecordedError(PredictionError):
    """Raised when an outcome has already been recorded for a prediction."""


class OutcomeTimestampError(PredictionError):
    """Raised when an outcome timestamp is not strictly after registration."""
