class SchedulerError(Exception):
    """Base error for Task C scheduler."""


class UnknownJobError(SchedulerError):
    """Raised when a job handle is unknown."""


class BudgetExceededError(SchedulerError):
    """Raised when a scheduler would exceed the credit budget."""


class InvalidPriorityError(SchedulerError):
    """Raised when a priority is not configured."""
