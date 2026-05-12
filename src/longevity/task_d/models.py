from __future__ import annotations

from datetime import datetime
from typing import Any, Annotated, Literal, Union

from pydantic import BaseModel, Field


class Success(BaseModel):
    status: Literal["success"] = "success"
    data: list[Any]
    source: str
    fetched_at: datetime
    query_id: str


class Failure(BaseModel):
    status: Literal["failure"] = "failure"
    source: str
    status_code: int | None
    message: str
    fetched_at: datetime
    query_id: str


SearchResult = Annotated[Union[Success, Failure], Field(discriminator="status")]
