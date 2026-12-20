import os
from contextlib import asynccontextmanager
from datetime import UTC
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from .explain import explain
from .llm import Chat
from .model import THRESHOLD, detector
from .store import Conflict, Store, now


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    timestamp: AwareDatetime
    amount: float = Field(ge=0.01, le=1e9, strict=True)
    median_30d: float = Field(ge=0.01, le=1e9, strict=True)
    prior_hour: int = Field(ge=0, le=10000, strict=True)
    failed_logins: int = Field(ge=0, le=1000, strict=True)
    new_device: bool = Field(strict=True)
    cross_border: bool = Field(strict=True)

    @field_validator("timestamp", mode="before")
    @classmethod
    def iso_time(cls, value):
        if not isinstance(value, str) or "T" not in value:
            raise ValueError("Supply an ISO timestamp with an offset")
        return value

    @field_validator("timestamp")
    @classmethod
    def utc(cls, value):
        if not 2000 <= value.year <= 2100:
            raise ValueError("Event outside the demo calendar")
        return value.astimezone(UTC)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["dismissed", "confirmed"]


Status = Literal["clear", "pending", "dismissed", "confirmed"]


def create_app(database=None, chat=None):
    db = Store(database or os.getenv("DATABASE_URL", "sqlite:///monitor.db"))

    @asynccontextmanager
    async def lifespan(app):
        db.init()
        detector()
        yield

    api = FastAPI(title="Transaction monitor", version="1.0.0", lifespan=lifespan)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            {
                "detail": "Invalid transaction or review. Check the schema, bounds and timestamp."
            },
            422,
        )

    @api.get("/health")
    def health():
        return {
            "status": "ready",
            "threshold": THRESHOLD,
            "generation": "llm" if chat else "template",
        }

    @api.post("/transactions", status_code=201)
    def add(event: Transaction):
        if db.get(event.id):
            raise HTTPException(409, "Duplicate ID")
        row = event.model_dump(mode="json")
        result = detector().score(pd.DataFrame([row]))[0]
        note = explain(result, chat)
        item = {
            **row,
            **result,
            **note,
            "created": now(),
            "status": "pending" if result["suspicious"] else "clear",
        }
        try:
            return db.add(item, "flagged" if item["suspicious"] else "clear")
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.get("/transactions")
    def transactions(
        status: Status | None = None,
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ):
        return db.list(status, limit, offset)

    @api.get("/transactions/{event_id}")
    def detail(event_id: str):
        item = db.get(event_id)
        if not item:
            raise HTTPException(404, "Unknown transaction")
        return item

    @api.post("/transactions/{event_id}/review")
    def close(event_id: str, review: Review):
        try:
            return db.transition(
                event_id, "pending", {"status": review.decision, "reviewed_at": now()}
            )
        except KeyError as exc:
            raise HTTPException(404, "Unknown transaction") from exc
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.get("/analytics")
    def analytics():
        counts = db.summarize()
        totals = {
            s: sum(r["count"] for r in counts if r["status"] == s)
            for s in ("pending", "confirmed", "dismissed", "clear")
        }
        total = sum(totals.values())
        return {
            **totals,
            "total": total,
            "alerts": total - totals["clear"],
            "alert_rate": round(1 - totals["clear"] / total, 4) if total else 0,
        }

    return api


app = create_app(chat=Chat.from_env())
