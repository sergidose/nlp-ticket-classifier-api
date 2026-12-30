"""HTTP API."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI
from prometheus_client import Counter
from pydantic import BaseModel, Field, StringConstraints

from . import ops
from .model import top_predictions
from .train import load

Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Request(BaseModel):
    texts: list[Message] = Field(min_length=1, max_length=100)


class Intent(BaseModel):
    intent: str
    confidence: float


class Prediction(BaseModel):
    intent: str
    confidence: float
    needs_person: bool = Field(description="True if the confidence is below the chosen threshold")
    alternatives: list[Intent]


def create_app(model_dir: Path | None = None) -> FastAPI:
    folder = model_dir or Path(os.environ.get("MODEL_DIR", "models"))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Without a model there is nothing to serve, so fail at start and not on each request.
        app.state.model, app.state.info = load(folder)
        yield

    app = FastAPI(title="Ticket classifier", version="2.0.0", lifespan=lifespan)
    registry = ops.install(app)
    # If the share of messages for a person grows, the messages have changed: train again.
    messages = Counter("messages_total", "Messages classified", ["needs_person"], registry=registry)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model", dependencies=[Depends(ops.require_api_key)])
    def model() -> dict[str, Any]:
        info: dict[str, Any] = app.state.info
        return info

    @app.post("/predict", dependencies=[Depends(ops.require_api_key)])
    def predict(request: Request) -> list[Prediction]:
        threshold = app.state.info["threshold"]
        predictions = [
            Prediction(
                intent=best[0],
                confidence=best[1],
                needs_person=best[1] < threshold,
                alternatives=[Intent(intent=i, confidence=c) for i, c in others],
            )
            for best, *others in top_predictions(app.state.model, list(request.texts))
        ]
        for prediction in predictions:
            messages.labels(str(prediction.needs_person).lower()).inc()
        return predictions

    return app
