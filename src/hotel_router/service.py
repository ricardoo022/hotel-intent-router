"""FastAPI service: POST /predict routes one guest message to an intent."""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from hotel_router.model_loader import ModelInference
from hotel_router.validation import validate_message

DEFAULT_MODEL_PATH = "models/onnx/distilbert_varied_seed42.onnx"
DEFAULT_TEMPERATURE_PATH = "results/distilbert_temperature_scaling.json"


class PredictRequest(BaseModel):
    message: str


class PredictResponse(BaseModel):
    intent: str
    confidence: float
    latency_ms: float


def create_app(model_path: str, temperature_path: str = DEFAULT_TEMPERATURE_PATH) -> FastAPI:
    # Message text is never logged: keep the server loggers at WARNING or above.
    for name in ("uvicorn.access", "fastapi"):
        logging.getLogger(name).setLevel(logging.WARNING)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        temperature = json.loads(Path(temperature_path).read_text())["temperature"]
        app.state.model = ModelInference(model_path, temperature)
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health():
        # The lifespan loads the model before any request is served, so reaching here means ready.
        return {"status": "ready"}

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest):
        try:
            validate_message(request.message)
        except ValueError as error:
            return JSONResponse(status_code=400, content={"error": str(error)})
        intent, confidence, latency_ms = app.state.model.predict_timed(request.message)
        return PredictResponse(intent=intent, confidence=confidence, latency_ms=latency_ms)

    return app


# uvicorn entry point (`hotel_router.service:app`). The model loads at startup, not at import.
app = create_app(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
