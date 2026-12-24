"""The HTTP API: classify one message or a batch.

Message text never reaches the program's output or an error answer, because it may hold
personal data. If ACV_LOG_DIR is set, predictions are kept there with the personal data masked.

Run with: uvicorn --factory acv.api:create_app
"""

import logging
import os
import threading
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import AfterValidator, BaseModel, Field

from acv.prediction_log import PredictionLog
from acv.predictor import Answer, Predictor
from acv.text import clean_text

log = logging.getLogger("acv.api")

MAX_CHARS = 5000
PREDICTION_PATHS = ("/predict", "/predict/batch")
OWN_PATHS = ("/health", "/ready", "/metrics")  # called by machines all day, so not counted
SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
CONFIDENCE = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1)
PIECES = (1, 1.25, 1.5, 2, 2.5, 3, 4)
CHARS = (10, 25, 50, 100, 200, 400, 800, 1600, 5000)


@dataclass(frozen=True)
class Settings:
    model_dir: Path = Path("model")
    max_batch: int = 64
    threads: int = 0  # 0 = every core
    log_dir: Path | None = None  # None = keep nothing

    @classmethod
    def from_environment(cls) -> "Settings":
        return cls(
            model_dir=Path(os.environ.get("ACV_MODEL_DIR", cls.model_dir)),
            max_batch=int(os.environ.get("ACV_MAX_BATCH", cls.max_batch)),
            threads=int(os.environ.get("ACV_THREADS", cls.threads)),
            log_dir=Path(os.environ["ACV_LOG_DIR"]) if os.environ.get("ACV_LOG_DIR") else None,
        )


def _has_words(text: str) -> str:
    if not clean_text(text):
        raise ValueError("the message is empty")
    return text


Text = Annotated[str, Field(max_length=MAX_CHARS), AfterValidator(_has_words)]


class Message(BaseModel):
    text: Text


class Prediction(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class MessagePrediction(Prediction):
    model_version: str


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    model_version: str


def _shown(answer: Answer) -> dict:
    return {name: getattr(answer, name) for name in Prediction.model_fields}


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "acv_requests", "Requests answered", ["path", "status"], registry=self.registry
        )
        self.seconds = Histogram(
            "acv_request_seconds",
            "Time to answer",
            ["path"],
            buckets=SECONDS,
            registry=self.registry,
        )
        self.predictions = Counter(
            "acv_predictions", "Messages classified", ["label"], registry=self.registry
        )
        self.confidence = Histogram(
            "acv_confidence",
            "Probability of the chosen label",
            buckets=CONFIDENCE,
            registry=self.registry,
        )
        self.length = Histogram(
            "acv_message_length_chars", "Message length", buckets=CHARS, registry=self.registry
        )
        self.pieces = Histogram(
            "acv_pieces_per_word",
            "Pieces an average word was cut into; high for writing the model does not know",
            buckets=PIECES,
            registry=self.registry,
        )
        self.log_failures = Counter(
            "acv_prediction_log_failures",
            "Requests answered but not kept in the prediction log",
            registry=self.registry,
        )
        self.model = Gauge("acv_model_info", "Loaded model", ["version"], registry=self.registry)

    def record(self, texts: Sequence[str], answers: Sequence[Answer]) -> None:
        for text, answer in zip(texts, answers, strict=True):
            self.predictions.labels(answer.label).inc()
            self.confidence.observe(answer.confidence)
            self.length.observe(len(text))
            self.pieces.observe(answer.pieces_per_word)


class ModelHolder:
    """Loads the model in the background, so /health answers while it loads."""

    def __init__(self, settings: Settings, metrics: Metrics):
        self.status = "loading"
        self.predictor: Predictor | None = None
        self._settings, self._metrics = settings, metrics
        self._log = PredictionLog(settings.log_dir) if settings.log_dir else None

    def load(self) -> None:
        try:
            self.predictor = Predictor(self._settings.model_dir, self._settings.threads)
        except Exception:  # whatever went wrong, the API must say "not ready", not vanish
            self.status = "failed"
            log.exception("Could not load the model from %s", self._settings.model_dir)
            return
        self._metrics.model.labels(self.predictor.version).set(1)
        self.status = "ready"
        log.info("Loaded model %s", self.predictor.version)

    def predict(self, texts: Sequence[str]) -> tuple[list[Answer], str]:
        if self.predictor is None:
            raise HTTPException(503, f"The model is not ready: {self.status}")
        answers = self.predictor.predict(texts)
        self._metrics.record(texts, answers)
        self._keep(texts, answers)
        return answers, self.predictor.version

    def _keep(self, texts: Sequence[str], answers: Sequence[Answer]) -> None:
        if self._log is None:
            return
        try:
            self._log.write(texts, answers, self.predictor.version)
        except OSError as error:  # a full disk must not stop the answers
            self._metrics.log_failures.inc()
            log.error("Could not write the prediction log: %s", error)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_environment()
    metrics = Metrics()
    holder = ModelHolder(settings, metrics)

    class Batch(BaseModel):
        texts: Annotated[list[Text], Field(min_length=1, max_length=settings.max_batch)]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        threading.Thread(target=holder.load, daemon=True).start()
        yield

    app = FastAPI(title="Arabic Customer Voice", lifespan=lifespan)

    @app.middleware("http")
    async def measure(request: Request, call_next):
        path = request.url.path
        if path in OWN_PATHS:
            return await call_next(request)
        path = path if path in PREDICTION_PATHS else "other"
        start, status = time.perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metrics.seconds.labels(path).observe(time.perf_counter() - start)
            metrics.requests.labels(path, status).inc()

    @app.exception_handler(RequestValidationError)
    async def refuse(request: Request, error: RequestValidationError):
        # The default answer repeats the message that was sent.
        details = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in error.errors()]
        return JSONResponse({"detail": details}, status_code=422)

    # Plain `def`: the model keeps the processor busy, so FastAPI runs these in threads.
    @app.post("/predict")
    def predict(message: Message) -> MessagePrediction:
        [answer], version = holder.predict([message.text])
        return MessagePrediction(**_shown(answer), model_version=version)

    @app.post("/predict/batch")
    def predict_batch(batch: Batch) -> BatchPrediction:
        answers, version = holder.predict(batch.texts)
        return BatchPrediction(
            predictions=[Prediction(**_shown(answer)) for answer in answers], model_version=version
        )

    @app.get("/health")
    def health() -> dict:
        return {"status": "alive"}

    @app.get("/ready")
    def ready() -> JSONResponse:
        if holder.predictor is None:
            return JSONResponse({"status": holder.status}, status_code=503)
        return JSONResponse({"status": "ready", "model_version": holder.predictor.version})

    @app.get("/metrics")
    def show_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
