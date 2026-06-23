"""FastAPI service exposing model inference, health and runtime metrics."""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.config import load_config
from src.modeling import predict_records

LOGGER = logging.getLogger(__name__)


class TicketInput(BaseModel):
    """Validated inference input available to a helpdesk system."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=10, max_length=2000)
    channel: Literal["email", "chat", "phone", "web"]
    customer_tier: Literal["free", "standard", "premium", "enterprise"]
    product_area: Literal["billing", "login", "payments", "performance", "security", "integrations"]
    affected_users: int = Field(ge=1, le=1_000_000)
    account_age_days: int = Field(ge=0, le=20_000)
    is_production: bool
    has_workaround: bool


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[TicketInput] = Field(min_length=1, max_length=100)


class PredictionItem(BaseModel):
    priority: Literal["low", "medium", "high"]
    confidence: float
    probabilities: dict[str, float]


class PredictResponse(BaseModel):
    count: int
    model_version: str
    predictions: list[PredictionItem]


class RuntimeMetrics:
    """Small in-memory metrics registry for the educational service."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.requests_total = 0
        self.errors_total = 0
        self.predictions_total = 0
        self.total_latency_ms = 0.0

    def record_request(self, latency_ms: float, error: bool) -> None:
        with self._lock:
            self.requests_total += 1
            self.total_latency_ms += latency_ms
            if error:
                self.errors_total += 1

    def record_predictions(self, count: int) -> None:
        with self._lock:
            self.predictions_total += count

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            average = self.total_latency_ms / self.requests_total if self.requests_total else 0.0
            return {
                "uptime_seconds": round(time.time() - self.started_at, 2),
                "requests_total": self.requests_total,
                "errors_total": self.errors_total,
                "predictions_total": self.predictions_total,
                "average_latency_ms": round(average, 3),
            }


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(config_path: str | Path = "configs/config.json") -> FastAPI:
    config_path = str(config_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config = load_config(config_path)
        model_path = Path(os.getenv("AIE_MODEL_PATH", config["artifacts"]["model_path"]))
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}. Run `python -m src.train` first.")
        app.state.config = config
        app.state.model = joblib.load(model_path)
        app.state.model_path = str(model_path)
        app.state.metadata = _load_json(Path(config["artifacts"]["metadata_path"]))
        app.state.runtime_metrics = RuntimeMetrics()
        LOGGER.info(
            "service_started model_path=%s model_version=%s",
            model_path,
            app.state.metadata.get("model_version", "unknown"),
        )
        yield
        LOGGER.info("service_stopped")

    app = FastAPI(
        title="Ticket Priority Triage API",
        description="Educational API for classifying synthetic support tickets.",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_observability(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            metrics = getattr(request.app.state, "runtime_metrics", None)
            if metrics is not None:
                metrics.record_request(latency_ms, error=status_code >= 400)
            LOGGER.info(
                "request_completed request_id=%s method=%s path=%s status=%s latency_ms=%.3f",
                request_id,
                request.method,
                request.url.path,
                status_code,
                latency_ms,
            )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        safe_errors = [
            {key: error.get(key) for key in ("loc", "msg", "type")}
            for error in exc.errors()
        ]
        LOGGER.warning("validation_failed path=%s errors=%s", request.url.path, safe_errors)
        return JSONResponse(status_code=422, content={"error": "Validation failed", "details": safe_errors})

    @app.get("/health", tags=["operations"])
    def health(request: Request) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": getattr(request.app.state, "model", None) is not None,
            "model_version": request.app.state.metadata.get("model_version", "unknown"),
            "service": request.app.state.config["project_name"],
        }

    @app.get("/metrics", tags=["operations"])
    def metrics(request: Request) -> dict[str, Any]:
        return request.app.state.runtime_metrics.snapshot()

    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict(payload: PredictRequest, request: Request) -> dict[str, Any]:
        records = [item.model_dump() for item in payload.items]
        predictions = predict_records(request.app.state.model, records)
        request.app.state.runtime_metrics.record_predictions(len(predictions))
        return {
            "count": len(predictions),
            "model_version": request.app.state.metadata.get("model_version", "unknown"),
            "predictions": predictions,
        }

    return app


app = create_app(os.getenv("AIE_CONFIG_PATH", "configs/config.json"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the FastAPI ticket-priority service")
    parser.add_argument("--config", default="configs/config.json", help="Path to JSON config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    level = os.getenv("AIE_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(level=getattr(logging, level, logging.INFO), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    host = os.getenv("AIE_SERVICE_HOST", config["service"]["host"])
    port = int(os.getenv("AIE_SERVICE_PORT", config["service"]["port"]))
    uvicorn.run(create_app(args.config), host=host, port=port, log_level=level.lower())


if __name__ == "__main__":
    main()
