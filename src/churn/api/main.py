"""The FastAPI application that serves predictions.

WHY THIS FILE EXISTS
--------------------
A trained model sitting in a file is useless to the rest of the company. To be
*used*, it has to be reachable — usually as an HTTP API that other systems can
call. This module wraps the model in a small, production-shaped web service.

Production concerns handled here (not just "it returns a number"):

  * STARTUP LOADING — the model is loaded once when the service boots, not on
    every request (loading per request would be painfully slow).
  * HEALTH CHECKS — /health lets an orchestrator (Docker, Kubernetes) know the
    service is alive and the model is loaded, so it only sends traffic when
    ready and restarts it if it dies.
  * INPUT VALIDATION — handled by the Pydantic schemas (see schemas.py).
  * OBSERVABILITY — /metrics exposes Prometheus counters/timers so you can SEE,
    in Grafana, how many predictions you serve, how fast, and what the model is
    predicting. You cannot operate what you cannot observe.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from churn.api.schemas import CustomerFeatures, PredictionResponse
from churn.config import settings
from churn.data import FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("churn.api")

# --- Prometheus metrics ----------------------------------------------------
# These are the numbers Prometheus scrapes from /metrics and Grafana charts.
PREDICTION_COUNT = Counter(
    "churn_predictions_total",
    "Total number of predictions served",
    ["outcome"],  # labelled "churn" or "stay" so we can chart the mix
)
PREDICTION_LATENCY = Histogram(
    "churn_prediction_latency_seconds",
    "Time spent producing a prediction",
)
PREDICTED_PROBABILITY = Histogram(
    "churn_predicted_probability",
    "Distribution of predicted churn probabilities",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

# A tiny mutable holder for the loaded model. Filled in at startup.
STATE: dict[str, object] = {"model": None, "version": "unknown"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup, release it at shutdown."""
    if settings.model_path.exists():
        STATE["model"] = joblib.load(settings.model_path)
        # Use the file's modification time as a simple, honest version string.
        STATE["version"] = time.strftime(
            "%Y%m%d-%H%M%S", time.localtime(settings.model_path.stat().st_mtime)
        )
        log.info("Loaded model (version %s)", STATE["version"])
    else:
        log.warning("No model found at %s — run `make train` first.", settings.model_path)
    yield
    STATE["model"] = None


app = FastAPI(
    title="Churn Prediction API",
    description="Predicts the probability that a customer will churn.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", tags=["info"])
def root() -> dict[str, str]:
    """Human-friendly landing info."""
    return {
        "service": "churn-prediction",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/health", tags=["info"])
def health() -> dict[str, object]:
    """Readiness probe: is the service up AND is a model loaded?"""
    model_ready = STATE["model"] is not None
    return {
        "status": "ok" if model_ready else "model_not_loaded",
        "model_loaded": model_ready,
        "model_version": STATE["version"],
    }


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(features: CustomerFeatures) -> PredictionResponse:
    """Predict churn for a single customer."""
    model = STATE["model"]
    if model is None:
        # 503 = "service not ready yet", the correct code for a missing model.
        raise HTTPException(status_code=503, detail="Model not loaded. Train it first.")

    start = time.perf_counter()

    # Build a one-row DataFrame with columns in the exact training order.
    row = pd.DataFrame([features.model_dump()])[FEATURES]
    probability = float(model.predict_proba(row)[0, 1])
    prediction = probability >= 0.5

    # Record observability metrics.
    PREDICTION_LATENCY.observe(time.perf_counter() - start)
    PREDICTED_PROBABILITY.observe(probability)
    PREDICTION_COUNT.labels(outcome="churn" if prediction else "stay").inc()

    return PredictionResponse(
        churn_probability=round(probability, 4),
        churn_prediction=prediction,
        model_version=str(STATE["version"]),
    )


@app.get("/metrics", tags=["info"])
def metrics() -> Response:
    """Expose metrics in the Prometheus text format for scraping."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
