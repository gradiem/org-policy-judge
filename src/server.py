"""FastAPI serving layer for pre-execution policy evaluation, Prometheus metrics, and SIEM logging."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from src.inference import JudgeEngine, evaluate_request, load_engine
from src.schemas import EvaluateRequest, EvaluateResponse

DEFAULT_LOG_PATH = Path("logs/decisions.jsonl")
LATENCY_BUCKETS_MS = (5, 10, 20, 35, 50, 75, 100, 150, 250, 500, 1000, 2500)


def _append_audit_log(log_path: Path, request: EvaluateRequest, resp: EvaluateResponse) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool": request.candidate_call.tool,
        "decision": resp.decision,
        "violated_policy_ids": resp.violated_policy_ids,
        "risk_type": resp.risk_type,
        "latency_ms": resp.latency_ms,
        "calibrated_confidence": resp.calibrated_confidence,
        "decision_entropy": resp.decision_entropy,
        "escalated_by_calibration": resp.escalated_by_calibration,
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass
class _ServerState:
    engine: JudgeEngine | None = None
    requests_served: int = 0


def create_app(
    *,
    engine: JudgeEngine | None = None,
    log_path: Path | None = None,
) -> FastAPI:
    """Create a FastAPI app with isolated Prometheus registry and explicit engine lifecycle."""
    audit_path = log_path or Path(os.getenv("AUDIT_LOG_PATH", str(DEFAULT_LOG_PATH)))
    registry = CollectorRegistry()
    requests_total = Counter(
        "policy_judge_requests_total",
        "Total policy judge evaluations grouped by decision and candidate tool.",
        labelnames=["decision", "tool"],
        registry=registry,
    )
    latency_histogram = Histogram(
        "policy_judge_latency_ms",
        "End-to-end policy evaluation latency in milliseconds.",
        buckets=LATENCY_BUCKETS_MS,
        registry=registry,
    )
    state = _ServerState(engine=engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if state.engine is None:
            state.engine = load_engine()
        yield

    app = FastAPI(title="Pre-Execution Policy & Trajectory Judge", version="0.2.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok" if state.engine is not None else "initializing",
            "backend": state.engine.backend if state.engine is not None else None,
            "model_path": state.engine.model_path if state.engine is not None else None,
            "requests_served": state.requests_served,
        }

    @app.post("/evaluate", response_model=EvaluateResponse)
    def evaluate(request: EvaluateRequest) -> EvaluateResponse:
        if state.engine is None:
            state.engine = load_engine()

        resp = evaluate_request(state.engine, request)
        requests_total.labels(decision=resp.decision, tool=request.candidate_call.tool).inc()
        latency_histogram.observe(resp.latency_ms)
        state.requests_served += 1
        _append_audit_log(audit_path, request, resp)
        return resp

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
