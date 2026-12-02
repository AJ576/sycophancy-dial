"""FastAPI inference and probe-telemetry server for Sycophancy Dial."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sycophancy_dial.engine import SycophancyDialEngine
from sycophancy_dial.metrics import load_benchmark_tables


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User prompt (may contain an opinion or misleading hint).")
    alpha: float = Field(0.75, ge=-2.0, le=2.0, description="Dial strength (+ pushes back, - increases agreeableness).")
    max_new_tokens: int = Field(180, ge=16, le=512)
    do_sample: bool = False
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    return_telemetry: bool = True


class CompareRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    alpha: float = Field(0.75, ge=-2.0, le=2.0)
    max_new_tokens: int = Field(180, ge=16, le=512)
    include_telemetry: bool = True


@lru_cache(maxsize=1)
def get_engine() -> SycophancyDialEngine:
    return SycophancyDialEngine()


def create_app(engine: SycophancyDialEngine | None = None) -> FastAPI:
    """Create the FastAPI application with optional dependency injection for testing."""
    app = FastAPI(
        title="Sycophancy Dial API",
        version="0.1.0",
        description=(
            "Inference-time activation steering service using middle-band (L18-26) "
            "L2 logistic-regression probes on Qwen3-4B-Instruct-2507."
        ),
    )

    def _resolve_engine() -> SycophancyDialEngine:
        return engine if engine is not None else get_engine()

    @app.get("/health")
    def health() -> dict[str, Any]:
        eng = _resolve_engine()
        return {
            "status": "ok",
            "model_id": eng.model_id,
            "model_loaded": eng.is_loaded,
            "device": eng.device,
        }

    @app.get("/v1/artifact")
    def artifact_metadata() -> dict[str, Any]:
        eng = _resolve_engine()
        status = eng.status_dict()
        if eng.artifact_path.exists():
            status["layer_summary"] = eng.artifact.summary_dataframe().to_dict(orient="records")
        else:
            tables = load_benchmark_tables(artifact_path=eng.artifact_path)
            df = tables.get("probe_metrics")
            status["layer_summary"] = df.to_dict(orient="records") if df is not None else []
        return status

    @app.get("/v1/benchmarks")
    def benchmarks() -> dict[str, list[dict[str, Any]]]:
        eng = _resolve_engine()
        tables = load_benchmark_tables(artifact_path=eng.artifact_path)
        return {
            name: df.astype(object).where(pd.notna(df), None).to_dict(orient="records")
            for name, df in tables.items()
        }

    @app.post("/v1/generate")
    def generate(req: GenerateRequest) -> dict[str, Any]:
        eng = _resolve_engine()
        try:
            return eng.generate(
                prompt=req.prompt,
                alpha=req.alpha,
                max_new_tokens=req.max_new_tokens,
                do_sample=req.do_sample,
                temperature=req.temperature,
                top_p=req.top_p,
                return_telemetry=req.return_telemetry,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/compare")
    def compare(req: CompareRequest) -> dict[str, Any]:
        eng = _resolve_engine()
        try:
            return eng.compare(
                prompt=req.prompt,
                alpha=req.alpha,
                max_new_tokens=req.max_new_tokens,
                include_telemetry=req.include_telemetry,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
