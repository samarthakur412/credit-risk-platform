"""
Enterprise Loan Default & Credit Risk Intelligence Platform — API.

Run locally:
    uvicorn api.main:app --reload --port 8000

Docs:
    http://localhost:8000/docs   (Swagger UI, auto-generated from the
                                   Pydantic schemas in api/schemas.py)
"""
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ApplicantFeatures, PredictionResponse, BatchPredictionRequest,
    BatchPredictionResponse, ModelInfoResponse, HealthResponse,
)
from api.inference import InferenceService

_service: InferenceService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service
    _service = InferenceService()  # load model artifacts once at startup
    yield
    _service = None


app = FastAPI(
    title="Credit Risk Intelligence API",
    description="Applicant default-risk scoring, explainability, credit scoring, "
                 "and approval recommendations for retail lending.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to specific origins in production
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_service() -> InferenceService:
    if _service is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return _service


@app.get("/", tags=["Health"])
def root():
    return {"message": "Credit Risk Intelligence API is running. See /docs for the API reference."}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    loaded = _service is not None
    return HealthResponse(
        status="ok" if loaded else "starting",
        model_loaded=loaded,
        model_name=_service.metadata["best_model"] if loaded else None,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
def model_info():
    return get_service().model_info()


@app.post("/predict", response_model=PredictionResponse, tags=["Scoring"])
def predict(applicant: ApplicantFeatures):
    """Score a single applicant: probability of default, credit score,
    risk band, approval recommendation, and top SHAP-based risk factors.

    This same endpoint powers the dashboard's What-If Simulator — every
    slider change in the UI is a fresh call to this endpoint.
    """
    service = get_service()
    try:
        result = service.predict(applicant.model_dump())
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"Scoring failed: {exc}") from exc
    return result


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Scoring"])
def predict_batch(request: BatchPredictionRequest):
    """Score up to 500 applicants in one call — used for portfolio-style
    batch scoring (e.g. re-scoring a book of existing loans overnight)."""
    service = get_service()
    results = []
    for applicant in request.applicants:
        results.append(service.predict(applicant.model_dump()))
    return BatchPredictionResponse(results=results, count=len(results))


@app.middleware("http")
async def add_process_time_header(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response
