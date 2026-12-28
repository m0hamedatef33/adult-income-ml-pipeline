"""FastAPI inference service for the Adult Census Income ML pipeline."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .predict import load_artifact, predict_records

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")

app = FastAPI(
    title="Adult Census Income ML API",
    version=__version__,
    description=(
        "Production-style FastAPI service exposing a scikit-learn income-band "
        "classification pipeline. Intended strictly for educational benchmarking."
    ),
)


class CensusRecord(BaseModel):
    age: int = Field(..., ge=17, le=100, examples=[39])
    workclass: Optional[str] = Field("Private", examples=["Private"])
    fnlwgt: int = Field(..., ge=1, examples=[189778])
    education: str = Field(..., examples=["Bachelors"])
    education_num: int = Field(..., ge=1, le=16, examples=[13])
    marital_status: str = Field(..., examples=["Married-civ-spouse"])
    occupation: Optional[str] = Field("Exec-managerial", examples=["Exec-managerial"])
    relationship: str = Field(..., examples=["Husband"])
    race: str = Field(..., examples=["White"])
    sex: str = Field(..., examples=["Male"])
    capital_gain: int = Field(0, ge=0, examples=[0])
    capital_loss: int = Field(0, ge=0, examples=[0])
    hours_per_week: int = Field(..., ge=1, le=99, examples=[45])
    native_country: Optional[str] = Field("United-States", examples=["United-States"])


class BatchRequest(BaseModel):
    records: list[CensusRecord] = Field(..., min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    probability_gt_50k: float
    prediction: str
    predicted_class: int
    threshold_used: float


@lru_cache(maxsize=1)
def get_artifact() -> dict[str, Any]:
    return load_artifact(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "adult-income-ml-api", "version": __version__}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    try:
        art = get_artifact()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "model_name": art["model_name"],
        "threshold": art["threshold"],
        "trained_at_utc": art["trained_at_utc"],
        "test_roc_auc": art["test_roc_auc"],
        "features": art["features"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(record: CensusRecord) -> PredictionResponse:
    try:
        art = get_artifact()
        out = predict_records([record.model_dump()], art)[0]
        return PredictionResponse(**out)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(req: BatchRequest) -> list[PredictionResponse]:
    try:
        art = get_artifact()
        outputs = predict_records([r.model_dump() for r in req.records], art)
        return [PredictionResponse(**o) for o in outputs]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
