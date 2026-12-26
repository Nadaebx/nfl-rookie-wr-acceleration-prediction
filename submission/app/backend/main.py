"""FastAPI service for the Phase 1 WR acceleration models.

Run from the submission folder:
    uvicorn app.backend.main:app --reload --port 8000

The service loads the two joblib pipelines, metadata.json and
sample_prospects.json once at startup.  It does not read the raw dataset.

Targets are stored adjusted (player mean - rookie class mean).  The API adds
the 2025 class mean back so the app still shows yd/s^2.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"

CONVENTIONAL_FEATURES = [
    "combine_height",
    "combine_weight",
    "arm_length",
    "hand_size",
    "forty",
    "ten_yd_split",
    "vertical",
    "broad_jump",
    "three_cone",
    "short_shuttle",
]
TRACKING_FEATURES = ["peak_speed", "a_p95", "t_to_90pct_peak"]
ALL_FEATURES = CONVENTIONAL_FEATURES + TRACKING_FEATURES

API_TO_MODEL = {
    "height_inches": "combine_height",
    "weight_lb": "combine_weight",
    "arm_length_inches": "arm_length",
    "hand_size_inches": "hand_size",
    "forty_yard_dash_seconds": "forty",
    "ten_yard_split_seconds": "ten_yd_split",
    "vertical_inches": "vertical",
    "broad_jump_inches": "broad_jump",
    "three_cone_seconds": "three_cone",
    "short_shuttle_seconds": "short_shuttle",
}
TRACKING_API_TO_MODEL = {
    "peak_speed": "peak_speed",
    "a_p95": "a_p95",
    "t_to_90pct_peak": "t_to_90pct_peak",
}


class TrackingFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    peak_speed: float | None = Field(
        None,
        ge=5,
        le=15,
        description="Peak speed in the forty-yard dash clip, yd/s",
    )
    a_p95: float | None = Field(
        None,
        ge=0,
        le=20,
        description="95th percentile acceleration in the clip, yd/s^2",
    )
    t_to_90pct_peak: float | None = Field(
        None,
        ge=0,
        le=6.5,
        description="Seconds from clip start to 90% of peak speed, s",
    )


class ProspectFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    height_inches: float = Field(
        ...,
        ge=60,
        le=90,
        description="Height, inches",
    )
    weight_lb: float = Field(
        ...,
        ge=150,
        le=400,
        description="Weight, pounds",
    )
    arm_length_inches: float | None = Field(
        None,
        ge=24,
        le=40,
        description="Arm length, inches",
    )
    hand_size_inches: float | None = Field(
        None,
        ge=6,
        le=12,
        description="Hand size, inches",
    )
    forty_yard_dash_seconds: float | None = Field(
        None,
        ge=3.5,
        le=6.5,
        description="Forty-yard dash, seconds",
    )
    ten_yard_split_seconds: float | None = Field(
        None,
        ge=1.0,
        le=2.5,
        description="Ten-yard split, seconds",
    )
    vertical_inches: float | None = Field(
        None,
        ge=20,
        le=60,
        description="Vertical jump, inches",
    )
    broad_jump_inches: float | None = Field(
        None,
        ge=90,
        le=160,
        description="Broad jump, inches",
    )
    three_cone_seconds: float | None = Field(
        None,
        ge=6.0,
        le=12.0,
        description="Three-cone drill, seconds",
    )
    short_shuttle_seconds: float | None = Field(
        None,
        ge=3.0,
        le=7.0,
        description="Short shuttle, seconds",
    )
    tracking: TrackingFeatures | None = None
    # Tracking fields may also be supplied at top level for convenience.
    peak_speed: float | None = None
    a_p95: float | None = None
    t_to_90pct_peak: float | None = None


class PredictionResponse(BaseModel):
    prediction: float
    unit: str
    model_used: str
    typical_error: float
    imputed_fields: list[str]
    warnings: list[str]


def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models_loaded = False
    app.state.models: dict[str, Any] = {}
    app.state.metadata: dict[str, Any] = {}
    app.state.samples: dict[str, Any] = {}
    app.state.load_error: str | None = None
    try:
        app.state.models["ridge_conventional"] = joblib.load(
            MODELS_DIR / "model_conventional.joblib"
        )
        app.state.models["ridge_tracking"] = joblib.load(
            MODELS_DIR / "model_tracking.joblib"
        )
        app.state.metadata = _read_json(MODELS_DIR / "metadata.json")
        app.state.samples = _read_json(MODELS_DIR / "sample_prospects.json")
        app.state.models_loaded = True
    except Exception as exc:  # pragma: no cover - startup diagnostics
        app.state.load_error = str(exc)
    yield


app = FastAPI(title="NFL WR Acceleration API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    details = []
    for error in exc.errors():
        loc = [str(item) for item in error["loc"] if item != "body"]
        field = ".".join(loc) if loc else "request"
        details.append(f"{field}: {error['msg']}")
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid input", "details": details},
    )


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if app.state.models_loaded else "not ready",
        "models_loaded": bool(app.state.models_loaded),
        "models": sorted(app.state.models.keys()),
        "metadata_loaded": bool(app.state.metadata),
        "samples_loaded": bool(app.state.samples),
    }


@app.get("/insights")
def insights() -> dict[str, Any]:
    if not app.state.models_loaded:
        return JSONResponse(
            status_code=503,
            content={"error": "Models are not loaded", "details": [app.state.load_error]},
        )
    path = MODELS_DIR / "insights.json"
    if not path.exists():
        return JSONResponse(
            status_code=404,
            content={"error": "Insights not available"},
        )
    return _read_json(path)


@app.get("/samples")
def samples() -> dict[str, Any]:
    if not app.state.models_loaded:
        return JSONResponse(
            status_code=503,
            content={"error": "Models are not loaded", "details": [app.state.load_error]},
        )
    return app.state.samples


@app.post("/predict", response_model=PredictionResponse)
def predict(features: ProspectFeatures, request: Request) -> PredictionResponse:
    if not app.state.models_loaded:
        return JSONResponse(
            status_code=503,
            content={
                "error": "Models are not loaded",
                "details": [getattr(app.state, "load_error", "Unknown startup error")],
            },
        )

    metadata = app.state.metadata
    class_means = metadata.get("class_means", {})
    add_back_class = metadata.get("add_back_class", 2025)
    add_back_mean = float(class_means.get(str(add_back_class), 0.0))

    conventional_values = {
        API_TO_MODEL[api_name]: getattr(features, api_name)
        for api_name in API_TO_MODEL
    }
    missing_conventional = [
        api_name
        for api_name, model_name in API_TO_MODEL.items()
        if conventional_values[model_name] is None
    ]

    # Collect tracking values from either the nested block or top-level fields.
    tracking_from_block: dict[str, float | None] = {}
    missing_tracking: list[str] = []
    if features.tracking is not None:
        tracking_from_block = {
            TRACKING_API_TO_MODEL[api_name]: getattr(features.tracking, api_name)
            for api_name in TRACKING_API_TO_MODEL
        }
        missing_tracking = [
            api_name
            for api_name, value in tracking_from_block.items()
            if value is None
        ]

    tracking_top: dict[str, float | None] = {
        api_name: getattr(features, api_name) for api_name in TRACKING_API_TO_MODEL
    }
    # Merge: nested block takes precedence; fall back to top-level.
    tracking_values: dict[str, float | None] = {}
    for api_name in TRACKING_API_TO_MODEL:
        block_val = tracking_from_block.get(api_name)
        top_val = tracking_top.get(api_name)
        if block_val is not None and top_val is not None and block_val != top_val:
            return JSONResponse(status_code=422, content={"error": "Invalid input", "details": [f"Conflicting tracking values for {api_name}"]})
        tracking_values[api_name] = (
            block_val if block_val is not None else top_val
        )
    missing_tracking = [
        api_name
        for api_name, value in tracking_values.items()
        if value is None
    ]

    tracking_complete = not missing_tracking

    warnings: list[str] = []
    if not tracking_complete:
        if features.tracking is not None or any(v is not None for v in tracking_top.values()):
            warnings.append(
                "Tracking block is incomplete; the conventional model was used."
            )
        else:
            warnings.append("No tracking block provided; the conventional model was used.")

    if tracking_complete:
        model_key = "ridge_tracking"
        pipeline = app.state.models[model_key]
        model_features = ALL_FEATURES
        input_data = {**conventional_values, **tracking_values}
        imputed_fields = list(missing_conventional)
    else:
        model_key = "ridge_conventional"
        pipeline = app.state.models[model_key]
        model_features = CONVENTIONAL_FEATURES
        input_data = conventional_values
        imputed_fields = list(missing_conventional)

    # Warn for every supplied value outside its training range.
    for api_name, model_name in API_TO_MODEL.items():
        value = getattr(features, api_name)
        if value is None or model_name not in metadata.get("training_min", {}):
            continue
        low = metadata["training_min"][model_name]
        high = metadata["training_max"][model_name]
        if low is None or high is None:
            continue
        if value < low or value > high:
            warnings.append(
                f"{api_name} ({value:g}) is outside the training range "
                f"[{low:g}, {high:g}]."
            )

    if features.tracking is not None:
        for api_name, model_name in TRACKING_API_TO_MODEL.items():
            value = getattr(features.tracking, api_name)
            if value is None or model_name not in metadata.get("training_min", {}):
                continue
            low = metadata["training_min"][model_name]
            high = metadata["training_max"][model_name]
            if low is None or high is None:
                continue
            if value < low or value > high:
                warnings.append(
                    f"tracking.{api_name} ({value:g}) is outside the training "
                    f"range [{low:g}, {high:g}]."
                )
    for api_name in TRACKING_API_TO_MODEL:
        model_name = TRACKING_API_TO_MODEL[api_name]
        value = getattr(features, api_name)
        if value is None or model_name not in metadata.get("training_min", {}):
            continue
        low = metadata["training_min"][model_name]
        high = metadata["training_max"][model_name]
        if low is None or high is None:
            continue
        if value < low or value > high:
            warnings.append(
                f"{api_name} ({value:g}) is outside the training range "
                f"[{low:g}, {high:g}]."
            )

    frame = pd.DataFrame([input_data], columns=model_features)
    prediction_adjusted = float(pipeline.predict(frame)[0])
    # Add the 2025 class mean back so the app shows yd/s^2.
    prediction = prediction_adjusted + add_back_mean
    typical_error = float(metadata["cv_mae"][model_key])

    return PredictionResponse(
        prediction=prediction,
        unit="yd/s^2",
        model_used=model_key,
        typical_error=typical_error,
        imputed_fields=imputed_fields,
        warnings=warnings,
    )