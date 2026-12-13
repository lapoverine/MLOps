"""Serve the trained DES density ONNX model without training dependencies."""

import hashlib
import os
import socket
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

# Kept independent of density_data (pandas and scikit-learn are not needed here).
FEATURES = (
    "X#1 (molar fraction)",
    "X#2 (molar fraction)",
    "X#3 (molar fraction)",
    "I",
    "II",
    "III",
    "IV",
    "V",
    "Temperature, K",
    "NumHeteroatoms",
    "RingCount",
    "InertialShapeFactor",
    "SpherocityIndex",
)
Feature = Annotated[
    float, Field(strict=True, allow_inf_nan=False, ge=-3.4028234e38, le=3.4028234e38)
]
FeatureRow = Annotated[list[Feature], Field(min_length=13, max_length=13)]


class PredictionRequest(BaseModel):
    features: Annotated[list[FeatureRow], Field(min_length=1, max_length=256)]


class PredictionResponse(BaseModel):
    density: list[float]
    units: str = "g/cm^3"
    version: str


def create_app(model_path: Path | None = None) -> FastAPI:
    path = model_path or Path(os.getenv("MODEL_PATH", "models/density.onnx"))
    version = os.getenv("API_VERSION", "1.0.0")
    environment = os.getenv("APP_ENV", "local")
    api_key = os.getenv("DENSITY_API_KEY", "")
    require_key = os.getenv("REQUIRE_API_KEY", "false").lower() == "true"
    intra_threads = int(os.getenv("ORT_INTRA_OP_THREADS", "1"))
    inter_threads = int(os.getenv("ORT_INTER_OP_THREADS", "1"))
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def authorize(key: Annotated[str | None, Depends(key_header)]) -> None:
        if api_key and (
            key is None or not compare_digest(key.encode(), api_key.encode())
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        if require_key and not api_key:
            raise RuntimeError("DENSITY_API_KEY is required")
        if min(intra_threads, inter_threads) < 1:
            raise RuntimeError("ONNX Runtime thread counts must be positive")
        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_threads
        options.inter_op_num_threads = inter_threads
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].name != "features"
            or inputs[0].shape[1:] != [len(FEATURES)]
            or inputs[0].type != "tensor(float)"
            or len(outputs) != 1
            or outputs[0].name != "density"
            or outputs[0].shape[1:] != [1]
            or outputs[0].type != "tensor(float)"
        ):
            raise RuntimeError("Unexpected ONNX model signature")
        app.state.session = session
        app.state.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        yield

    app = FastAPI(title="DES Density API", version=version, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": version,
            "environment": environment,
            "pod": socket.gethostname(),
            "model_sha256": app.state.model_sha256,
        }

    @app.get("/features")
    def features() -> dict[str, list[str]]:
        return {"features": list(FEATURES)}

    @app.post(
        "/predict", response_model=PredictionResponse, dependencies=[Depends(authorize)]
    )
    def predict(payload: PredictionRequest) -> PredictionResponse:
        session: ort.InferenceSession = app.state.session
        batch = np.asarray(payload.features, dtype=np.float32)
        raw = session.run(["density"], {"features": batch})[0]
        if not isinstance(raw, np.ndarray) or raw.shape != (len(batch), 1):
            raise HTTPException(status_code=500, detail="Invalid model output shape")
        if not np.isfinite(raw).all():
            raise HTTPException(status_code=500, detail="Non-finite model output")
        return PredictionResponse(density=raw[:, 0].tolist(), version=version)

    return app


app = create_app()
