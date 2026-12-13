"""Exercise the ASGI API with a small deterministic ONNX graph."""

import asyncio
import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from fastapi import FastAPI
from onnx import TensorProto, helper, numpy_helper
from starlette.types import Message, Scope

from mlops.density_api import FEATURES, create_app
from mlops.density_data import FEATURES as TRAINING_FEATURES


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    x = helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 13])
    y = helper.make_tensor_value_info("density", TensorProto.FLOAT, ["batch", 1])
    weights = numpy_helper.from_array(np.ones((13, 1), dtype=np.float32), "weights")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["features", "weights"], ["density"])],
        "test-density",
        [x],
        [y],
        [weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    path = tmp_path / "test.onnx"
    onnx.save(model, path)
    return path


def request(
    app: FastAPI, path: str, payload: dict | None = None, api_key: str | None = None
) -> tuple[int, dict]:
    """Use ASGI directly so the test needs no additional HTTP client dependency."""
    body = b"" if payload is None else json.dumps(payload).encode()
    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "GET" if payload is None else "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345),
        "server": ("test", 80),
    }
    if api_key is not None:
        scope["headers"] = [*scope["headers"], (b"x-api-key", api_key.encode())]
    messages: list[Message] = []
    received = False

    async def receive() -> Message:
        nonlocal received
        if received:
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: Message) -> None:
        messages.append(message)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await app(scope, receive, send)

    asyncio.run(run())
    status = next(m["status"] for m in messages if m["type"] == "http.response.start")
    content = b"".join(
        m.get("body", b"") for m in messages if m["type"] == "http.response.body"
    )
    return status, json.loads(content)


@pytest.mark.unit
def test_feature_order() -> None:
    assert FEATURES == TRAINING_FEATURES


@pytest.mark.integration
def test_health(model_path: Path) -> None:
    status, data = request(create_app(model_path), "/health")
    assert status == 200
    assert data["status"] == "ok"
    assert len(data["model_sha256"]) == 64
    assert data["version"]


@pytest.mark.integration
def test_features(model_path: Path) -> None:
    assert request(create_app(model_path), "/features") == (
        200,
        {"features": list(FEATURES)},
    )


@pytest.mark.integration
def test_predict(model_path: Path) -> None:
    status, data = request(
        create_app(model_path), "/predict", {"features": [[1.0] * 13, [2.0] * 13]}
    )
    assert status == 200
    assert data["density"] == [13.0, 26.0]
    assert data["units"] == "g/cm^3"


@pytest.mark.integration
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"features": []},
        {"features": [[1.0] * 12]},
        {"features": [["bad"] * 13]},
        {"features": [[1e40] * 13]},
        {"features": [[1.0] * 13] * 257},
    ],
)
def test_invalid_payload(model_path: Path, payload: dict) -> None:
    status, _ = request(create_app(model_path), "/predict", payload)
    assert status == 422


@pytest.mark.integration
@pytest.mark.parametrize(
    "key,expected", [(None, 401), ("wrong", 401), ("test-only-key", 200)]
)
def test_api_key(
    model_path: Path, monkeypatch: pytest.MonkeyPatch, key: str | None, expected: int
) -> None:
    monkeypatch.setenv("DENSITY_API_KEY", "test-only-key")
    monkeypatch.setenv("REQUIRE_API_KEY", "true")
    app = create_app(model_path)
    status, data = request(app, "/predict", {"features": [[1.0] * 13]}, api_key=key)
    assert status == expected
    if expected == 200:
        assert data["density"] == [13.0]


@pytest.mark.integration
def test_public_health_with_auth(
    model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DENSITY_API_KEY", "test-only-key")
    monkeypatch.setenv("REQUIRE_API_KEY", "true")
    assert request(create_app(model_path), "/health")[0] == 200


@pytest.mark.integration
def test_required_key_missing(
    model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DENSITY_API_KEY", raising=False)
    monkeypatch.setenv("REQUIRE_API_KEY", "true")
    with pytest.raises(RuntimeError, match="DENSITY_API_KEY is required"):
        request(create_app(model_path), "/health")
