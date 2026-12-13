"""Compare HTTP predictions with local ONNX Runtime on validation samples."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort

from mlops.density_api import FEATURES


def get_json(url: str, payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--expected-version", default="1.0.0")
    parser.add_argument("--expected-environment")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    model = Path("models/density.onnx")
    health = get_json(f"{base}/health")
    assert health["status"] == "ok", health
    assert health["version"] == args.expected_version, health
    if args.expected_environment:
        assert health["environment"] == args.expected_environment, health
    assert health["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert get_json(f"{base}/features")["features"] == list(FEATURES)
    with Path("data/processed/splits/val.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:8]
    batch = np.asarray([[float(row[k]) for k in FEATURES] for row in rows], np.float32)
    assert batch.shape == (8, 13)
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    local = session.run(["density"], {"features": batch})[0]
    assert isinstance(local, np.ndarray)
    result = get_json(f"{base}/predict", {"features": batch.tolist()})
    remote = np.asarray(result["density"], dtype=np.float32)
    assert remote.shape == (8,)
    assert result["version"] == args.expected_version
    assert result["units"] == "g/cm^3"
    np.testing.assert_allclose(remote, local[:, 0], rtol=1e-5, atol=1e-6)
    print(
        json.dumps(
            {
                "status": "PASS",
                "health": health,
                "rows": len(batch),
                "max_abs_error": float(np.max(np.abs(remote - local[:, 0]))),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
