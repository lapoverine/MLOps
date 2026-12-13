"""Register validated ONNX candidates and select the best by validation RMSE."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mlflow
import mlflow.onnx
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from mlflow.models import infer_signature

from mlops.density_data import FEATURES, SPLITS, TARGET

MODEL_NAME = "des-density-onnx"
CANDIDATES = Path("models/hw07")
REPORT = Path("reports/registry.json")


def digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def predict(model: onnx.ModelProto, x: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    result = session.run(["density"], {"features": x})[0]
    if not isinstance(result, np.ndarray) or result.shape != (len(x), 1):
        raise ValueError("Invalid ONNX prediction shape or type")
    if not np.isfinite(result).all():
        raise ValueError("Non-finite ONNX predictions")
    return result


def register_candidate(
    directory: Path, candidate: str, validation: Path, model_name: str
) -> dict[str, Any]:
    client = mlflow.MlflowClient()
    path = directory / f"{candidate}.onnx"
    report = json.loads(
        (directory / f"{candidate}_metrics.json").read_text(encoding="utf-8")
    )
    run_id = report["run_id"]
    run = client.get_run(run_id)
    checksum = digest(path)
    val_hash = digest(validation, "md5")
    if run.info.status != "FINISHED" or checksum != report["onnx_sha256"]:
        raise ValueError("Invalid source run or ONNX checksum")
    if val_hash != report["validation_md5"] or val_hash != run.data.tags.get(
        "data.val.md5"
    ):
        raise ValueError("Validation checksum mismatch")
    data = pd.read_csv(validation)
    x = data[list(FEATURES)].to_numpy(dtype=np.float32, copy=True)
    y = data[TARGET].to_numpy(dtype=np.float64)
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    metadata = {item.key: item.value for item in graph.metadata_props}
    if json.loads(metadata["feature_names"]) != list(FEATURES):
        raise ValueError("ONNX feature schema mismatch")
    expected = predict(graph, x)
    rmse = float(np.sqrt(np.mean((expected.ravel() - y) ** 2)))
    if not np.isclose(rmse, run.data.metrics["best_val_rmse"], rtol=1e-5, atol=1e-6):
        raise ValueError("ONNX RMSE does not match the source training run")
    tags = {
        "source_run_id": run_id,
        "onnx_sha256": checksum,
        "validation_md5": val_hash,
        "validation_rmse": str(rmse),
        "candidate": candidate,
    }
    versions = client.search_model_versions(f"name = '{model_name}'")
    existing = [
        item
        for item in versions
        if item.tags.get("source_run_id") == run_id
        and item.tags.get("onnx_sha256") == checksum
    ]
    if existing:
        registered = max(existing, key=lambda item: int(item.version))
    else:
        mlflow.set_experiment("des-density-registry")
        with mlflow.start_run(run_name=f"package-{candidate}", tags=tags):
            info = mlflow.onnx.log_model(
                graph,
                name="onnx-model",
                signature=infer_signature(
                    {"features": x[:8]}, {"density": expected[:8]}
                ),
                input_example={"features": x[:8]},
                onnx_execution_providers=["CPUExecutionProvider"],
                save_as_external_data=False,
                pip_requirements=[
                    f"{package}=={version(package)}"
                    for package in ("mlflow", "onnx", "onnxruntime", "numpy")
                ],
                metadata=tags,
            )
            registered = mlflow.register_model(info.model_uri, model_name, tags=tags)
    uri = f"models:/{model_name}/{registered.version}"
    loaded = mlflow.onnx.load_model(uri)
    actual = predict(loaded, x)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    return {
        "candidate": candidate,
        "version": str(registered.version),
        "source_run_id": run_id,
        "onnx_sha256": checksum,
        "validation_rmse": rmse,
        "registry_max_abs_error": float(np.max(np.abs(actual - expected))),
        "reused": bool(existing),
    }


def register_all(directory: Path, validation: Path, model_name: str) -> dict[str, Any]:
    rows = [
        register_candidate(directory, name, validation, model_name)
        for name in ("baseline", "compact")
    ]
    best = min(rows, key=lambda row: row["validation_rmse"])
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(model_name, "champion", best["version"])
    selected = client.get_model_version_by_alias(model_name, "champion")
    if str(selected.version) != best["version"]:
        raise RuntimeError("Champion alias verification failed")
    return {"model_name": model_name, "champion": best["version"], "versions": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=CANDIDATES)
    parser.add_argument("--validation", type=Path, default=SPLITS / "val.csv")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    result = register_all(args.directory, args.validation, args.model_name)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False)
    args.report.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
