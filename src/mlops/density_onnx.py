"""Export and validate density checkpoints as self-contained ONNX models."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

from mlops.density_data import FEATURES, SPLITS, TARGET
from mlops.density_model import DensityMLP
from mlops.density_train import MODEL_PATH

ONNX_PATH = Path("models/density.onnx")
REPORT_PATH = Path("reports/onnx_metrics.json")
BATCH_SIZES = (1, 8, 32, 64)
RTOL = 1e-5
ATOL = 1e-6


def load_checkpoint(path: Path) -> tuple[DensityMLP, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["features"] != list(FEATURES):
        raise ValueError("Checkpoint feature schema mismatch")
    model = DensityMLP(len(FEATURES), checkpoint["hidden_sizes"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def export_model(
    checkpoint_path: Path, output: Path, validation: Path
) -> dict[str, Any]:
    model, checkpoint = load_checkpoint(checkpoint_path)
    data = pd.read_csv(validation)
    x = data[list(FEATURES)].to_numpy(dtype=np.float32, copy=True)
    y = data[TARGET].to_numpy(dtype=np.float64)
    if len(x) < max(BATCH_SIZES):
        raise ValueError("Validation requires at least 64 rows")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite validation data")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.from_numpy(x[:8].copy()),),
        str(output),
        input_names=["features"],
        output_names=["density"],
        dynamo=True,
        verbose=False,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        external_data=False,
        opset_version=18,
    )
    graph = onnx.load(str(output))
    # Exporter stack traces contain absolute source paths from the build host.
    for node in graph.graph.node:
        for item in list(node.metadata_props):
            if item.key == "pkg.torch.onnx.stack_trace":
                node.metadata_props.remove(item)
    metadata = {item.key: item.value for item in graph.metadata_props}
    metadata.update(
        {
            "feature_names": json.dumps(list(FEATURES)),
            "target": TARGET,
            "checkpoint_epoch": str(checkpoint["epoch"]),
            "hidden_sizes": json.dumps(checkpoint["hidden_sizes"]),
        }
    )
    onnx.helper.set_model_props(graph, metadata)
    onnx.checker.check_model(graph)
    onnx.save_model(graph, str(output), save_as_external_data=False)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = model(torch.from_numpy(x)).numpy()
    comparisons = []
    for batch in (*BATCH_SIZES, len(x)):
        raw_prediction = session.run(["density"], {"features": x[:batch]})[0]
        if not isinstance(raw_prediction, np.ndarray):
            raise TypeError("Expected a NumPy array from ONNX Runtime")
        predicted = raw_prediction
        if predicted.shape != (batch, 1):
            raise ValueError(f"Unexpected ONNX output shape: {predicted.shape}")
        np.testing.assert_allclose(predicted, expected[:batch], rtol=RTOL, atol=ATOL)
        comparisons.append(
            {
                "batch_size": batch,
                "max_abs_error": float(np.max(np.abs(predicted - expected[:batch]))),
            }
        )
    with checkpoint_path.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with validation.open("rb") as stream:
        validation_hash = hashlib.file_digest(stream, "md5").hexdigest()
    with output.open("rb") as stream:
        onnx_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "hidden_sizes": checkpoint["hidden_sizes"],
        "best_epoch": int(checkpoint["epoch"]),
        "validation_rows": len(x),
        "pytorch_val_rmse": float(np.sqrt(np.mean((expected.ravel() - y) ** 2))),
        "onnx_val_rmse": float(np.sqrt(np.mean((predicted.ravel() - y) ** 2))),
        "max_abs_error": max(row["max_abs_error"] for row in comparisons),
        "batch_checks": comparisons,
        "rtol": RTOL,
        "atol": ATOL,
        "checkpoint_sha256": checkpoint_hash,
        "validation_md5": validation_hash,
        "onnx_sha256": onnx_hash,
        "onnx_bytes": output.stat().st_size,
    }


def export_run(run_id: str, output: Path, validation: Path) -> dict[str, Any]:
    import mlflow

    client = mlflow.MlflowClient()
    run = client.get_run(run_id)
    if run.info.status != "FINISHED":
        raise ValueError(f"Run {run_id} is not FINISHED")
    with tempfile.TemporaryDirectory(prefix="density-onnx-") as temp:
        path = Path(client.download_artifacts(run_id, "density.pt", temp))
        report = export_model(path, output, validation)
    logged_rmse = run.data.metrics["best_val_rmse"]
    if not np.isclose(report["pytorch_val_rmse"], logged_rmse, rtol=1e-5, atol=1e-7):
        raise ValueError("Checkpoint validation RMSE does not match the MLflow run")
    if run.data.tags.get("data.val.md5") != report["validation_md5"]:
        raise ValueError("Validation data checksum does not match the MLflow run")
    report.update({"run_id": run_id, "logged_val_rmse": logged_rmse})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, default=MODEL_PATH)
    source.add_argument("--run-id")
    parser.add_argument("--output", type=Path, default=ONNX_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--validation", type=Path, default=SPLITS / "val.csv")
    args = parser.parse_args()
    if args.run_id:
        result = export_run(args.run_id, args.output, args.validation)
    else:
        result = export_model(args.checkpoint, args.output, args.validation)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False)
    args.report.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
