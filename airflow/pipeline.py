"""Run-local input and output checks in the isolated ML environment."""

import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

import yaml

from mlops.density_data import RAW, SPLITS, load_params, prepare


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(filename: str, run_id: str) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.csv", filename):
        raise ValueError("Expected a CSV basename")
    source = Path("/opt/des/input") / filename
    if source.is_symlink() or not source.is_file():
        raise ValueError("Expected a regular input file")
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        temporary = RAW.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(RAW)
    provenance = {"run_id": run_id, "filename": filename, "sha256": sha256(RAW)}
    Path("input.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    prepare()
    config = yaml.safe_load(Path("/opt/ml/params.yaml").read_text(encoding="utf-8"))
    config["train"].update(hidden_sizes=[32, 16], learning_rate=0.003)
    Path("params.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def read_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def report() -> None:
    import mlflow

    source = read_json("input.json")
    config = load_params()["train"]
    history = read_json("reports/training.json")
    metrics = read_json("reports/metrics.json")
    parity = read_json("reports/onnx_metrics.json")
    splits = read_json(str(SPLITS / "summary.json"))
    if len(history) != config["epochs"] or source["sha256"] != sha256(RAW):
        raise ValueError("Incomplete training or modified input")
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Non-finite evaluation metrics")
    if (
        metrics["best_epoch"] != parity["best_epoch"]
        or parity["validation_rows"] != splits["val"]["rows"]
        or not math.isclose(metrics["val_rmse"], parity["onnx_val_rmse"], abs_tol=1e-6)
        or not math.isfinite(parity["max_abs_error"])
    ):
        raise ValueError("Inconsistent evaluation and export reports")
    artifacts = {"checkpoint": "models/density.pt", "onnx": "models/density.onnx"}
    for kind, path in artifacts.items():
        if sha256(Path(path)) != parity[f"{kind}_sha256"]:
            raise ValueError(f"Unexpected {kind} digest")
    mlflow.set_experiment("des-airflow")
    with mlflow.start_run(run_name=source["run_id"]) as run:
        mlflow.log_params(config)
        mlflow.set_tag("dataset_sha256", source["sha256"])
        mlflow.log_metrics({**metrics, "onnx_max_abs_error": parity["max_abs_error"]})
        result = {
            "input": source,
            "directory": str(Path.cwd()),
            "training": config,
            "epochs_completed": len(history),
            "splits": splits,
            "metrics": metrics,
            "artifacts": artifacts,
            "export": parity,
            "mlflow_run_id": run.info.run_id,
        }
    text = json.dumps(result, indent=2, allow_nan=False)
    Path("reports/run.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "report":
        report()
    else:
        raise SystemExit("Expected validate or report")
