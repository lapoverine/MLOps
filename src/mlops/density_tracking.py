"""Track isolated density training experiments without changing DVC outputs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import mean_absolute_error, r2_score

from mlops.density_data import FEATURES, RAW, SPLITS, TARGET
from mlops.density_model import DensityMLP
from mlops.density_train import HISTORY_PATH, MODEL_PATH

EXPERIMENT = "des-density"
SWEEP: dict[str, dict[str, Any]] = {
    "baseline": {},
    "compact": {"hidden_sizes": [32, 16]},
    "wider": {"hidden_sizes": [128, 64]},
    "higher-lr": {"learning_rate": 0.003},
}


def md5(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def provenance(root: Path) -> dict[str, str]:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, encoding="utf-8"
        ).strip()

    return {
        "git.commit": git("rev-parse", "HEAD"),
        "git.branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git.dirty": str(bool(git("status", "--porcelain"))).lower(),
        "data.raw.md5": md5(root / RAW),
        "data.train.md5": md5(root / SPLITS / "train.csv"),
        "data.val.md5": md5(root / SPLITS / "val.csv"),
    }


def validation_metrics(work: Path) -> tuple[dict[str, float], str]:
    checkpoint = torch.load(work / MODEL_PATH, map_location="cpu", weights_only=True)
    if checkpoint["features"] != list(FEATURES):
        raise ValueError("Checkpoint feature schema mismatch")
    model = DensityMLP(len(FEATURES), checkpoint["hidden_sizes"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    data = pd.read_csv(work / SPLITS / "val.csv")
    x = torch.from_numpy(data[list(FEATURES)].to_numpy(dtype=np.float32, copy=True))
    target = data[TARGET].to_numpy(dtype=np.float64)
    with torch.no_grad():
        prediction = model(x).numpy().ravel()
    mse = float(np.mean((target - prediction) ** 2))
    metrics = {
        "best_epoch": float(checkpoint["epoch"]),
        "best_val_mse": mse,
        "best_val_rmse": mse**0.5,
        "best_val_mae": float(mean_absolute_error(target, prediction)),
        "best_val_r2": float(r2_score(target, prediction)),
    }
    summary = (
        f"{model}\nParameters: {sum(p.numel() for p in model.parameters())}\n"
        f"Python: {sys.version}\nPyTorch: {torch.__version__}\n"
    )
    return metrics, summary


def run_one(
    root: Path, name: str, overrides: dict[str, Any], tags: dict[str, str]
) -> dict[str, Any]:
    import mlflow

    config = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    config["train"].update(overrides)
    with tempfile.TemporaryDirectory(prefix="des-density-") as temp:
        work = Path(temp)
        (work / SPLITS).mkdir(parents=True)
        for split in ("train", "val"):
            shutil.copyfile(
                root / SPLITS / f"{split}.csv", work / SPLITS / f"{split}.csv"
            )
        params = work / "params.yaml"
        params.write_text(yaml.safe_dump(config), encoding="utf-8")
        with mlflow.start_run(run_name=name, tags=tags) as run:
            mlflow.log_params(
                {
                    f"{section}.{key}": json.dumps(value)
                    if isinstance(value, list)
                    else value
                    for section, values in config.items()
                    for key, value in values.items()
                }
            )
            subprocess.run(
                [sys.executable, "-m", "mlops.density_train"], cwd=work, check=True
            )
            history = json.loads((work / HISTORY_PATH).read_text(encoding="utf-8"))
            for row in history:
                mlflow.log_metrics(
                    {
                        "train_mse": row["train_mse"],
                        "val_mse": row["val_mse"],
                        "val_rmse": row["val_mse"] ** 0.5,
                    },
                    step=int(row["epoch"]),
                )
            metrics, summary = validation_metrics(work)
            mlflow.log_metrics(metrics)
            report = work / "validation_metrics.json"
            report.write_text(
                json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8"
            )
            description = work / "model_summary.txt"
            description.write_text(summary, encoding="utf-8")
            for artifact in (
                params,
                work / MODEL_PATH,
                work / HISTORY_PATH,
                report,
                description,
            ):
                mlflow.log_artifact(str(artifact))
            run_id = run.info.run_id
    return {"run_id": run_id, "run_name": name, **config["train"], **metrics}


def run_sweep(root: Path) -> pd.DataFrame:
    import mlflow

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )
    mlflow.set_experiment(EXPERIMENT)
    tags = provenance(root)
    tags["sweep.id"] = uuid4().hex
    rows = [run_one(root, name, overrides, tags) for name, overrides in SWEEP.items()]
    result = pd.DataFrame(rows).sort_values("best_val_rmse")
    output = root / "reports/mlflow_runs.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(
        result[
            ["run_name", "best_epoch", "best_val_rmse", "best_val_mae", "best_val_r2"]
        ].to_string(index=False)
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run_sweep(Path.cwd())


if __name__ == "__main__":
    main()
