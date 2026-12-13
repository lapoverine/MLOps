"""Run the existing training pipeline and track its results over HTTP."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow
import yaml

from mlops.density_data import RAW, SPLITS


def main() -> None:
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    params = Path("params.yaml")
    config = yaml.safe_load(params.read_text(encoding="utf-8"))
    with mlflow.start_run(run_name="docker-compose-baseline") as run:
        mlflow.set_tag("execution.environment", "docker-compose-linux")
        mlflow.log_params(
            {
                f"{section}.{key}": json.dumps(value)
                if isinstance(value, list)
                else value
                for section, values in config.items()
                for key, value in values.items()
            }
        )
        for module, args in (
            ("density_data", ["prepare"]),
            ("density_data", ["split"]),
            ("density_train", []),
            ("density_evaluate", []),
        ):
            subprocess.run([sys.executable, "-m", f"mlops.{module}", *args], check=True)
        for label, path in (
            ("raw", RAW),
            ("train", SPLITS / "train.csv"),
            ("val", SPLITS / "val.csv"),
            ("test", SPLITS / "test.csv"),
        ):
            with path.open("rb") as stream:
                mlflow.set_tag(
                    f"data.{label}.md5", hashlib.file_digest(stream, "md5").hexdigest()
                )
        history = Path("reports/training.json")
        metrics_path = Path("reports/metrics.json")
        for row in json.loads(history.read_text(encoding="utf-8")):
            mlflow.log_metrics(
                {
                    "train_mse": row["train_mse"],
                    "val_mse": row["val_mse"],
                    "val_rmse": row["val_mse"] ** 0.5,
                },
                step=int(row["epoch"]),
            )
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        # Preserve the last-epoch curve value separately from the best-checkpoint metric.
        mlflow.log_metrics(
            {
                **{k: v for k, v in metrics.items() if k != "val_rmse"},
                "best_val_rmse": metrics["val_rmse"],
            }
        )
        for artifact in (params, history, metrics_path, Path("models/density.pt")):
            mlflow.log_artifact(str(artifact))
        receipt = {"run_id": run.info.run_id, "metrics": metrics}
        Path("reports/compose_run.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
