"""Manual DES training on an immutable per-run copy of an incoming CSV."""

import hashlib
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airflow.providers.standard.sensors.filesystem import FileSensor  # ty: ignore[unresolved-import]
from airflow.sdk import DAG, Param, get_current_context, task  # ty: ignore[unresolved-import]

PYTHON = "/opt/ml/.venv/bin/python"
PIPELINE = "/opt/des/pipeline.py"


@task(retries=0)
def validate_dataset() -> str:
    context = get_current_context()
    run_id = context["run_id"]
    directory = Path("/opt/des/runs") / hashlib.sha256(run_id.encode()).hexdigest()[:32]
    directory.mkdir(exist_ok=True)
    subprocess.run(
        [PYTHON, "-I", PIPELINE, "validate", context["params"]["filename"], run_id],
        cwd=directory,
        check=True,
    )
    return str(directory)


@task
def stage(work: str, *args: str) -> str:
    subprocess.run([PYTHON, "-I", *args], cwd=work, check=True)
    return work


with DAG(
    "des_training_pipeline",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=30)},
    params={
        "filename": Param(
            "density.csv", type="string", pattern=r"^[a-zA-Z0-9_-]+\.csv$"
        )
    },
) as dag:
    wait = FileSensor(
        task_id="wait_for_dataset",
        fs_conn_id="des_input",
        filepath="{{ params.filename }}",
        timeout=int(os.environ.get("DES_SENSOR_TIMEOUT", "1800")),
        poke_interval=int(os.environ.get("DES_POKE_INTERVAL", "15")),
        mode="reschedule",
        deferrable=False,
        retries=0,
    )
    validated = validate_dataset()
    wait >> validated
    prepared = stage.override(task_id="prepare_data")(
        validated, "-m", "mlops.density_data", "split"
    )
    trained = stage.override(task_id="train_model")(
        prepared, "-m", "mlops.density_train"
    )
    evaluated = stage.override(task_id="evaluate_model")(
        trained, "-m", "mlops.density_evaluate"
    )
    exported = stage.override(task_id="export_onnx")(
        evaluated, "-m", "mlops.density_onnx", "--checkpoint", "models/density.pt"
    )
    stage.override(task_id="validate_artifacts")(exported, PIPELINE, "report")
