"""Train both candidates and register their exports in an isolated local store."""

import json
import os
from pathlib import Path

import mlflow
from prepare_champion import TRAIN

from mlops.density_data import SPLITS
from mlops.density_onnx import export_run
from mlops.density_registry import MODEL_NAME, register_all
from mlops.density_tracking import EXPERIMENT, provenance, run_one


def main() -> None:
    root = Path.cwd()
    tags = provenance(root)
    validation = root / SPLITS / "val.csv"
    store = root / "mlruns" / "reproduction"
    store.mkdir(parents=True, exist_ok=True)
    os.chdir(store)
    uri = "sqlite:///registry.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    for candidate, name, config in [
        ("baseline", "baseline", {}),
        ("compact", "compact-lr3", TRAIN),
    ]:
        run = run_one(root, name, config, tags)
        report = export_run(run["run_id"], store / f"{candidate}.onnx", validation)
        (store / f"{candidate}_metrics.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    result = register_all(store, validation, MODEL_NAME)
    text = json.dumps(result, indent=2, allow_nan=False)
    (store / "registry.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
