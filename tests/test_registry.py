"""Exercise the ONNX registry using a disposable SQLite database."""

import json
from pathlib import Path

import mlflow
import numpy as np
import onnx
import pandas as pd
import pytest
from onnx import TensorProto, helper, numpy_helper

from mlops.density_data import FEATURES, TARGET
from mlops.density_registry import digest, register_all


@pytest.mark.integration
def test_registry_champion_and_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    original_tracking = mlflow.get_tracking_uri()
    original_registry = mlflow.get_registry_uri()
    try:
        mlflow.set_tracking_uri("sqlite:///test_registry.db")
        mlflow.set_registry_uri("sqlite:///test_registry.db")
        mlflow.set_experiment("synthetic-training")
        validation = tmp_path / "val.csv"
        x = np.ones((8, len(FEATURES)), dtype=np.float32)
        data = pd.DataFrame(x, columns=list(FEATURES))
        data[TARGET] = 1.0
        data.to_csv(validation, index=False)
        for name, scale in (("baseline", 0.5), ("compact", 0.9)):
            weights = np.full(
                (len(FEATURES), 1), scale / len(FEATURES), dtype=np.float32
            )
            graph = helper.make_graph(
                [helper.make_node("MatMul", ["features", "weights"], ["density"])],
                name,
                [
                    helper.make_tensor_value_info(
                        "features", TensorProto.FLOAT, ["batch", len(FEATURES)]
                    )
                ],
                [
                    helper.make_tensor_value_info(
                        "density", TensorProto.FLOAT, ["batch", 1]
                    )
                ],
                [numpy_helper.from_array(weights, name="weights")],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9
            )
            helper.set_model_props(model, {"feature_names": json.dumps(list(FEATURES))})
            path = tmp_path / f"{name}.onnx"
            onnx.save(model, str(path))
            with mlflow.start_run(
                run_name=name, tags={"data.val.md5": digest(validation, "md5")}
            ) as run:
                mlflow.log_metric("best_val_rmse", abs(1 - scale))
                run_id = run.info.run_id
            (tmp_path / f"{name}_metrics.json").write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "onnx_sha256": digest(path),
                        "validation_md5": digest(validation, "md5"),
                    }
                ),
                encoding="utf-8",
            )
        first = register_all(tmp_path, validation, "test-density")
        assert len(first["versions"]) == 2
        assert first["champion"] == first["versions"][1]["version"]
        assert not any(row["reused"] for row in first["versions"])
        second = register_all(tmp_path, validation, "test-density")
        assert all(row["reused"] for row in second["versions"])
        assert first["champion"] == second["champion"]
        assert (
            len(mlflow.MlflowClient().search_model_versions("name = 'test-density'"))
            == 2
        )
    finally:
        mlflow.set_tracking_uri(original_tracking)
        mlflow.set_registry_uri(original_registry)
