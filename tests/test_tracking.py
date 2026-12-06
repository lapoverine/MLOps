import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from mlops import density_data, density_tracking, density_train


@pytest.mark.unit
def test_provenance(pipeline_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    density_data.prepare()
    density_data.split()
    git = MagicMock(side_effect=["abc123\n", "main\n", " M params.yaml\n"])
    monkeypatch.setattr(subprocess, "check_output", git)
    tags = density_tracking.provenance(pipeline_root)
    assert tags["git.commit"] == "abc123"
    assert tags["git.dirty"] == "true"
    assert len(tags["data.raw.md5"]) == 32
    assert len(tags["data.val.md5"]) == 32


@pytest.mark.integration
def test_tracking_sweep(pipeline_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    density_data.prepare()
    density_data.split()
    params = pipeline_root / "params.yaml"
    original = params.read_bytes()
    tracker = MagicMock()
    tracker.start_run.return_value.__enter__.return_value.info.run_id = "test-run"
    monkeypatch.setitem(sys.modules, "mlflow", tracker)
    monkeypatch.setattr(
        density_tracking, "provenance", lambda root: {"git.commit": "test"}
    )
    monkeypatch.setattr(
        density_tracking, "SWEEP", {"baseline": {}, "compact": {"hidden_sizes": [4]}}
    )

    def train_locally(*args: object, cwd: Path, check: bool) -> None:
        with monkeypatch.context() as context:
            context.chdir(cwd)
            assert not (cwd / density_data.SPLITS / "test.csv").exists()
            density_train.main()

    monkeypatch.setattr(subprocess, "run", train_locally)
    result = density_tracking.run_sweep(pipeline_root)
    assert len(result) == 2
    assert result["best_val_rmse"].is_monotonic_increasing
    assert tracker.start_run.call_count == 2
    assert tracker.log_artifact.call_count == 10
    assert tracker.log_metrics.call_count == 8
    assert params.read_bytes() == original
    assert not (pipeline_root / density_train.MODEL_PATH).exists()
    assert (pipeline_root / "reports/mlflow_runs.csv").is_file()


@pytest.mark.unit
def test_checkpoint_schema(pipeline_root: Path) -> None:
    checkpoint = pipeline_root / density_train.MODEL_PATH
    checkpoint.parent.mkdir(parents=True)
    torch.save({"features": ["wrong"]}, checkpoint)
    with pytest.raises(ValueError, match="schema mismatch"):
        density_tracking.validation_metrics(pipeline_root)


@pytest.mark.unit
def test_tracking_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    sweep = MagicMock()
    monkeypatch.setattr(density_tracking, "run_sweep", sweep)
    monkeypatch.setattr(sys, "argv", ["density_tracking"])
    density_tracking.main()
    sweep.assert_called_once_with(Path.cwd())


@pytest.mark.integration
def test_tracking_real_store(pipeline_root: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    density_data.prepare()
    density_data.split()
    previous_uri = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri("sqlite:///test_tracking.db")
        mlflow.set_experiment("test-des-density")
        result = density_tracking.run_one(
            pipeline_root, "test-baseline", {}, {"git.commit": "test"}
        )
        client = mlflow.MlflowClient()
        run = client.get_run(result["run_id"])
        assert run.info.status == "FINISHED"
        assert run.data.params["train.epochs"] == "3"
        assert len(client.get_metric_history(result["run_id"], "train_mse")) == 3
        assert run.data.metrics["best_val_rmse"] >= 0
        assert {file.path for file in client.list_artifacts(result["run_id"])} == {
            "params.yaml",
            "density.pt",
            "training.json",
            "validation_metrics.json",
            "model_summary.txt",
        }
    finally:
        mlflow.set_tracking_uri(previous_uri)
