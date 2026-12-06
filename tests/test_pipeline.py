import json
import math
from pathlib import Path

import pandas as pd
import pytest
import torch

from mlops import density_data, density_evaluate, density_train
from mlops.density_data import FEATURES, GROUP
from mlops.density_model import DensityMLP

pytestmark = pytest.mark.integration


@pytest.fixture
def split_root(pipeline_root: Path) -> Path:
    density_data.prepare()
    density_data.split()
    return pipeline_root


def test_group_split(split_root: Path) -> None:
    root = split_root / "data/processed/splits"
    parts = [pd.read_csv(root / f"{name}.csv") for name in ("train", "val", "test")]
    groups = [set(part[GROUP]) for part in parts]
    assert len(set.union(*groups)) == 20
    assert sum(map(len, groups)) == 20
    assert sum(map(len, parts)) == 60
    assert [len(g) for g in groups] == [16, 2, 2]
    first = (root / "summary.json").read_bytes()
    train_before = (root / "train.csv").read_bytes()
    density_data.split()
    assert (root / "summary.json").read_bytes() == first
    assert (root / "train.csv").read_bytes() == train_before


def test_dataloader(split_root: Path) -> None:
    x, y = density_train.load_split("train")
    assert split_root.is_dir()
    assert x.shape == (48, len(FEATURES))
    assert y.shape == (48, 1)
    assert x.dtype == y.dtype == torch.float32
    assert torch.isfinite(x).all().item()


def test_train_and_evaluate(split_root: Path) -> None:
    density_train.main()
    checkpoint = torch.load(split_root / "models/density.pt", weights_only=True)
    history = json.loads(
        (split_root / "reports/training.json").read_text(encoding="utf-8")
    )
    assert len(history) == 3
    assert checkpoint["features"] == list(FEATURES)
    assert checkpoint["epoch"] == min(history, key=lambda row: row["val_mse"])["epoch"]
    model = DensityMLP(len(FEATURES), checkpoint["hidden_sizes"])
    model.load_state_dict(checkpoint["state_dict"])
    x_train, _ = density_train.load_split("train")
    torch.testing.assert_close(model.feature_mean, x_train.mean(dim=0))
    density_evaluate.main()
    metrics = json.loads(
        (split_root / "reports/metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["best_epoch"] == checkpoint["epoch"]
    assert metrics["val_rmse"] == pytest.approx(
        min(row["val_mse"] for row in history) ** 0.5, abs=1e-6
    )
    for subset in ("val", "test"):
        for metric in ("rmse", "mae", "r2"):
            assert math.isfinite(metrics[f"{subset}_{metric}"])
        assert metrics[f"{subset}_rmse"] >= metrics[f"{subset}_mae"] - 1e-6


def test_checkpoint_schema(split_root: Path) -> None:
    path = split_root / "models/density.pt"
    path.parent.mkdir()
    torch.save({"features": ["incorrect"]}, path)
    with pytest.raises(ValueError, match="feature schema mismatch"):
        density_evaluate.main()
