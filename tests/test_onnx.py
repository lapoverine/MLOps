"""ONNX export tests using synthetic, non-sensitive validation rows."""

import json
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import pytest
import torch

from mlops.density_data import FEATURES, TARGET
from mlops.density_model import DensityMLP
from mlops.density_onnx import BATCH_SIZES, export_model, load_checkpoint


@pytest.mark.integration
def test_onnx_dynamic_batch(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = DensityMLP(len(FEATURES), [32, 16])
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, len(FEATURES))).astype(np.float32)
    model.fit_normalization(torch.from_numpy(x))
    data = pd.DataFrame(x, columns=list(FEATURES))
    data[TARGET] = 1.2
    validation = tmp_path / "val.csv"
    data.to_csv(validation, index=False)
    checkpoint = tmp_path / "density.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "features": list(FEATURES),
            "hidden_sizes": [32, 16],
            "epoch": 7,
        },
        checkpoint,
    )
    output = tmp_path / "density.onnx"
    result = export_model(checkpoint, output, validation)
    assert result["best_epoch"] == 7
    assert [row["batch_size"] for row in result["batch_checks"]] == [*BATCH_SIZES, 80]
    assert result["max_abs_error"] < 1e-5
    assert result["pytorch_val_rmse"] == pytest.approx(
        result["onnx_val_rmse"], abs=1e-6
    )
    graph = onnx.load(str(output))
    assert b"pkg.torch.onnx.stack_trace" not in output.read_bytes()
    assert str(Path.cwd()).encode() not in output.read_bytes()
    metadata = {item.key: item.value for item in graph.metadata_props}
    assert json.loads(metadata["feature_names"]) == list(FEATURES)
    assert graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param
    assert not output.with_suffix(".onnx.data").exists()


@pytest.mark.unit
def test_checkpoint_schema_mismatch(tmp_path: Path) -> None:
    checkpoint = tmp_path / "invalid.pt"
    torch.save({"features": ["incorrect"]}, checkpoint)
    with pytest.raises(ValueError, match="feature schema mismatch"):
        load_checkpoint(checkpoint)
