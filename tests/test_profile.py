import json
from pathlib import Path

import pytest
import torch
from torch import nn

from mlops import density_data, density_profile, density_train


@pytest.mark.unit
def test_gradient_norms() -> None:
    model = nn.Linear(2, 1)
    model(torch.ones(1, 2)).sum().backward()
    norms = density_profile.gradient_norms(model)
    assert norms["total"] == pytest.approx(3**0.5)
    model.weight.grad = torch.full_like(model.weight, float("nan"))
    with pytest.raises(FloatingPointError):
        density_profile.gradient_norms(model)
    model.zero_grad(set_to_none=True)
    assert density_profile.gradient_norms(model)["total"] == 0
    with pytest.raises(ValueError):
        density_profile.run_profile(0)


@pytest.mark.integration
def test_profile(pipeline_root: Path) -> None:
    density_data.prepare()
    density_data.split()
    density_train.main()
    checkpoint = Path("models/density.pt").read_bytes()
    history = Path("reports/training.json").read_bytes()
    metrics = density_profile.run_profile(4)
    assert metrics["best_val_rmse"] > 0
    assert metrics["profile_steps"] == 4
    assert metrics["sampled_peak_rss_mib"] > 0
    output = pipeline_root / "profiling/hw06"
    for name in (
        "trace.json",
        "cpu_table.txt",
        "memory_table.txt",
        "gradient_norms.json",
    ):
        assert (output / name).stat().st_size > 0
    assert len(json.loads((output / "gradient_norms.json").read_text())) == 4
    assert Path("reports/learning_curves.csv").is_file()
    with pytest.warns(UserWarning, match="Anomaly Detection"):
        density_profile.run_profile(2, debug=True)
    assert Path("profiling/debug/debug_metrics.json").is_file()
    assert Path("models/density.pt").read_bytes() == checkpoint
    assert Path("reports/training.json").read_bytes() == history
