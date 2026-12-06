import json
import subprocess
import sys
from pathlib import Path

import pytest

from mlops import density_data

pytestmark = pytest.mark.e2e


def test_data_cli_dispatch(
    monkeypatch: pytest.MonkeyPatch, pipeline_root: Path
) -> None:
    for stage in ("prepare", "split"):
        monkeypatch.setattr(sys, "argv", ["density_data", stage])
        density_data.main()
    assert (pipeline_root / "data/processed/splits/test.csv").is_file()


def test_full_cli(pipeline_root: Path) -> None:
    for module, args in (
        ("density_data", ["prepare"]),
        ("density_data", ["split"]),
        ("density_train", []),
        ("density_evaluate", []),
    ):
        result = subprocess.run(
            [sys.executable, "-m", f"mlops.{module}", *args],
            cwd=pipeline_root,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads(
        (pipeline_root / "reports/metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["test_rmse"] >= 0
    assert (pipeline_root / "models/density.pt").is_file()
    assert (pipeline_root / "reports/training.json").is_file()
