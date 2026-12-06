from pathlib import Path

import pandas as pd
import pytest
import yaml

from mlops.density_data import COMPONENTS, FEATURES, TARGET


@pytest.fixture
def pipeline_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated project with 20 artificial chemical groups and 60 rows."""
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "data/raw/density.csv"
    raw.parent.mkdir(parents=True)
    rows = []
    for group in range(20):
        for sample in range(3):
            row: dict[str, float | str] = dict(
                zip(
                    FEATURES,
                    [float(group + sample + j) / 20 for j in range(len(FEATURES))],
                    strict=True,
                )
            )
            row.update(
                dict(zip(COMPONENTS, [f"salt-{group}", "donor", "0"], strict=True))
            )
            row[TARGET] = 1.0 + group * 0.02 + sample * 0.005
            rows.append(row)
    pd.DataFrame(rows).to_csv(raw, index=False)
    params = {
        "split": {"seed": 42, "holdout_fraction": 0.2, "test_fraction_of_holdout": 0.5},
        "train": {
            "seed": 42,
            "hidden_sizes": [8],
            "learning_rate": 0.01,
            "batch_size": 16,
            "epochs": 3,
            "num_threads": 1,
        },
    }
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    return tmp_path
