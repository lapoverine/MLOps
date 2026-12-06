from pathlib import Path

import pandas as pd
import pytest
import torch

from mlops import add_numbers, calculate_rmse, main
from mlops.density_data import (
    FEATURES,
    GROUP,
    TARGET,
    chemical_group,
    load_params,
    prepare,
)
from mlops.density_model import DensityMLP

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("actual", "predicted", "expected"),
    [
        ([1.0, 2.0], [1.0, 2.0], 0.0),
        ([1.0, 2.0], [2.0, 3.0], 1.0),
        ([-10.0], [-9.5], 0.5),
    ],
)
def test_rmse(actual: list[float], predicted: list[float], expected: float) -> None:
    assert calculate_rmse(actual, predicted) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("actual", "predicted", "message"), [([], [], "empty"), ([1.0], [], "same length")]
)
def test_rmse_invalid(
    actual: list[float], predicted: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        calculate_rmse(actual, predicted)


def test_original_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert add_numbers(2, 3) == 5
    main()
    assert "Energy RMSE: 0.5000 eV" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("components", "expected"),
    [
        ([" Salt ", "DONOR", "0"], "donor|salt"),
        (["donor", "salt", ""], "donor|salt"),
        ([" ", "0"], ""),
        (["  ethylene   glycol ", "ChCl"], "chcl|ethylene glycol"),
    ],
)
def test_chemical_group(components: list[str], expected: str) -> None:
    assert chemical_group(components) == expected


def test_load_params(pipeline_root: Path) -> None:
    assert load_params()["train"]["epochs"] == 3
    assert pipeline_root.joinpath("params.yaml").is_file()


def test_prepare_schema(pipeline_root: Path) -> None:
    prepare()
    data = pd.read_csv(pipeline_root / "data/processed/prepared.csv")
    assert list(data.columns) == [*FEATURES, TARGET, GROUP]
    assert len(data) == 60
    assert data[GROUP].nunique() == 20


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing", "Missing columns"),
        ("negative", "Density must be positive"),
        ("infinite", "Non-finite"),
        ("empty_group", "Empty chemical group"),
    ],
)
def test_prepare_invalid(pipeline_root: Path, case: str, message: str) -> None:
    path = pipeline_root / "data/raw/density.csv"
    data = pd.read_csv(path, keep_default_na=False)
    if case == "missing":
        data = data.drop(columns=[FEATURES[0]])
    elif case == "negative":
        data.loc[0, TARGET] = -1.0
    elif case == "infinite":
        data.loc[0, FEATURES[0]] = float("inf")
    else:
        for column in ("Component#1", "Component#2", "Component#3"):
            data[column] = data[column].astype(str)
            data.loc[0, column] = "0"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        prepare()


def test_model_normalization() -> None:
    model = DensityMLP(2, [4])
    x = torch.tensor([[1.0, 7.0], [3.0, 7.0]])
    model.fit_normalization(x)
    torch.testing.assert_close(model.feature_mean, torch.tensor([2.0, 7.0]))
    torch.testing.assert_close(model.feature_scale, torch.tensor([1.0, 1.0]))
    output = model(x)
    assert output.shape == (2, 1)
    assert torch.isfinite(output).all().item()


def test_model_gradient() -> None:
    model = DensityMLP(2, [4])
    loss = model(torch.ones(3, 2)).square().mean()
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all().item()
