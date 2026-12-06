"""Evaluate the selected checkpoint on validation and held-out test data."""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from mlops.density_data import FEATURES
from mlops.density_model import DensityMLP
from mlops.density_train import MODEL_PATH, load_split


def main() -> None:
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if checkpoint["features"] != list(FEATURES):
        raise ValueError("Checkpoint feature schema mismatch")
    model = DensityMLP(len(FEATURES), checkpoint["hidden_sizes"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    metrics = {"best_epoch": int(checkpoint["epoch"])}
    for name in ("val", "test"):
        x, y = load_split(name)
        with torch.no_grad():
            prediction = model(x).numpy().ravel()
        target = y.numpy().ravel()
        metrics[f"{name}_rmse"] = float(np.sqrt(mean_squared_error(target, prediction)))
        metrics[f"{name}_mae"] = float(mean_absolute_error(target, prediction))
        metrics[f"{name}_r2"] = float(r2_score(target, prediction))
    output = Path("reports/metrics.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
