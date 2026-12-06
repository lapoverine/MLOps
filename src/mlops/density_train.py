"""Train the density model and retain the best validation checkpoint."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mlops.density_data import FEATURES, SPLITS, TARGET, load_params
from mlops.density_model import DensityMLP

MODEL_PATH = Path("models/density.pt")
HISTORY_PATH = Path("reports/training.json")


def load_split(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    data = pd.read_csv(SPLITS / f"{name}.csv")
    x = torch.from_numpy(data[list(FEATURES)].to_numpy(dtype=np.float32, copy=True))
    y = torch.from_numpy(data[[TARGET]].to_numpy(dtype=np.float32, copy=True))
    return x, y


def main() -> None:
    config = load_params()["train"]
    seed = int(config["seed"])
    torch.manual_seed(seed)
    torch.set_num_threads(int(config["num_threads"]))
    torch.use_deterministic_algorithms(True)
    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")
    hidden_sizes = [int(size) for size in config["hidden_sizes"]]
    model = DensityMLP(len(FEATURES), hidden_sizes)
    model.fit_normalization(x_train)
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    criterion = nn.MSELoss()
    best_loss = float("inf")
    history = []
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x_batch)
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val), y_val).item()
        if not np.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
        history.append(
            {
                "epoch": epoch,
                "train_mse": total_loss / len(x_train),
                "val_mse": val_loss,
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "features": list(FEATURES),
                    "hidden_sizes": hidden_sizes,
                    "epoch": epoch,
                },
                MODEL_PATH,
            )
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}: train MSE={total_loss / len(x_train):.6f}, val RMSE={val_loss**0.5:.6f}"
            )
    HISTORY_PATH.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Best validation RMSE: {best_loss**0.5:.6f} g/cm^3")


if __name__ == "__main__":
    main()
