"""A small density regressor with embedded feature standardization."""

import torch
from torch import nn


class DensityMLP(nn.Module):
    feature_mean: torch.Tensor
    feature_scale: torch.Tensor

    def __init__(self, n_features: int, hidden_sizes: list[int]) -> None:
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(n_features))
        self.register_buffer("feature_scale", torch.ones(n_features))
        layers: list[nn.Module] = []
        sizes = [n_features, *hidden_sizes]
        for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
            layers.extend([nn.Linear(n_in, n_out), nn.ReLU()])
        layers.append(nn.Linear(sizes[-1], 1))
        self.network = nn.Sequential(*layers)

    def fit_normalization(self, x_train: torch.Tensor) -> None:
        mean = x_train.mean(dim=0)
        scale = x_train.std(dim=0, unbiased=False)
        self.feature_mean.copy_(mean)
        self.feature_scale.copy_(torch.where(scale > 0, scale, torch.ones_like(scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-mutable-override]
        normalized = (x - self.feature_mean) / self.feature_scale
        return self.network(normalized)
