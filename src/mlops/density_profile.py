"""Profile a fresh training model without changing production checkpoints."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import pandas as pd
import psutil
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.data import DataLoader, TensorDataset

from mlops.density_data import FEATURES, load_params
from mlops.density_model import DensityMLP
from mlops.density_train import HISTORY_PATH, load_split

PROFILE_DIR = Path("profiling/hw06")
METRICS_PATH = Path("reports/profile_metrics.json")
CURVES_PATH = Path("reports/learning_curves.csv")


def gradient_norms(model: nn.Module) -> dict[str, float]:
    norms = {}
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if grad is None:
            continue
        if not torch.isfinite(grad).all().item():
            raise FloatingPointError(f"Non-finite gradient: {name}")
        norms[name] = float(torch.linalg.vector_norm(grad).item())
    norms["total"] = sum(value**2 for value in norms.values()) ** 0.5
    return norms


def run_profile(steps: int = 20, debug: bool = False) -> dict[str, float | int]:
    if steps < 1:
        raise ValueError("steps must be positive")
    config = load_params()["train"]
    seed = int(config["seed"])
    torch.manual_seed(seed)
    torch.set_num_threads(int(config["num_threads"]))
    x, y = load_split("train")
    model = DensityMLP(len(FEATURES), [int(n) for n in config["hidden_sizes"]])
    model.fit_normalization(x)
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    loss_fn = nn.MSELoss()
    process = psutil.Process()
    out = Path("profiling/debug") if debug else PROFILE_DIR
    out.mkdir(parents=True, exist_ok=True)
    batches = iter(loader)
    peak_rss = process.memory_info().rss
    norms: list[dict[str, float]] = []
    losses: list[float] = []

    def step() -> None:
        nonlocal batches, peak_rss
        with record_function("load_batch"):
            try:
                xb, yb = next(batches)
            except StopIteration:
                batches = iter(loader)
                xb, yb = next(batches)
        optimizer.zero_grad()
        with record_function("forward_and_loss"):
            loss = loss_fn(model(xb), yb)
        with record_function("backward"):
            loss.backward()
        with record_function("gradient_check"):
            norms.append(gradient_norms(model))
        with record_function("optimizer_update"):
            optimizer.step()
        losses.append(float(loss.item()))
        peak_rss = max(peak_rss, process.memory_info().rss)

    # Warm up outside the instrumented measurement.
    context = torch.autograd.detect_anomaly() if debug else nullcontext()
    with context:
        for _ in range(4):
            step()
        norms.clear()
        losses.clear()
        start = perf_counter()
        with profile(
            activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True
        ) as prof:
            for _ in range(steps):
                step()
        elapsed = perf_counter() - start
    events = prof.key_averages()
    (out / "cpu_table.txt").write_text(
        events.table(sort_by="self_cpu_time_total", row_limit=25), encoding="utf-8"
    )
    (out / "memory_table.txt").write_text(
        events.table(sort_by="self_cpu_memory_usage", row_limit=25), encoding="utf-8"
    )
    prof.export_chrome_trace(str(out / "trace.json"))
    (out / "gradient_norms.json").write_text(
        json.dumps(norms, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    metrics: dict[str, float | int] = {
        "profile_steps": steps,
        "profile_seconds": elapsed,
        "profile_ms_per_step": elapsed * 1000 / steps,
        "sampled_peak_rss_mib": peak_rss / 1024**2,
        "max_gradient_l2": max(row["total"] for row in norms),
        "last_profile_loss": losses[-1],
    }
    if not debug:
        history = pd.read_json(HISTORY_PATH)
        history["val_rmse"] = history["val_mse"] ** 0.5
        history["train_rmse"] = history["train_mse"] ** 0.5
        best = history.loc[history["val_mse"].idxmin()]
        metrics["best_val_rmse"] = float(best["val_rmse"])
        metrics["best_epoch"] = int(best["epoch"])
        CURVES_PATH.parent.mkdir(parents=True, exist_ok=True)
        history.to_csv(CURVES_PATH, index=False)
        target = METRICS_PATH
    else:
        target = out / "debug_metrics.json"
    target.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--breakpoint", action="store_true")
    args = parser.parse_args()
    if args.breakpoint:
        breakpoint()
    run_profile(args.steps, args.debug)


if __name__ == "__main__":
    main()
