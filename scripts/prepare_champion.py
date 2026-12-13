"""Recover compact-lr3 independently of the baseline and MLflow."""

import argparse
import hashlib
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from download_dataset import download

from mlops.density_data import FEATURES, SPLITS, TARGET
from mlops.density_onnx import load_checkpoint
from mlops.density_train import MODEL_PATH

THREADS = 2
TRAIN = dict(
    hidden_sizes=[32, 16],
    learning_rate=0.003,
    seed=42,
    batch_size=64,
    epochs=100,
    num_threads=THREADS,
)
CHAMPION = Path("models/champion.pt")
MD5 = "b67db4efa419a92c181481f8ea66729c"
SHA256 = "fe777a7afac202c3a09d80a40d22db825de9dd6f7ee3cd4c0ecdc4eb4f2d9aa2"
RMSE = 0.06401588727814074


def validate(path: Path, local: bool) -> None:
    content = path.read_bytes()
    md5 = hashlib.md5(content).hexdigest()
    sha = hashlib.sha256(content).hexdigest()
    exact = md5 == MD5 and sha == SHA256
    print(f"Checkpoint MD5 {md5}, SHA256 {sha}")
    if not exact and not local:
        raise ValueError(
            "Different checkpoint bytes. For a platform-specific model "
            "see README and explicitly use --local. No pointer changed."
        )
    model, state = load_checkpoint(path)
    if (
        state["hidden_sizes"] != TRAIN["hidden_sizes"]
        or not 1 <= state["epoch"] <= TRAIN["epochs"]
    ):
        raise ValueError("Unexpected compact-lr3 architecture or epoch")
    data = pd.read_csv(SPLITS / "val.csv")
    if len(data) != 310:
        raise ValueError("Expected 310 validation samples")
    x = torch.from_numpy(data[list(FEATURES)].to_numpy(np.float32, copy=True))
    with torch.inference_mode():
        pred = model(x).numpy().ravel()
    rmse = float(np.sqrt(np.mean((pred - data[TARGET].to_numpy(np.float64)) ** 2)))
    print(f"Epoch {state['epoch']}, validation RMSE {rmse:.12f}")
    if exact:
        if state["epoch"] != 76 or not math.isclose(rmse, RMSE, abs_tol=1e-6):
            raise ValueError("Historical checkpoint validation failed")
        print("Verified historical checkpoint")
    else:
        if not math.isfinite(rmse) or abs(rmse - RMSE) > 0.002:
            raise ValueError("Local RMSE outside the documented tolerance")
        print(
            "LOCAL VARIANT. Run dvc add models/champion.pt only in a disposable clone."
        )


def prepare(local: bool) -> None:
    download()
    subprocess.run(["dvc", "repro", "split"], check=True)
    torch.set_num_threads(THREADS)
    if not local:
        for split, expected in {
            "train": "b4aba0ae6a276c835744b91987cbb61f",
            "val": "dfa98a51418d1b0a008a84129f05a299",
        }.items():
            if (
                hashlib.md5((SPLITS / f"{split}.csv").read_bytes()).hexdigest()
                != expected
            ):
                raise ValueError(f"{split} split differs. See README for --local.")
    pointer = yaml.safe_load(
        CHAMPION.with_suffix(".pt.dvc").read_text(encoding="utf-8")
    )
    if not local and pointer["outs"][0]["md5"] != MD5:
        raise ValueError("Expected the historical DVC pointer")
    if CHAMPION.exists():
        validate(CHAMPION, local)
        return
    CHAMPION.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CHAMPION.parent) as tmp:
        work = Path(tmp)
        (work / SPLITS).mkdir(parents=True)
        for name in ("train.csv", "val.csv"):
            shutil.copyfile(SPLITS / name, work / SPLITS / name)
        (work / "params.yaml").write_text(
            yaml.safe_dump({"train": TRAIN}), encoding="utf-8"
        )
        subprocess.run(
            [sys.executable, "-m", "mlops.density_train"], cwd=work, check=True
        )
        validate(work / MODEL_PATH, local)
        (work / MODEL_PATH).replace(CHAMPION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Allow a numerically checked, platform-specific checkpoint",
    )
    try:
        prepare(parser.parse_args().local)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Champion recovery failed: {exc}") from exc
