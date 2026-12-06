"""Validate the DES dataset and split it by chemical component groups."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit

FEATURES = (
    "X#1 (molar fraction)",
    "X#2 (molar fraction)",
    "X#3 (molar fraction)",
    "I",
    "II",
    "III",
    "IV",
    "V",
    "Temperature, K",
    "NumHeteroatoms",
    "RingCount",
    "InertialShapeFactor",
    "SpherocityIndex",
)
TARGET = "Density, g/cm^3"
COMPONENTS = ("Component#1", "Component#2", "Component#3")
GROUP = "chemical_group"
RAW = Path("data/raw/density.csv")
PREPARED = Path("data/processed/prepared.csv")
SPLITS = Path("data/processed/splits")


def load_params() -> dict:
    with Path("params.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def chemical_group(components: list[str]) -> str:
    names = [" ".join(str(name).casefold().split()) for name in components]
    return "|".join(sorted(name for name in names if name not in {"", "0"}))


def prepare() -> None:
    raw = pd.read_csv(RAW, keep_default_na=False)
    required = [*COMPONENTS, *FEATURES, TARGET]
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = raw.loc[:, [*FEATURES, TARGET]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data.to_numpy(dtype=np.float64)).all():
        raise ValueError("Non-finite features or targets")
    if (data[TARGET] <= 0).any():
        raise ValueError("Density must be positive")
    data[GROUP] = [
        chemical_group(list(row))
        for row in raw[list(COMPONENTS)].itertuples(index=False, name=None)
    ]
    if (data[GROUP] == "").any():
        raise ValueError("Empty chemical group")
    PREPARED.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(PREPARED, index=False)
    print(
        f"Prepared {len(data)} rows, {len(FEATURES)} features, {data[GROUP].nunique()} groups"
    )


def split() -> None:
    config = load_params()["split"]
    data = pd.read_csv(PREPARED)
    seed = int(config["seed"])
    first = GroupShuffleSplit(
        n_splits=1, test_size=float(config["holdout_fraction"]), random_state=seed
    )
    train_idx, holdout_idx = next(first.split(data, groups=data[GROUP]))
    train = data.iloc[train_idx]
    holdout = data.iloc[holdout_idx]
    second = GroupShuffleSplit(
        n_splits=1,
        test_size=float(config["test_fraction_of_holdout"]),
        random_state=seed,
    )
    val_idx, test_idx = next(second.split(holdout, groups=holdout[GROUP]))
    parts = {
        "train": train,
        "val": holdout.iloc[val_idx],
        "test": holdout.iloc[test_idx],
    }
    groups = {name: set(part[GROUP]) for name, part in parts.items()}
    if any(
        groups[a] & groups[b]
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise RuntimeError("Chemical group leakage between splits")
    if sum(map(len, parts.values())) != len(data):
        raise RuntimeError("Split row count mismatch")
    SPLITS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, part in parts.items():
        part.to_csv(SPLITS / f"{name}.csv", index=False)
        summary[name] = {"rows": len(part), "groups": len(groups[name])}
    (SPLITS / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "split"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        split()


if __name__ == "__main__":
    main()
