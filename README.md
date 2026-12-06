# MLOps Basics

An educational Python project for the MLOps Basics course.

Currently includes an implementation of Root Mean Squared Error (RMSE) for evaluating energy predictions, with input validation and type annotations.

## Getting Started

Install [uv](https://docs.astral.sh/uv/), then clone the repository and install the dependencies:

```bash
git clone https://github.com/lapoverine/MLOps.git
cd MLOps
uv sync
```

Run the project:

```bash
uv run mlops
```

Expected output:

```text
Energy RMSE: 0.5000 eV
```

## Code Quality

The project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting and [ty](https://docs.astral.sh/ty/) for static type checking.

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

## Homework 3 — DVC

A reproducible machine learning pipeline for predicting deep
eutectic solvent density using the DESignSolvents dataset
and a PyTorch multilayer perceptron.

See [Homework 3 report](docs/hw03.md) for the pipeline,
data provenance, evaluation results and reproduction instructions.

## Homework 4 — Testing

Automated unit, integration and end-to-end testing using
pytest and pytest-cov.

- 24 passing tests.
- 96.94% code coverage.
- Minimum coverage threshold: 85%.

See [Homework 4 report](docs/hw04.md).