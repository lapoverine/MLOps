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

## Homework 5 — MLflow Tracking

Experiment tracking with MLflow and a local SQLite backend.

- Four training configurations evaluated.
- Hyperparameters, learning curves and model artifacts logged.
- Best validation RMSE: 0.066978 g/cm³.
- 29 passing tests and 97.55% code coverage.

See [Homework 5 report](docs/hw05.md).

## Homework 6 — DVC Experiments and Profiling

- Six queued hyperparameter experiments completed successfully.
- CPU and memory profiling with PyTorch Profiler and psutil.
- Gradient diagnostics and anomaly detection.
- Training curve comparison with DVC Plots.
- Execution trace visualization with Perfetto.
- Best validation RMSE: 0.064016 g/cm³.
- 9.80% lower validation RMSE compared to the baseline.
- 31 passing tests and 95.94% code coverage.

See [Homework 6 report](docs/hw06.md).

## Homework 7 — Model Registry and ONNX

- ONNX export with dynamic batch size.
- Numerical equivalence verified on five batch sizes.
- Two model versions registered in MLflow.
- Automatic champion selection by validation RMSE.
- Best validation RMSE: 0.064016 g/cm³.
- ONNX model size reduced by 36.33%.
- Reproducible ONNX export with DVC.
- Inference verified without PyTorch.
- 34 passing tests and 87.95% code coverage.

See [Homework 7 report](docs/hw07.md).

## Homework 8 — Docker

- Reproducible Docker image with Python 3.12 and uv.
- CPU-based PyTorch training in a Linux container.
- Read-only dataset mount and persistent output mounts.
- Complete data preparation, training and evaluation pipeline.
- Docker validation RMSE: 0.071097 g/cm³.
- Docker test RMSE: 0.061006 g/cm³.
- Close agreement with native Windows execution.

See [Homework 8 report](docs/hw08.md).

## Homework 9 — Docker Compose

- Multi-service orchestration of training and MLflow.
- Health-based service startup.
- Experiment tracking over the internal Docker network.
- Persistent SQLite backend and artifact storage.
- Successful experiment recovery after container recreation.
- Exact agreement with Homework 8 training metrics.
- Validation RMSE: 0.071097 g/cm³.

See [Homework 9 report](docs/hw09.md).

## Homework 10 — Kubernetes

- FastAPI inference service using ONNX Runtime.
- Lightweight inference Docker image (417 MB).
- Four-node Kubernetes cluster using kind.
- Separate Stage and Production namespaces.
- Three replicas per environment.
- Startup, readiness and liveness probes.
- Verified self-healing, scaling, rolling updates and rollback.
- Exact prediction agreement with local ONNX Runtime.
- 44 passing tests and 88.54% test coverage.

See [Homework 10 report](docs/hw10.md).

## Homework 11 — Kubernetes Configuration, Secrets & Storage

- Deployed density API 1.2.0 with a ConfigMap and API key from a Secret.
- Verified read-only model storage across Pod replacement and exact agreement with local ONNX Runtime on eight validation rows.
- Tested ResourceQuota, LimitRange defaults, OOM termination and CPU throttling.

See the [Homework 11 report](docs/hw11.md) and [validation results](reports/hw11_validation.json).
