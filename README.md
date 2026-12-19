# DES density prediction

Predict the density of deep eutectic solvents in g/cm³ from 13 molecular and physicochemical descriptors. This MLOps Basics project covers data preparation, training, experiment tracking, model registration and HTTP inference.

## Data and provenance

The [upstream CSV](https://raw.githubusercontent.com/acid-design-lab/DESignSolvents/0fe2e1161d7aef5e2b4a1718be004c61a0843549/DENSITY/density_df_ML.csv) comes from [DESignSolvents](https://github.com/acid-design-lab/DESignSolvents) at revision `0fe2e1161d7aef5e2b4a1718be004c61a0843549`. Its MD5 is `0a0c0f057138c682448455595052d7aa`. No explicit data license was identified. Check permissions for your use. The downloader retrieves the CSV directly from upstream and verifies it before installation. Git contains its DVC pointer only.

## Pipeline

DVC prepares 4,023 rows and splits 396 chemical groups into train, validation and test sets. The CPU PyTorch MLP fits normalization on training data. The train and evaluate stages produce the baseline. Profiling measures CPU time, memory and gradients. An independent compact checkpoint feeds the ONNX export stage. MLflow compares validation results and registers models. FastAPI serves ONNX Runtime predictions in Docker and Kubernetes.

## Tools

Install Git, [uv](https://docs.astral.sh/uv/) (tested with 0.13.1) and Python 3.12 (tested with 3.12.11, uv can provision Python). The lock includes CPU PyTorch, DVC, MLflow, Ruff, ty and pytest. Network access is needed for initial packages and data. For containers use Docker with Linux containers, BuildKit and Compose. HW10 used kind 0.33.0 and Kubernetes 1.37.0. Put kind and kubectl on PATH for cluster exercises.

## Quick start

Run from the repository root after checkout. Tests use synthetic fixtures. The original CLI demonstrates energy RMSE and prints `Energy RMSE: 0.5000 eV`.

```bash
git clone https://github.com/lapoverine/MLOps.git
cd MLOps
uv sync --locked
uv run mlops
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
```

## Full reproduction

### Public source (recommended for a new checkout)

```bash
uv run python scripts/download_dataset.py
uv run python scripts/prepare_champion.py
uv run dvc repro
uv run dvc status
```

The first command verifies an existing CSV or downloads it atomically. The second also ensures the CSV and runs DVC through split. It validates an existing checkpoint or trains compact-lr3 in a temporary directory with widths 32/16, learning rate 0.003, seed 42, batch 64, 100 epochs and two threads. It leaves baseline parameters and weights alone. No historical MLflow store or DVC remote is required. The third command trains and evaluates the baseline, profiles training and exports the champion. For just the baseline, run the downloader followed by `uv run dvc repro evaluate`.

The reference Windows checkpoint has SHA256 `fe777a7afac202c3a09d80a40d22db825de9dd6f7ee3cd4c0ecdc4eb4f2d9aa2`. Strict mode checks split digests, checkpoint MD5 and SHA256, schema, epoch 76 and validation RMSE within 0.000001. The CSV and matching checkpoint need no new dvc add. Profile timings, memory and trace hashes vary, so a successful reproduction may change dvc.lock. DVC status checks the local run.

**Different platforms.** If the split bytes or checkpoint differ, investigate the source, dependencies and settings first. Only in a disposable clone, use `uv run python scripts/prepare_champion.py --local` for a trusted local build. This mode checks architecture, epoch range and validation RMSE within 0.002 g/cm³ of 0.064015887 (a portability guard, not proof of identity). If it reports LOCAL VARIANT, explicitly run `uv run dvc add models/champion.pt` before `uv run dvc repro`. Keep that pointer and lock local. Never replace the reference pointer with a variant. Move a corrupt existing file aside before retrying.

### Historical artifacts with authorized storage

To inspect the exact older artifacts, check out revision `2529469` in a separate clone with access to the matching DVC objects. The default localstorage resolves to a sibling MLOps_dvc_storage directory. If necessary use `uv run dvc remote modify --local localstorage url PATH_TO_AUTHORIZED_STORE`. Run `uv sync --locked` and `uv run dvc pull` there. A normal Git clone has no such storage. The new exporter suppresses Unicode progress and removes absolute stack traces. This changes the ONNX checksum while preserving weights and predictions. Existing HW10/11 images use the historical export.

## MLflow and registry

After full reproduction run the following command. It trains baseline and compact-lr3, logs both with fresh IDs, exports their ONNX graphs, verifies registry round trips and selects the lowest validation RMSE.

```bash
uv run python scripts/rebuild_registry.py
```

Inspect `mlruns/reproduction/registry.json` and `registry.db` in that directory. The first run creates a separate local store. Repeating it adds versions. To browse from the repository root run `uv run mlflow ui --backend-store-uri sqlite:///mlruns/reproduction/registry.db --host 127.0.0.1 --port 5000`. The original HW5 sweep is separate.

## Docker and Compose

The training image takes the downloaded CSV as a runtime mount. The inference build requires `models/density.onnx` from full reproduction. The checker uses the matching local export and validation CSV. Use a fresh tag for the normalized model.

```bash
docker build -q -t mlops-density:final-2529469 .
docker compose config --quiet
docker build -q -f Dockerfile.inference --build-arg API_VERSION=1.2.1 -t mlops-density-api:final-2529469 .
docker run --rm -d --name des-final-check -p 127.0.0.1:18084:8000 mlops-density-api:final-2529469
```

Once /health responds on port 18084, check the eight validation predictions and stop this temporary container.

```bash
uv run python scripts/check_inference.py --url http://127.0.0.1:18084 --expected-version 1.2.1
docker stop des-final-check
```

See [HW8](docs/hw08.md) for training mounts and [HW9](docs/hw09.md) for Compose startup, training and persistence.

## Kubernetes

Use [HW10](docs/hw10.md) and [HW11](docs/hw11.md) in a separate lab with unused image tags and the expected kind context. Build and load the versions referenced by the manifests there. The historic checksums refer to the original deployments. To check those services, use the same historical artifacts locally. The HTTP checker verifies model identity before comparing predictions. Only send credentials to a trusted local forward.

The [HW14 Helm chart](helm/des-api/) runs the same API in an isolated `hw14` namespace. Follow the [install, upgrade and rollback guide](docs/hw14.md) to compare the bundled model with a read-only PVC and API key authentication.

## Continuous integration

The [CI workflow](.github/workflows/ci.yml) runs on pushes and pull requests to `main` and on manual dispatch. It lints the Helm chart, renders stage and production, checks Python formatting, lint, types and coverage, then builds the inference image and compares eight HTTP predictions with local ONNX Runtime. The image stays on the runner. See [HW13](docs/hw13.md) for model recovery and local reproduction.

## Airflow

Start the local [Airflow lab](docs/hw15.md) with `docker compose -f compose.airflow.yaml up -d --build`. Open http://127.0.0.1:18085 and trigger `des_training_pipeline`. The DAG waits for a CSV under `docker_runs/hw15/input/` and trains a fresh compact density MLP in a run-specific directory. See the guide for login, file delivery and verification.

## Coursework

| HW | Report |
| --- | --- |
| 1 | [Python setup](docs/hw01.md) |
| 2 | [Feature workflow](docs/hw02.md) |
| 3 | [DVC](docs/hw03.md) |
| 4 | [Testing](docs/hw04.md) |
| 5 | [MLflow](docs/hw05.md) |
| 6 | [Experiments and profiling](docs/hw06.md) |
| 7 | [Registry and ONNX](docs/hw07.md) |
| 8 | [Docker](docs/hw08.md) |
| 9 | [Compose](docs/hw09.md) |
| 10 | [Kubernetes](docs/hw10.md) |
| 11 | [Configuration, secrets and storage](docs/hw11.md) |
| 12 | [MLflow on Kubernetes with a ConfigMap and persistent volume](docs/hw12.md) · [Validation](reports/hw12_validation.json) |
| 13 | [CI tests and Docker inference build](docs/hw13.md) · [Local and CI validation](reports/hw13_validation.json) |
| 14 | [Helm for DES inference](docs/hw14.md) · [Validation](reports/hw14_validation.json) |
| 15 | [Apache Airflow and FileSensor](docs/hw15.md) · [Validation](reports/hw15_validation.json) |

## Results and limitations

The native baseline reached validation/test RMSE 0.070972/0.060567 g/cm³. Compact-lr3 reached validation RMSE 0.064016 g/cm³. Test scores belong to the baseline. A single split and seed do not establish statistical significance. Component aliases may survive grouping. The normalized Windows ONNX SHA256 is `1f4f97784f49fae6ad10c61f94957313672779f5d851ad36bee6f2a5f4ae0197`.

Historical homework reports record measurements at their original revisions.
