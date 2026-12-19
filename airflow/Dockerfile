FROM ghcr.io/astral-sh/uv:0.13.1 AS uv
FROM apache/airflow:3.1.7-python3.12

USER root
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/ml
COPY pyproject.toml uv.lock README.md params.yaml ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_CACHE_DIR=/root/.cache/uv UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    uv sync --locked --no-dev --no-editable

USER airflow
WORKDIR /opt/airflow
RUN /opt/ml/.venv/bin/python -I -c "import torch, onnxruntime, mlops.density_data"
