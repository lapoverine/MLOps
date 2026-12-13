FROM ghcr.io/astral-sh/uv:0.13.1 AS uv
FROM python:3.12.11-slim-bookworm

COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY README.md params.yaml ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

RUN mkdir -p data/raw data/processed models reports
CMD ["sh", "-c", "python -m mlops.density_data prepare && python -m mlops.density_data split && python -m mlops.density_train && exec python -m mlops.density_evaluate"]
