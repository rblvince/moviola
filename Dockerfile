# Moviola API image: dependencies first (cached layer), then the project, non-editable.
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /home/app/.cache/fastembed && chown -R app:app /home/app/.cache
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY alembic.ini ./
COPY migrations ./migrations
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed
USER app
EXPOSE 8000
# Migrate, then serve. The embedding model downloads on first use into FASTEMBED_CACHE_PATH.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn moviola.app:create_app --factory --host 0.0.0.0 --port 8000"]
