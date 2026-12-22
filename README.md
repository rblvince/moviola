# Moviola

Python RAG API over the Cineteca film-scene archive: FastAPI, Postgres + pgvector, Claude.

## Develop

```bash
uv sync
docker compose up -d --wait   # Postgres + pgvector on 127.0.0.1:5433
docker compose exec db psql -U moviola -c "create database moviola_test"   # once
uv run alembic upgrade head
uv run moviola-ingest ../cineteca/corpus
uv run pytest
uv run ruff check . && uv run pyright
uv run moviola   # http://127.0.0.1:8000/health
```
