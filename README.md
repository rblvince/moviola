# Moviola

Python RAG API over the Cineteca film-scene archive: FastAPI, Postgres + pgvector, Claude.

## Develop

```bash
uv sync
uv run pytest
uv run ruff check . && uv run pyright
uv run moviola   # http://127.0.0.1:8000/health
```
