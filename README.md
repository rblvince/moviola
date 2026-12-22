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

`moviola-ingest` loads the corpus and embeds every new chunk with
`Xenova/multilingual-e5-small` (q8 ONNX via fastembed, 384 dimensions): the same model as
Cineteca, so the vectors are comparable. Each scene also gets an extra `Inquadrature` chunk
built from its shot list (description, scale, movement, light…), so shot-level details are
searchable too. Bumping `PARSER_VERSION` makes the next ingest rewrite every document.

## API

- `GET /health`
- `GET /search?q=<text>&k=5&kind=scena|regista|regola`: the closest chunk of each document,
  best documents first, with cosine similarity.
