<!-- rblvince showcase README: the "film sheet". Same sections, same order, in every project. -->
<p align="center">
  <img src="docs/brand/banner.png" alt="MOVIOLA: Ask the film archive. Get cited answers." width="100%">
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3446c4">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-pgvector-3446c4">
  <img alt="Claude" src="https://img.shields.io/badge/LLM-Claude-3446c4">
  <img alt="41 tests" src="https://img.shields.io/badge/tests-41%20passing-1e7a4f">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-3a4166">
</p>

> **Logline.** A retrieval-augmented API for film students and editors: ask a question in plain
> Italian about famous scenes, directors and editing rules, and Claude answers only from the
> [Cineteca](https://github.com/rblvince/cineteca) archive, citing the scenes it used.

## On screen

Semantic search finds a scene by what happens in it, down to single shots:

```console
$ curl "http://127.0.0.1:8000/search?q=elicotteri%20e%20Wagner&k=1"
{"query": "elicotteri e Wagner",
 "hits": [{"document_id": "apocalypse-elicotteri", "kind": "scena",
           "title": "Apocalypse Now (Francis Ford Coppola, 1979)",
           "section": "Inquadrature", "similarity": 0.861, "text": "1. L'attacco degli elicotteri…"}]}
```

`POST /ask` turns the same retrieval into an answer:

```console
$ curl -X POST http://127.0.0.1:8000/ask -H 'content-type: application/json' \
       -d '{"question": "Come viene montato l'\''attacco degli elicotteri?", "k": 5}'
{"question": "…", "answer": "…", "citations": [{"document_id": "apocalypse-elicotteri", "title": "…", "section": "…"}]}
```

## Cast

| Role | Technology |
|---|---|
| API | FastAPI, Pydantic, Uvicorn |
| Data | PostgreSQL 17 + pgvector, SQLAlchemy 2, Alembic |
| Embeddings | `Xenova/multilingual-e5-small` via fastembed (ONNX, 384 dimensions) |
| LLM | Claude through the Anthropic Python SDK, structured output |
| Tooling | uv, ruff, pyright (strict), Docker Compose, GitHub Actions |
| Tests | pytest against a real pgvector database |

## Behind the scenes

- **The Python twin of a TypeScript project.** Cineteca already searches the corpus in the
  browser; Moviola serves the same corpus from a backend, with the same embedding model, so the
  vectors of the two projects are comparable.
- **Shots are searchable too.** Every scene gets an extra `Inquadrature` chunk built from its
  shot list (scale, angle, movement, light, colour), so a question about a single shot finds
  the right scene.
- **Answers stay inside the archive.** The prompt treats each card as data, Claude returns a
  structured answer, and any citation outside the retrieved set is dropped before the response.
  With no matching scene, Claude is not called at all.
- **Failures say what happened.** Missing credentials or an unreachable Claude give `503`; an
  unusable answer gives `502`; nothing surfaces as a bare `500`.
- **Re-ingest is cheap.** Each document is hashed, so only new or changed documents are embedded again;
  bumping `PARSER_VERSION` rewrites every document.

## Shoot it yourself

With Docker only (the corpus is a clone of [rblvince/cineteca](https://github.com/rblvince/cineteca)):

```sh
git clone https://github.com/rblvince/cineteca ../cineteca
docker compose --profile app up -d --build --wait   # db + api, migrations run on start
docker compose run --rm api moviola-ingest /corpus  # embeds the corpus (model downloads once)
curl http://127.0.0.1:8000/health
```

Set `MOVIOLA_CORPUS` if the corpus lives elsewhere. For local development with
[uv](https://docs.astral.sh/uv/):

```sh
uv sync
docker compose up -d --wait            # Postgres + pgvector on 127.0.0.1:5433
uv run alembic upgrade head
uv run moviola-ingest ../cineteca/corpus
uv run moviola                         # http://127.0.0.1:8000
```

Environment: see `.env.example` (`MOVIOLA_DATABASE_URL`; `MOVIOLA_LLM_MODEL` defaults to
`claude-haiku-5-5`). `/ask` needs Claude credentials:

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

API: `GET /health`, `GET /search?q=&k=5&kind=scena|regista|regola`, `POST /ask`
(`{"question": "...", "k": 5}`).

## Dailies

```sh
docker compose exec db psql -U moviola -c "create database moviola_test"   # once
uv run pytest                     # 41 tests
uv run ruff check . && uv run ruff format --check . && uv run pyright
```

The tests cover corpus parsing and chunking, idempotent ingest, vector search and its filters,
the `/ask` flow with a fake LLM (citation filtering, no-context answers, 422/502/503 mapping),
and the Anthropic adapter with a fake client. They run against a real Postgres with pgvector;
CI does the same and also builds the Docker image.

## Credits

Written and directed by **Vincent** ([@rblvince](https://github.com/rblvince)), built with Claude Code as an AI pair programmer.
Released under the [MIT License](LICENSE). Scene cards come from
[Cineteca](https://github.com/rblvince/cineteca).

<p align="center"><img src="docs/brand/logo.png" alt="rblvince clapperboard mark" width="32"></p>
