from pathlib import Path

import pytest
from fakes import FakeEmbedder
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from moviola.app import create_app
from moviola.corpus import load_corpus
from moviola.ingest import embed_missing, ingest
from moviola.models import ChunkRow
from moviola.search import search

pytestmark = pytest.mark.db

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"


@pytest.fixture
def loaded(session: Session) -> FakeEmbedder:
    embedder = FakeEmbedder()
    ingest(session, load_corpus(FIXTURES))
    embed_missing(session, embedder)
    return embedder


def test_embed_missing_fills_every_chunk_once(session: Session) -> None:
    embedder = FakeEmbedder()
    ingest(session, load_corpus(FIXTURES))

    first = embed_missing(session, embedder)
    second = embed_missing(session, embedder)

    assert (first, second) == (3, 0)
    assert session.scalars(select(ChunkRow).where(ChunkRow.embedding.is_(None))).all() == []


def test_search_ranks_the_matching_document_first(session: Session, loaded: FakeEmbedder) -> None:
    hits = search(session, loaded.query("panoramiche a schiaffo tavolo"), k=5)

    assert hits[0].document_id == "kane-colazione"
    assert hits[0].section == "Come è girata"
    assert hits[0].similarity > hits[-1].similarity


def test_search_returns_one_hit_per_document(session: Session, loaded: FakeEmbedder) -> None:
    hits = search(session, loaded.query("Kane Welles colazione"), k=5)

    ids = [h.document_id for h in hits]
    assert sorted(ids) == ["kane-colazione", "orson-welles"]


def test_search_filters_by_kind(session: Session, loaded: FakeEmbedder) -> None:
    hits = search(session, loaded.query("profondità di campo"), k=5, kind="scena")

    assert [h.document_id for h in hits] == ["kane-colazione"]


def test_search_endpoint_returns_hits(session: Session, loaded: FakeEmbedder) -> None:
    client = TestClient(create_app(session_factory=lambda: session, embedder=loaded))

    response = client.get("/search", params={"q": "tavolo che si allunga", "k": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "tavolo che si allunga"
    assert [h["document_id"] for h in body["hits"]] == ["kane-colazione"]
    assert body["hits"][0]["title"] == "Quarto potere (Orson Welles, 1941)"


@pytest.mark.parametrize(
    "params",
    [
        {"q": ""},
        {"q": "x" * 501},
        {"q": "ok", "k": 0},
        {"q": "ok", "k": 21},
        {"q": "ok", "kind": "x"},
    ],
)
def test_search_endpoint_rejects_invalid_params(
    session: Session, loaded: FakeEmbedder, params: dict[str, str | int]
) -> None:
    client = TestClient(create_app(session_factory=lambda: session, embedder=loaded))

    response = client.get("/search", params=params)

    assert response.status_code == 422
