"""FastAPI application factory for Moviola."""

from collections.abc import Callable, Iterator
from functools import cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Query
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from moviola.embeddings import E5Embedder, Embedder
from moviola.search import search
from moviola.settings import Settings

SERVICE_NAME = "moviola"
MAX_QUERY_LENGTH = 500
MAX_RESULTS = 20


class HealthResponse(BaseModel):
    status: str
    service: str


class Hit(BaseModel):
    document_id: str
    kind: str
    title: str
    section: str
    text: str
    similarity: float


class SearchResponse(BaseModel):
    query: str
    hits: list[Hit]


def _default_session_factory() -> Callable[[], Session]:
    return sessionmaker(create_engine(Settings().database_url))


def create_app(
    session_factory: Callable[[], Session] | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    app = FastAPI(title="Moviola", version="0.1.0")

    @cache
    def sessions() -> Callable[[], Session]:
        return session_factory or _default_session_factory()

    @cache
    def get_embedder() -> Embedder:
        return embedder or E5Embedder()  # the model loads on the first search

    def get_session() -> Iterator[Session]:
        with sessions()() as session:
            yield session

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", service=SERVICE_NAME)

    @app.get("/search", response_model=SearchResponse)
    def search_endpoint(
        session: Annotated[Session, Depends(get_session)],
        q: Annotated[str, Query(min_length=1, max_length=MAX_QUERY_LENGTH)],
        k: Annotated[int, Query(ge=1, le=MAX_RESULTS)] = 5,
        kind: Literal["scena", "regista", "regola"] | None = None,
    ) -> SearchResponse:
        hits = search(session, get_embedder().query(q), k=k, kind=kind)
        return SearchResponse(query=q, hits=[Hit(**vars(h)) for h in hits])

    return app
