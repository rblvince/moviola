"""Semantic search: the closest chunk of each document, best documents first."""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session

from moviola.corpus import Kind
from moviola.models import ChunkRow, DocumentRow


@dataclass(frozen=True)
class SearchHit:
    document_id: str
    kind: str
    title: str
    section: str
    text: str
    similarity: float


def _title(kind: str, meta: dict[str, object]) -> str:
    if kind == "scena":
        return f"{meta.get('film')} ({meta.get('regista')}, {meta.get('anno')})"
    if kind == "regola":
        return f"Grammatica del cinema: {meta.get('elemento')}"
    return str(meta.get("regista"))


def search(
    session: Session, query_embedding: list[float], k: int, kind: Kind | None = None
) -> list[SearchHit]:
    distance = ChunkRow.embedding.cosine_distance(query_embedding)
    best_per_document = (
        select(
            ChunkRow.document_id,
            ChunkRow.section,
            ChunkRow.text,
            (1 - distance).label("similarity"),
        )
        .where(ChunkRow.embedding.is_not(None))
        .ext(distinct_on(ChunkRow.document_id))
        .order_by(ChunkRow.document_id, distance)
        .subquery()
    )
    query = (
        select(best_per_document, DocumentRow.kind, DocumentRow.metadata_)
        .join(DocumentRow, DocumentRow.id == best_per_document.c.document_id)
        .order_by(best_per_document.c.similarity.desc())
        .limit(k)
    )
    if kind is not None:
        query = query.where(DocumentRow.kind == kind)
    return [
        SearchHit(
            document_id=row.document_id,
            kind=row.kind,
            title=_title(row.kind, row.metadata_),
            section=row.section,
            text=row.text,
            similarity=float(row.similarity),
        )
        for row in session.execute(query)
    ]
