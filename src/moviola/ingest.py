"""Load the corpus into Postgres, rewriting only documents whose content changed."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import Session

from moviola.corpus import Document, load_corpus
from moviola.embeddings import E5Embedder, Embedder
from moviola.models import ChunkRow, DocumentRow
from moviola.settings import Settings


@dataclass(frozen=True)
class IngestSummary:
    written: int
    removed: int
    unchanged: int


def _to_row(doc: Document) -> DocumentRow:
    return DocumentRow(
        id=doc.id,
        kind=doc.kind,
        metadata_=doc.metadata,
        text=doc.text,
        content_hash=doc.content_hash,
        chunks=[
            ChunkRow(section=c.section, text=c.text, embedding_text=c.embedding_text)
            for c in doc.chunks
        ],
    )


def ingest(session: Session, documents: Sequence[Document]) -> IngestSummary:
    """Sync the database with `documents`: the corpus is the source of truth."""
    rows = session.execute(select(DocumentRow.id, DocumentRow.content_hash))
    stored = {doc_id: content_hash for doc_id, content_hash in rows}
    incoming = {doc.id for doc in documents}
    to_write = [doc for doc in documents if stored.get(doc.id) != doc.content_hash]
    to_remove = [doc_id for doc_id in stored if doc_id not in incoming]

    stale = [doc.id for doc in to_write if doc.id in stored] + to_remove
    if stale:
        session.execute(delete(DocumentRow).where(DocumentRow.id.in_(stale)))
    session.add_all(_to_row(doc) for doc in to_write)
    session.commit()

    return IngestSummary(
        written=len(to_write),
        removed=len(to_remove),
        unchanged=len(documents) - len(to_write),
    )


EMBED_BATCH = 64


def embed_missing(session: Session, embedder: Embedder, batch_size: int = EMBED_BATCH) -> int:
    """Embed every chunk that has no vector yet; return how many were embedded."""
    total = 0
    while True:
        chunks = session.scalars(
            select(ChunkRow)
            .where(ChunkRow.embedding.is_(None))
            .order_by(ChunkRow.id)
            .limit(batch_size)
        ).all()
        if not chunks:
            return total
        vectors = embedder.passages([c.embedding_text for c in chunks])
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.embedding = vector
        session.commit()
        total += len(chunks)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Load a Cineteca corpus into Moviola.")
    parser.add_argument("corpus", type=Path, help="path to the corpus/ folder")
    args = parser.parse_args(argv)

    engine = create_engine(Settings().database_url)
    with Session(engine) as session:
        summary = ingest(session, load_corpus(args.corpus))
        embedded = embed_missing(session, E5Embedder())
    print(
        f"written {summary.written}, removed {summary.removed}, "
        f"unchanged {summary.unchanged}, embedded {embedded} chunks"
    )
