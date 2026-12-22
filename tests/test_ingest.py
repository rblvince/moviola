from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from moviola.corpus import load_corpus, parse_document
from moviola.ingest import IngestSummary, ingest
from moviola.models import ChunkRow, DocumentRow

pytestmark = pytest.mark.db

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"


def _count(session: Session, model: type[DocumentRow] | type[ChunkRow]) -> int:
    return session.scalar(select(func.count()).select_from(model)) or 0


def test_ingest_writes_documents_and_chunks(session: Session) -> None:
    summary = ingest(session, load_corpus(FIXTURES))

    assert summary == IngestSummary(written=2, removed=0, unchanged=0)
    assert _count(session, DocumentRow) == 2
    assert _count(session, ChunkRow) == 3
    kane = session.get(DocumentRow, "kane-colazione")
    assert kane is not None
    assert kane.metadata_["anno"] == 1941
    assert [c.section for c in kane.chunks] == ["Cosa succede", "Come è girata"]


def test_ingest_twice_leaves_unchanged_documents_alone(session: Session) -> None:
    docs = load_corpus(FIXTURES)
    ingest(session, docs)

    summary = ingest(session, docs)

    assert summary == IngestSummary(written=0, removed=0, unchanged=2)
    assert _count(session, ChunkRow) == 3


def test_ingest_rewrites_changed_and_removes_missing(session: Session) -> None:
    ingest(session, load_corpus(FIXTURES))
    changed = parse_document(
        "---\nid: kane-colazione\ntipo: scena\nfilm: Quarto potere\nregista: Orson Welles\n"
        "anno: 1941\n---\n## Nuova\ntesto nuovo\n",
        "scene/kane-colazione.md",
    )

    summary = ingest(session, [changed])

    assert summary == IngestSummary(written=1, removed=1, unchanged=0)
    assert session.get(DocumentRow, "orson-welles") is None
    assert _count(session, ChunkRow) == 1
