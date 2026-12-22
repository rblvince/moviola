from pathlib import Path

import pytest

from moviola.corpus import CorpusError, Document, load_corpus, parse_document

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"


def test_parse_document_splits_frontmatter_and_sections() -> None:
    text = (FIXTURES / "scene" / "kane-colazione.md").read_text()

    doc = parse_document(text, "scene/kane-colazione.md")

    assert doc.id == "kane-colazione"
    assert doc.kind == "scena"
    assert doc.metadata["anno"] == 1941
    assert [c.section for c in doc.chunks] == ["Cosa succede", "Come è girata"]
    assert doc.chunks[0].text == "Nove anni di matrimonio in sei colazioni."


def test_chunk_embedding_text_carries_film_context() -> None:
    text = (FIXTURES / "scene" / "kane-colazione.md").read_text()

    doc = parse_document(text, "scene/kane-colazione.md")

    assert doc.chunks[0].embedding_text.startswith(
        "Quarto potere (Orson Welles, 1941) — Cosa succede\n"
    )


def test_parse_document_rejects_missing_frontmatter() -> None:
    with pytest.raises(CorpusError, match="frontmatter"):
        parse_document("## Solo testo\nniente blocco", "scene/x.md")


def test_parse_document_rejects_id_not_matching_filename() -> None:
    text = (FIXTURES / "scene" / "kane-colazione.md").read_text()

    with pytest.raises(CorpusError, match="filename"):
        parse_document(text, "scene/altro-nome.md")


def test_parse_document_rejects_body_without_sections() -> None:
    text = "---\nid: x\ntipo: regista\nregista: X\n---\nsolo testo\n"

    with pytest.raises(CorpusError, match="section"):
        parse_document(text, "registi/x.md")


def test_content_hash_changes_with_text() -> None:
    a = parse_document("---\nid: x\ntipo: regista\nregista: X\n---\n## A\nuno\n", "registi/x.md")
    b = parse_document("---\nid: x\ntipo: regista\nregista: X\n---\n## A\ndue\n", "registi/x.md")

    assert a.content_hash != b.content_hash


def test_load_corpus_reads_every_folder_sorted() -> None:
    docs = load_corpus(FIXTURES)

    assert [d.id for d in docs] == ["kane-colazione", "orson-welles"]
    assert all(isinstance(d, Document) for d in docs)


def test_load_corpus_rejects_wrong_kind_for_folder(tmp_path: Path) -> None:
    (tmp_path / "scene").mkdir()
    (tmp_path / "scene" / "x.md").write_text(
        "---\nid: x\ntipo: regista\nregista: X\n---\n## A\nb\n"
    )

    with pytest.raises(CorpusError, match="scene/"):
        load_corpus(tmp_path)


def test_metadata_dates_become_json_safe_strings() -> None:
    doc = parse_document(
        "---\nid: x\ntipo: regista\nregista: X\nvisto: 2026-12-22\n---\n## A\nb\n", "registi/x.md"
    )

    assert doc.metadata["visto"] == "2026-12-22"
