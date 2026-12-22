"""Read the Cineteca markdown corpus: YAML frontmatter plus '## ' sections."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import yaml

Kind = Literal["scena", "regista", "regola"]

FOLDERS: dict[str, Kind] = {"scene": "scena", "registi": "regista", "regole": "regola"}
_FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.DOTALL)
_ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_SECTION = re.compile(r"^## ", re.MULTILINE)

# Bump when parsing changes what is stored, so the next ingest rewrites every document.
PARSER_VERSION = 2
SHOTS_SECTION = "Inquadrature"
# Shot fields worth searching, in display order; provenance stays out of the vectors.
_SHOT_FIELDS = (
    "scala",
    "angolo",
    "relazione",
    "movimenti",
    "obiettivo",
    "fuoco",
    "composizione",
    "luce_chiave",
    "luce_qualita",
    "luce_direzione",
    "colore",
    "suono",
)


class CorpusError(ValueError):
    """A corpus file is malformed; the message names the file."""


@dataclass(frozen=True)
class Chunk:
    section: str
    text: str
    embedding_text: str


@dataclass(frozen=True)
class Document:
    id: str
    kind: Kind
    metadata: dict[str, object]
    text: str
    content_hash: str
    chunks: tuple[Chunk, ...]


def _context(meta: dict[str, object], kind: Kind) -> str:
    if kind == "scena":
        return f"{meta.get('film')} ({meta.get('regista')}, {meta.get('anno')})"
    if kind == "regola":
        return f"Grammatica del cinema, {meta.get('elemento')}"
    return str(meta.get("regista"))


def content_hash(text: str, version: int = PARSER_VERSION) -> str:
    return hashlib.sha256(f"v{version}\n{text}".encode()).hexdigest()


def _format_value(value: object) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in cast(list[object], value))
    return str(value)


def _shot_line(shot: dict[str, object], position: int) -> str | None:
    description = shot.get("descrizione")
    if not isinstance(description, str) or not description.strip():
        return None
    details = "; ".join(
        f"{field}: {_format_value(shot[field])}" for field in _SHOT_FIELDS if shot.get(field)
    )
    line = f"{shot.get('n', position)}. {description.strip()}"
    return f"{line} ({details})" if details else line


def _shots_text(meta: dict[str, object]) -> str:
    shots = meta.get("shot")
    if not isinstance(shots, list):
        return ""
    lines = [
        _shot_line(cast(dict[str, object], shot), i)
        for i, shot in enumerate(cast(list[object], shots), start=1)
        if isinstance(shot, dict)
    ]
    return "\n".join(line for line in lines if line)


def _parse_meta(raw: str, file: str) -> dict[str, object]:
    try:
        meta: object = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise CorpusError(f"{file}: invalid YAML frontmatter ({exc})") from exc
    if not isinstance(meta, dict):
        raise CorpusError(f"{file}: frontmatter must be a mapping")
    # Round-trip through JSON so YAML dates become strings and the row fits JSONB.
    return cast(dict[str, object], json.loads(json.dumps(meta, default=str)))


def _split_sections(body: str, file: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    for block in _SECTION.split(body)[1:]:
        title, _, rest = block.partition("\n")
        text = rest.strip()
        if text:
            sections.append((title.strip(), text))
    if not sections:
        raise CorpusError(f"{file}: no '## ' section with text")
    return sections


def parse_document(text: str, file: str) -> Document:
    normalized = text.replace("\r\n", "\n")
    match = _FRONTMATTER.match(normalized)
    if not match:
        raise CorpusError(f"{file}: missing '---' frontmatter block")
    meta = _parse_meta(match.group(1), file)

    doc_id = meta.get("id")
    if not isinstance(doc_id, str) or not _ID.match(doc_id):
        raise CorpusError(f"{file}: invalid id {doc_id!r}")
    if Path(file).stem != doc_id:
        raise CorpusError(f"{file}: id {doc_id!r} does not match the filename")
    kind = meta.get("tipo")
    if kind not in FOLDERS.values():
        raise CorpusError(f"{file}: unknown tipo {kind!r}")
    kind = cast(Kind, kind)

    context = _context(meta, kind)
    sections = _split_sections(match.group(2), file)
    shots = _shots_text(meta) if kind == "scena" else ""
    if shots:
        sections.append((SHOTS_SECTION, shots))
    chunks = tuple(
        Chunk(section=s, text=t, embedding_text=f"{context} — {s}\n{t}") for s, t in sections
    )
    return Document(
        id=doc_id,
        kind=kind,
        metadata=meta,
        text=normalized,
        content_hash=content_hash(normalized),
        chunks=chunks,
    )


def load_corpus(root: Path) -> list[Document]:
    documents: list[Document] = []
    seen: set[str] = set()
    for folder, expected in FOLDERS.items():
        directory = root / folder
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.md")):
            file = f"{folder}/{path.name}"
            doc = parse_document(path.read_text(encoding="utf-8"), file)
            if doc.kind != expected:
                raise CorpusError(f"{file}: tipo {doc.kind!r} does not belong in {folder}/")
            if doc.id in seen:
                raise CorpusError(f"{file}: duplicate id {doc.id!r}")
            seen.add(doc.id)
            documents.append(doc)
    return documents
