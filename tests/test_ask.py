from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import FailingLLM, FakeEmbedder, FakeLLM
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from moviola.answer import (
    NO_RESULTS,
    AnswerDraft,
    AnthropicLLM,
    LLMFailedError,
    LLMUnavailableError,
    ask,
)
from moviola.app import create_app
from moviola.corpus import load_corpus
from moviola.ingest import embed_missing, ingest

FIXTURES = Path(__file__).parent / "fixtures" / "corpus"
QUESTION = "Come è girato il tavolo della colazione?"


@pytest.fixture
def loaded(session: Session) -> FakeEmbedder:
    embedder = FakeEmbedder()
    ingest(session, load_corpus(FIXTURES))
    embed_missing(session, embedder)
    return embedder


@pytest.mark.db
def test_ask_sends_retrieved_scenes_and_keeps_valid_citations(
    session: Session, loaded: FakeEmbedder
) -> None:
    llm = FakeLLM(answer="Con panoramiche a schiaffo.", citations=["kane-colazione"])

    result = ask(session, loaded, llm, QUESTION, k=3)

    assert 'id="kane-colazione"' in llm.prompts[0]
    assert result.answer == "Con panoramiche a schiaffo."
    assert [c.document_id for c in result.citations] == ["kane-colazione"]
    assert result.citations[0].title == "Quarto potere (Orson Welles, 1941)"


@pytest.mark.db
def test_ask_drops_citations_that_were_not_retrieved(
    session: Session, loaded: FakeEmbedder
) -> None:
    llm = FakeLLM(citations=["inventato", "kane-colazione", "kane-colazione"])

    result = ask(session, loaded, llm, QUESTION, k=3)

    assert [c.document_id for c in result.citations] == ["kane-colazione"]


@pytest.mark.db
def test_ask_without_context_does_not_call_the_llm(session: Session) -> None:
    llm = FakeLLM()

    result = ask(session, FakeEmbedder(), llm, QUESTION, k=3)

    assert result.answer == NO_RESULTS
    assert result.citations == []
    assert llm.prompts == []


@pytest.mark.db
def test_ask_endpoint_returns_answer_and_citations(session: Session, loaded: FakeEmbedder) -> None:
    llm = FakeLLM(answer="Così.", citations=["kane-colazione"])
    client = TestClient(create_app(session_factory=lambda: session, embedder=loaded, llm=llm))

    response = client.post("/ask", json={"question": QUESTION, "k": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Così."
    assert body["citations"][0]["document_id"] == "kane-colazione"
    assert set(body["citations"][0]) == {"document_id", "title", "section"}


@pytest.mark.db
@pytest.mark.parametrize(
    "payload",
    [{}, {"question": ""}, {"question": "x" * 501}, {"question": "ok", "k": 0}],
)
def test_ask_endpoint_rejects_invalid_body(
    session: Session, loaded: FakeEmbedder, payload: dict[str, str | int]
) -> None:
    client = TestClient(create_app(session_factory=lambda: session, embedder=loaded, llm=FakeLLM()))

    assert client.post("/ask", json=payload).status_code == 422


@pytest.mark.db
@pytest.mark.parametrize(
    ("error", "status"),
    [(LLMUnavailableError("giù"), 503), (LLMFailedError("rotto"), 502)],
)
def test_ask_endpoint_maps_llm_errors(
    session: Session, loaded: FakeEmbedder, error: Exception, status: int
) -> None:
    client = TestClient(
        create_app(session_factory=lambda: session, embedder=loaded, llm=FailingLLM(error))
    )

    response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == status
    assert response.json()["detail"] == str(error)


class _FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    def parse(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def _client(stop_reason: str) -> Any:
    draft = AnswerDraft(answer="ok", citations=["a"])
    return SimpleNamespace(
        messages=_FakeMessages(SimpleNamespace(stop_reason=stop_reason, parsed_output=draft))
    )


def test_anthropic_llm_returns_the_parsed_draft() -> None:
    client = _client("end_turn")
    llm = AnthropicLLM(model="claude-haiku-5-5", client=client)

    draft = llm.complete("sys", "prompt")

    assert draft == AnswerDraft(answer="ok", citations=["a"])
    assert client.messages.kwargs["model"] == "claude-haiku-5-5"
    assert client.messages.kwargs["output_format"] is AnswerDraft


def test_anthropic_llm_rejects_a_truncated_answer() -> None:
    llm = AnthropicLLM(model="claude-haiku-5-5", client=_client("max_tokens"))

    with pytest.raises(LLMFailedError):
        llm.complete("sys", "prompt")


class _RaisingMessages:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def parse(self, **kwargs: Any) -> Any:
        raise self.error


def test_anthropic_llm_reports_missing_credentials_as_unavailable() -> None:
    error = TypeError('"Could not resolve authentication method. Expected one of api_key, ..."')
    llm = AnthropicLLM(
        model="claude-haiku-5-5", client=SimpleNamespace(messages=_RaisingMessages(error))
    )

    with pytest.raises(LLMUnavailableError, match="credentials"):
        llm.complete("sys", "prompt")


def test_anthropic_llm_does_not_hide_other_type_errors() -> None:
    llm = AnthropicLLM(
        model="claude-haiku-5-5",
        client=SimpleNamespace(messages=_RaisingMessages(TypeError("a real bug"))),
    )

    with pytest.raises(TypeError, match="a real bug"):
        llm.complete("sys", "prompt")
