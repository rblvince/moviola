"""A deterministic bag-of-words embedder: shared words → closer vectors."""

import hashlib
import math
import re

from moviola.answer import AnswerDraft

DIM = 384


def _vector(text: str) -> list[float]:
    vec = [0.0] * DIM
    for word in re.findall(r"\w+", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeEmbedder:
    def __init__(self) -> None:
        self.passage_calls = 0

    def passages(self, texts: list[str]) -> list[list[float]]:
        self.passage_calls += 1
        return [_vector(t) for t in texts]

    def query(self, text: str) -> list[float]:
        return _vector(text)


class FakeLLM:
    """Returns a fixed draft and records every prompt it was given."""

    def __init__(self, answer: str = "Risposta.", citations: list[str] | None = None) -> None:
        self.answer = answer
        self.citations = citations or []
        self.prompts: list[str] = []

    def complete(self, system: str, prompt: str) -> "AnswerDraft":
        self.prompts.append(prompt)
        return AnswerDraft(answer=self.answer, citations=self.citations)


class FailingLLM:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def complete(self, system: str, prompt: str) -> "AnswerDraft":
        raise self.error
