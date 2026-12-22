"""A deterministic bag-of-words embedder: shared words → closer vectors."""

import hashlib
import math
import re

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
