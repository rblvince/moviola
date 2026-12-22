"""Text embeddings: the same model as Cineteca, so vectors stay comparable."""

from typing import Protocol

MODEL = "Xenova/multilingual-e5-small"
MODEL_FILE = "onnx/model_quantized.onnx"  # Cineteca loads it with dtype q8
DIM = 384


class Embedder(Protocol):
    def passages(self, texts: list[str]) -> list[list[float]]: ...

    def query(self, text: str) -> list[float]: ...


class E5Embedder:
    """multilingual-e5-small via fastembed; e5 wants 'passage: ' / 'query: ' prefixes."""

    def __init__(self) -> None:
        from fastembed import TextEmbedding
        from fastembed.common.model_description import ModelSource, PoolingType

        if MODEL not in {m["model"] for m in TextEmbedding.list_supported_models()}:
            TextEmbedding.add_custom_model(
                model=MODEL,
                pooling=PoolingType.MEAN,
                normalization=True,
                sources=ModelSource(hf=MODEL),
                dim=DIM,
                model_file=MODEL_FILE,
            )
        self._model = TextEmbedding(MODEL)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = [[float(x) for x in v] for v in self._model.embed(texts)]
        if any(len(v) != DIM for v in vectors):
            raise ValueError(f"{MODEL} returned vectors that are not {DIM}-dimensional")
        return vectors

    def passages(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"passage: {t}" for t in texts])

    def query(self, text: str) -> list[float]:
        return self._embed([f"query: {text}"])[0]
