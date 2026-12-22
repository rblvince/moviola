"""Moviola: a Python RAG API over the Cineteca film-scene archive."""

from moviola.app import create_app

__all__ = ["create_app"]


def main() -> None:
    import uvicorn

    uvicorn.run("moviola.app:create_app", factory=True, host="127.0.0.1", port=8000)
