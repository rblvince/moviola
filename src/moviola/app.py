"""FastAPI application factory for Moviola."""

from fastapi import FastAPI
from pydantic import BaseModel

SERVICE_NAME = "moviola"


class HealthResponse(BaseModel):
    status: str
    service: str


def create_app() -> FastAPI:
    app = FastAPI(title="Moviola", version="0.1.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", service=SERVICE_NAME)

    return app
