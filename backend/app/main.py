"""FastAPI application entrypoint."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .database import close_mongo_connection, connect_to_mongo
from .routers import auth, health, history, predict

log = logging.getLogger("agileworld")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    if settings.app_env != "test":
        await connect_to_mongo()
    yield
    if settings.app_env != "test":
        await close_mongo_connection()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="AgileWorld — Mental Health Indicator API",
        version="0.1.0",
        description=(
            "Experimental CNN-based facial indicator detector. NOT a medical "
            "device. Outputs are for research/education only."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api_prefix = "/api/v1"
    app.include_router(health.router, prefix=api_prefix)
    app.include_router(auth.router, prefix=api_prefix)
    app.include_router(predict.router, prefix=api_prefix)
    app.include_router(history.router, prefix=api_prefix)

    @app.get("/")
    async def root() -> dict:
        return {"name": "AgileWorld API", "version": "0.1.0", "docs": "/docs"}

    return app


app = create_app()
