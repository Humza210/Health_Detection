"""FastAPI application entrypoint."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pymongo.errors import PyMongoError

from .config import get_settings
from .database import close_mongo_connection, connect_to_mongo
from .routers import assessments, auth, clients, health, history, predict, sessions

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
    app.include_router(sessions.router, prefix=api_prefix)
    app.include_router(clients.router, prefix=api_prefix)
    app.include_router(assessments.router, prefix=api_prefix)

    @app.exception_handler(PyMongoError)
    async def _mongo_exc_handler(request: Request, exc: PyMongoError) -> JSONResponse:
        # Any Motor/pymongo error in any route becomes a clean 503 JSON instead
        # of FastAPI's default 500. The frontend can branch on `error` and we
        # avoid generic gateway 503 pages when the driver hangs.
        log.error(
            "PyMongo error on %s %s: %s: %s",
            request.method, request.url.path, exc.__class__.__name__, exc,
        )
        return JSONResponse(
            status_code=503,
            content={
                "error": "database_unavailable",
                "type": exc.__class__.__name__,
                "detail": str(exc),
                "hint": (
                    "Verify (1) Atlas Network Access allows 0.0.0.0/0 and is ACTIVE, "
                    "(2) the DB user has readWrite, "
                    "(3) the password in MONGODB_URI is URL-encoded."
                ),
            },
        )

    @app.get("/")
    async def root() -> dict:
        return {"name": "AgileWorld API", "version": "0.1.0", "docs": "/docs"}

    return app


app = create_app()
