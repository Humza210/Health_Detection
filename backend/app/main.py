"""FastAPI application entrypoint for the Tessera platform.

Tessera is a multi-module platform — each module (Telehealth, future
EEG-ADHD, future Adolescent) is a self-contained subpackage under
`app.modules.*` that exposes a single mountable class with a
`mount(app, api_prefix)` method.

This entrypoint owns only the cross-cutting concerns: lifespan
(MongoDB connect/disconnect), CORS, JSON error mapping, /docs, the
auth router, and the health probes. Everything domain-specific lives
inside a module.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pymongo.errors import PyMongoError

from .config import get_settings
from .database import close_mongo_connection, connect_to_mongo
from .modules.adolescent import AdolescentModule
from .modules.telehealth import TelehealthModule
from .routers import auth, health

log = logging.getLogger("tessera")

PLATFORM_NAME = "Tessera"
PLATFORM_VERSION = "0.3.0"

# Registry of platform modules. Each entry is a (id, factory) pair —
# the factory is called once at app construction and the resulting
# module is mounted via `module.mount(app, api_prefix=...)`.
# Add a new module here when one ships.
_MODULE_FACTORIES = (
    ("telehealth", TelehealthModule),
    ("adolescent", AdolescentModule),
)


async def _warm_adolescent_models() -> None:
    """Eagerly load the three Adolescent Keras checkpoints in a worker
    thread on startup. Without this, the FIRST user request after a
    deploy pays ~10s of TensorFlow cold-start + 3 × model loads, which
    blows past DO's 30s gateway timeout and surfaces as 504s for the
    user — especially on the voice endpoint where Whisper also runs."""
    import asyncio
    import logging
    log = logging.getLogger("adolescent.warmup")

    def _load_all():
        try:
            from .modules.adolescent.services import age_gate, face_construct_keras, voice_construct_keras
            age_gate._load()
            face_construct_keras._load()
            voice_construct_keras._load()
            log.info("adolescent: warmed face_construct, age_estimator, voice_construct")
        except Exception as exc:  # noqa: BLE001
            log.warning("adolescent warmup failed (will lazy-load on first request): %s", exc)

    # Run in a worker thread so the event loop isn't blocked while TF
    # imports + loads the 3 .keras files (~10s combined on CPU).
    asyncio.get_event_loop().run_in_executor(None, _load_all)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    if settings.app_env != "test":
        await connect_to_mongo()
        await _warm_adolescent_models()
    yield
    if settings.app_env != "test":
        await close_mongo_connection()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=f"{PLATFORM_NAME} platform API",
        version=PLATFORM_VERSION,
        description=(
            f"{PLATFORM_NAME} — multi-module decision-support platform. "
            "Each module is self-contained under /api/v1/<module>/*. "
            "Not a medical device. Decision support only."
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
    # Cross-cutting routers — live at the platform level, not inside a
    # module. Auth in particular is shared identity across modules.
    app.include_router(health.router, prefix=api_prefix)
    app.include_router(auth.router, prefix=api_prefix)

    # Mount each platform module. New modules slot in alongside
    # Telehealth by appending to _MODULE_FACTORIES above.
    mounted_modules: list[dict] = []
    for _module_id, factory in _MODULE_FACTORIES:
        module = factory()
        module.mount(app, api_prefix=api_prefix)
        mounted_modules.append({
            "id": module.info.id,
            "name": module.info.name,
            "tagline": module.info.tagline,
            "version": module.info.version,
            "path": f"{api_prefix}/{module.info.id}",
        })

    @app.exception_handler(PyMongoError)
    async def _mongo_exc_handler(request: Request, exc: PyMongoError) -> JSONResponse:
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
        return {
            "platform": PLATFORM_NAME,
            "version": PLATFORM_VERSION,
            "docs": "/docs",
            "modules": mounted_modules,
        }

    @app.get(f"{api_prefix}/_modules")
    async def list_modules() -> dict:
        """Module directory — the platform shell uses this to render
        the module switcher and route the user to the right sub-app."""
        return {"platform": PLATFORM_NAME, "modules": mounted_modules}

    return app


app = create_app()
