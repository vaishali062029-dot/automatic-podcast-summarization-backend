"""FastAPI application factory.

Run with:  uvicorn app.main:create_app --factory
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import auth, misc, podcasts, users
from app.core.config import Settings, get_settings
from app.core.errors import error_body, register_error_handlers
from app.core.logging import configure_logging
from app.dependencies import Container, build_container

logger = logging.getLogger("app")

API_DESCRIPTION = """
REST API of the **Automatic Podcast Summarization System**.

Upload a podcast (or paste a public audio / RSS link), and the system transcribes it with speaker labels and
timestamps, then generates a grounded, structured summary: short & detailed summaries, key takeaways, bullet
points, chapters, keywords, topics, verified quotes and actionable insights.

Authenticate with `POST /api/auth/login`, then click **Authorize** and paste the `access_token`.
"""


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    container = container or build_container(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.environment != "production" and settings.is_sqlite:
            container.db.create_all()  # convenience for local dev; production uses Alembic migrations
        manager = None
        if settings.run_worker_in_process:
            from app.workers.runner import WorkerManager

            manager = WorkerManager(container.pipeline_deps)
            manager.start()
        logger.info("API started (env=%s, storage=%s, stt=%s, llm=%s)", settings.environment,
                    settings.storage_backend, settings.transcription_provider, settings.llm_provider)
        yield
        if manager:
            manager.stop()
        container.db.dispose()

    app = FastAPI(
        title="Podcast Summarizer API",
        version=settings.app_version,
        description=API_DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    app.state.container = container
    register_error_handlers(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        max_age=600,
    )

    upload_limit = settings.max_upload_bytes + 1024 * 1024  # file + multipart overhead

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        # Reject oversized uploads before the multipart body is parsed.
        if request.method == "POST" and request.url.path.endswith("/podcasts/upload"):
            length = request.headers.get("content-length")
            if length is None:
                return JSONResponse(error_body("length_required", "Upload size unknown (missing Content-Length)."),
                                    status_code=411)
            if int(length) > upload_limit:
                return JSONResponse(
                    error_body("file_too_large", f"The file is larger than the {settings.max_upload_mb} MB limit."),
                    status_code=413,
                )
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        if not request.url.path.endswith("/status"):  # status polling would flood the logs
            logger.info("%s %s -> %s (%.0f ms) [%s]", request.method, request.url.path, response.status_code,
                        elapsed_ms, request_id)
        return response

    api = APIRouter(prefix="/api")
    api.include_router(misc.router)
    api.include_router(auth.router)
    api.include_router(users.router)
    api.include_router(podcasts.router)
    app.include_router(api)

    @app.get("/", include_in_schema=False)
    def root():
        return {"name": settings.app_name, "docs": "/docs", "health": "/api/health"}

    return app
