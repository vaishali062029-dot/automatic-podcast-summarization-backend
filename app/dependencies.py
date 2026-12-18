"""Application container: wires settings, database, storage and provider factories together."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings
from app.core.database import Database
from app.core.rate_limit import SlidingWindowRateLimiter
from app.services.ingestion import Resolver, SafeFetcher, default_resolver
from app.services.llm import create_llm_client
from app.services.storage import Storage, create_storage
from app.services.transcription import create_transcriber
from app.workers.pipeline import PipelineDeps


@dataclass
class Container:
    settings: Settings
    db: Database
    storage: Storage
    pipeline_deps: PipelineDeps
    auth_limiter: SlidingWindowRateLimiter
    resolver: Resolver

    def new_fetcher(self) -> SafeFetcher:
        return self.pipeline_deps.fetcher_factory()


def build_container(settings: Settings, **overrides) -> Container:
    """Overrides (used by tests): db, storage, transcriber_factory, llm_factory, resolver, transport."""
    db = overrides.get("db") or Database(settings)
    storage = overrides.get("storage") or create_storage(settings)
    resolver: Resolver = overrides.get("resolver") or default_resolver
    transport = overrides.get("transport")
    deps = PipelineDeps(
        settings=settings,
        db=db,
        storage=storage,
        transcriber_factory=overrides.get("transcriber_factory") or (lambda: create_transcriber(settings)),
        llm_factory=overrides.get("llm_factory") or (lambda: create_llm_client(settings)),
        fetcher_factory=lambda: SafeFetcher(timeout=settings.download_timeout_seconds, resolver=resolver,
                                            transport=transport),
    )
    return Container(
        settings=settings, db=db, storage=storage, pipeline_deps=deps,
        auth_limiter=SlidingWindowRateLimiter(settings.auth_rate_limit_per_minute, 60),
        resolver=resolver,
    )
