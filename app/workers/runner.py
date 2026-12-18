"""Worker threads that poll the job queue.

Runs inside the web service (RUN_WORKER_IN_PROCESS=true, the free-tier mode) or standalone:

    python -m app.workers.runner
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
import uuid

from app.workers import queue
from app.workers.pipeline import PipelineDeps, process_job

logger = logging.getLogger(__name__)


class WorkerManager:
    def __init__(self, deps: PipelineDeps):
        self.deps = deps
        self.settings = deps.settings
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._worker_ids: list[str] = []
        base = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self._base_id = base

    def start(self) -> None:
        recovered = queue.recover_stale(self.deps.db, self.settings.job_stale_seconds)
        if recovered:
            logger.info("Recovered %d interrupted job(s) at startup", recovered)
        for i in range(self.settings.worker_concurrency):
            worker_id = f"{self._base_id}-w{i}"
            self._worker_ids.append(worker_id)
            t = threading.Thread(target=self._loop, args=(worker_id,), name=f"worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        logger.info("Started %d worker thread(s)", len(self._threads))

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=timeout)
        released = queue.release_jobs_of(self.deps.db, self._worker_ids)
        if released:
            logger.info("Released %d in-flight job(s) back to the queue", released)

    def _loop(self, worker_id: str) -> None:
        last_recovery = 0.0
        while not self._stop.is_set():
            try:
                if time.monotonic() - last_recovery > 30:
                    queue.recover_stale(self.deps.db, self.settings.job_stale_seconds)
                    last_recovery = time.monotonic()
                job_id = queue.claim_next(self.deps.db, worker_id)
                if job_id is None:
                    self._stop.wait(self.settings.worker_poll_seconds)
                    continue
                logger.info("Worker %s picked up job %s", worker_id, job_id)
                self._run_with_heartbeat(job_id, worker_id)
            except Exception:  # pragma: no cover - keep the worker alive (e.g. database briefly unavailable)
                logger.exception("Worker loop error")
                self._stop.wait(5)

    def _run_with_heartbeat(self, job_id: uuid.UUID, worker_id: str) -> None:
        done = threading.Event()

        def beat() -> None:
            while not done.wait(self.settings.job_heartbeat_seconds):
                try:
                    queue.heartbeat(self.deps.db, job_id, worker_id)
                except Exception:  # pragma: no cover
                    logger.warning("Heartbeat failed for job %s", job_id)

        hb = threading.Thread(target=beat, name=f"heartbeat-{job_id.hex[:6]}", daemon=True)
        hb.start()
        try:
            process_job(self.deps, job_id, worker_id)
        finally:
            done.set()
            hb.join(timeout=2)


def main() -> None:  # pragma: no cover - entry point for a dedicated worker service
    from app.core.config import get_settings
    from app.core.logging import configure_logging
    from app.dependencies import build_container

    settings = get_settings()
    configure_logging(settings.log_level)
    container = build_container(settings)
    manager = WorkerManager(container.pipeline_deps)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    manager.start()
    logger.info("Standalone worker running. Press Ctrl+C to stop.")
    stop.wait()
    manager.stop()


if __name__ == "__main__":  # pragma: no cover
    main()
