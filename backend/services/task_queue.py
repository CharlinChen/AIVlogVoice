"""In-memory priority task queue + background worker thread (docs/design/02 §4)."""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any

from backend.config import Config
from backend.pipeline.models import ModelCache
from backend.processor.timeline import run_timeline_job
from backend.processor.worker import Job, JobKind, WorkerContext, run_main_job, run_segment_reprocess_job
from backend.services.cleanup import repair_interrupted_tasks
from backend.services.workspace import WorkspaceManager

logger = logging.getLogger(__name__)

PRIORITY_REPROCESS = 0
PRIORITY_MAIN = 1


class TaskQueue:
    """Single-worker serial queue with priority ordering and task-status helpers."""

    def __init__(self, cfg: Config, manager: WorkspaceManager, models: ModelCache):
        self.cfg = cfg
        self.manager = manager
        self.models = models
        self._queue: queue.PriorityQueue[Job] = queue.PriorityQueue()
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.ctx = WorkerContext(cfg, manager, models)
        self.max_pending = int(cfg.queue.get("max_pending_jobs", 64))

    # -- lifecycle ------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="aivlog-worker", daemon=True)
        self._thread.start()
        logger.info("worker thread started")

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        logger.info("worker thread stopped")

    def worker_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # -- enqueue --------------------------------------------------------
    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def pending_count(self) -> int:
        return self._queue.qsize()

    def enqueue(self, kind: JobKind, task_id: str, payload: dict[str, Any] | None = None) -> Job:
        if self._queue.qsize() >= self.max_pending:
            raise queue.Full("queue full")
        priority = PRIORITY_MAIN if kind == JobKind.MAIN else PRIORITY_REPROCESS
        job = Job(
            priority=priority,
            seq=self._next_seq(),
            kind=kind,
            task_id=task_id,
            payload=payload or {},
        )
        self._queue.put(job)
        logger.info("enqueued job kind=%s task=%s payload=%s", kind.value, task_id, payload or {})
        return job

    def enqueue_main(self, task_id: str) -> Job:
        return self.enqueue(JobKind.MAIN, task_id, {})

    def enqueue_reprocess(self, task_id: str, payload: dict[str, Any]) -> Job:
        return self.enqueue(JobKind.SEGMENT_REPROCESS, task_id, payload)

    # -- worker loop ----------------------------------------------------
    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            started = time.time()
            try:
                if job.kind == JobKind.SEGMENT_REPROCESS:
                    run_segment_reprocess_job(job, self.ctx)
                elif job.kind == JobKind.TIMELINE:
                    run_timeline_job(job, self.ctx)
                else:
                    run_main_job(job, self.ctx)
            except Exception:  # noqa: BLE001
                logger.exception("unhandled error running job kind=%s task=%s", job.kind, job.task_id)
            finally:
                logger.info(
                    "job done kind=%s task=%s elapsed=%.2fs",
                    job.kind.value, job.task_id, time.time() - started,
                )
                self._queue.task_done()


def repair_on_startup(manager: WorkspaceManager) -> int:
    return repair_interrupted_tasks(manager)
