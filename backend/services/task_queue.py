"""In-memory priority task queue + background worker thread (docs/design/02 §4)."""
from __future__ import annotations

import heapq
import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from backend.config import Config, PROJECT_ROOT
from backend.pipeline.models import ModelCache
from backend.processor.timeline import run_timeline_job
from backend.processor.worker import Job, JobKind, WorkerContext, run_segment_reprocess_job
from backend.services.cleanup import repair_interrupted_tasks
from backend.services.progress import clear_memory_progress
from backend.services.vllm_server import get_vllm_manager
from backend.services.workspace import Workspace, WorkspaceManager

logger = logging.getLogger(__name__)

PRIORITY_REPROCESS = 0
PRIORITY_MAIN = 1


class JobQueue(queue.PriorityQueue[Job]):
    def discard(self, job: Job) -> None:
        with self.mutex:
            if job in self.queue:
                self.queue.remove(job)
                heapq.heapify(self.queue)
                self.unfinished_tasks -= 1
                if self.unfinished_tasks == 0:
                    self.all_tasks_done.notify_all()
                self.not_full.notify()


class TaskQueue:
    """Single-worker serial queue with priority ordering and task-status helpers."""

    def __init__(self, cfg: Config, manager: WorkspaceManager, models: ModelCache):
        self.cfg = cfg
        self.manager = manager
        self.models = models
        self._queue = JobQueue()
        self._main_jobs: dict[str, Job] = {}
        self._active_main: tuple[Job, subprocess.Popen[bytes]] | None = None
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
        active = self._active_main
        if active is not None:
            job, process = active
            with self.manager.lock_for(job.task_id):
                self._terminate_main(process)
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
        with self.manager.lock_for(task_id):
            job = self.enqueue(JobKind.MAIN, task_id)
            self._main_jobs[task_id] = job
            return job

    def enqueue_reprocess(self, task_id: str, payload: dict[str, Any]) -> Job:
        return self.enqueue(JobKind.SEGMENT_REPROCESS, task_id, payload)

    def cancel_main(self, ws: Workspace) -> bool:
        with self.manager.lock_for(ws.task_id):
            task = ws.read_task() or {}
            if task.get("status") == "cancelled":
                return True
            if task.get("status") not in {"queued", "running"}:
                return False
            job = self._main_jobs.get(ws.task_id)
            active = self._active_main
            if active is not None and active[0] is job:
                self._terminate_main(active[1])
                task = ws.read_task() or {}
                if task.get("status") not in {"queued", "running"}:
                    return False
            if job is not None:
                self._queue.discard(job)
                del self._main_jobs[ws.task_id]
            self._set_main_status(ws, task, "cancelled", "任务已强行结束")
            return True

    @staticmethod
    def _terminate_main(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is not None:
            return
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if process.poll() is None:
                process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=10)

    @staticmethod
    def _set_main_status(ws: Workspace, task: dict[str, Any], status: str, message: str) -> None:
        now = time.time()
        progress = ws.read_progress() or {}
        stage = progress.get("stage") or "task"
        error = {"stage": stage, "message": message, "time": now} if status == "failed" else None
        progress.update(status=status, message=message, error=error, updated_at=now)
        ws.save_progress(progress)
        clear_memory_progress(ws.task_id)
        task["status"] = status
        task.setdefault("events", []).append({"time": now, "stage": stage, "event": status, "detail": message})
        task["events"] = task["events"][-100:]
        ws.save_task(task)

    def _start_main_process(self, job: Job) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            [sys.executable, "-m", "backend.processor.worker", job.task_id],
            cwd=PROJECT_ROOT, stdin=subprocess.PIPE,
            start_new_session=sys.platform != "win32",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
        )

    def _run_main(self, job: Job) -> None:
        mgr = get_vllm_manager(self.cfg)
        mgr.mark_busy("main")
        process = None
        error = "处理进程意外退出"
        lock = self.manager.lock_for(job.task_id)
        try:
            with lock:
                if self._main_jobs.get(job.task_id) is not job or self._stop.is_set():
                    return
            # Let the child own any vLLM server it starts, including its state file.
            mgr.stop_if_running()
            if not self.cfg.fake_models:
                self.models.release_all()
            with lock:
                if self._main_jobs.get(job.task_id) is not job or self._stop.is_set():
                    return
                clear_memory_progress(job.task_id)
                process = self._start_main_process(job)
                self._active_main = (job, process)
                if self._stop.is_set():
                    self._terminate_main(process)
            process.communicate(json.dumps(self.cfg.as_dict()).encode("utf-8"))
            error = f"处理进程意外退出（退出码 {process.returncode}）"
        except Exception as exc:
            error = str(exc)
            logger.exception("task %s worker process failed", job.task_id)
        finally:
            try:
                if process is not None:
                    self._terminate_main(process)
                    mgr.stop_if_running()
            finally:
                mgr.mark_idle("main")
                with lock:
                    if process is not None:
                        self._active_main = None
                    if self._main_jobs.get(job.task_id) is job:
                        del self._main_jobs[job.task_id]
                        if not self._stop.is_set():
                            ws = self.manager.get(job.task_id)
                            task = ws.read_task() or {}
                            if task.get("status") in {"queued", "running"}:
                                self._set_main_status(ws, task, "failed", error)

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
                    self._run_main(job)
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
