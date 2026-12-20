"""Workspace lifecycle cleanup: startup repair of interrupted tasks, delete helpers."""
from __future__ import annotations

import logging
import time

from backend.services.workspace import Workspace, WorkspaceManager, write_json_atomic

logger = logging.getLogger(__name__)


def repair_interrupted_tasks(manager: WorkspaceManager) -> int:
    """Mark queued/running tasks as interrupted after server restart (docs/design/02 §4.2)."""
    repaired = 0
    for task_id in manager.list_task_ids():
        try:
            ws = Workspace(manager.path_for(task_id), task_id)
        except Exception:  # noqa: BLE001
            continue
        task = ws.read_task()
        if not isinstance(task, dict):
            continue
        if task.get("status") in {"queued", "running"}:
            now = time.time()
            task["status"] = "interrupted"
            task["updated_at"] = now
            ws.save_task(task, touch=False)
            events = task.setdefault("events", [])
            events.append({"time": now, "stage": "server", "event": "interrupted", "detail": "server_restart"})
            if len(events) > 100:
                del events[: len(events) - 100]
            ws.save_task(task, touch=False)
            progress = ws.read_progress() or {}
            progress.update(
                {
                    "status": "interrupted",
                    "message": "服务重启，任务中断，可重试",
                    "error": {"stage": progress.get("stage"), "message": "server_restart", "time": now},
                    "updated_at": now,
                }
            )
            write_json_atomic(ws.progress_path, progress)
            # also mark running operations interrupted
            for op in ws.list_operations():
                if op.get("status") in {"queued", "running"}:
                    op["status"] = "failed"
                    op["error"] = {"stage": op.get("stage"), "message": "server_restart", "time": now}
                    op["updated_at"] = now
                    ws.save_operation(op)
            repaired += 1
            logger.info("task %s marked interrupted (server restart)", task_id)
    return repaired
