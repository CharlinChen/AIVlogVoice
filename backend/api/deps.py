"""FastAPI dependencies, shared app state, and standard error helpers."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from fastapi import HTTPException, Request

from backend.config import Config
from backend.pipeline.models import ModelCache
from backend.pipeline.options import InvalidOption, parse_upload_options, resolve_task_options
from backend.pipeline.reprocess import parse_segment_enhance
from backend.services.progress import get_memory_progress
from backend.services.task_queue import TaskQueue
from backend.services.vllm_server import moss_available
from backend.services.workspace import Workspace, WorkspaceManager

logger = logging.getLogger(__name__)


class AppState:
    def __init__(self, cfg: Config, manager: WorkspaceManager, models: ModelCache, queue: TaskQueue):
        self.cfg = cfg
        self.manager = manager
        self.models = models
        self.queue = queue


def get_state(request: Request) -> AppState:
    return request.app.state.aivlog


def api_error(status_code: int, code: str, message: str, detail: Any = None) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"error": {"code": code, "message": message, "detail": detail}},
    )


def get_workspace(state: AppState, task_id: str) -> Workspace:
    try:
        return state.manager.get(task_id)
    except Exception as exc:  # WorkspaceError
        from backend.services.workspace import WorkspaceError

        if isinstance(exc, WorkspaceError):
            raise api_error(exc.status_code, exc.code, exc.message) from exc
        raise


def parse_reprocess_options(state: AppState, ws: Workspace, raw: Any, *, allow_skip: bool = False) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise api_error(400, "invalid_option", "options must be an object")
    profile = state.cfg.profile()
    defaults = resolve_task_options(ws.read_task(), profile)
    if "pre_enhance" not in defaults:
        defaults.update(
            pre_enhance=defaults["enhance"] and bool(profile["enhance"].get("enabled")),
            post_sr=bool(profile["sr"].get("enabled", True)),
            post_loudness=bool(state.cfg.loudness.get("enabled", True)),
        )
    requested = {**defaults, **raw}
    skip = allow_skip and requested["asr_engine"] == "skip"
    if skip:
        requested.update(pre_enhance=False, pre_sr=False, pre_loudness=False)
    try:
        options = parse_upload_options(profile, asr_engine_raw=None if skip else requested["asr_engine"], processing=requested)
        if skip:
            options["asr_engine"] = "skip"
        if "enhancement" in raw:
            options["enhancement"] = parse_segment_enhance(raw["enhancement"])
    except InvalidOption as exc:
        raise api_error(400, "invalid_option", str(exc)) from exc
    if options["asr_engine"] == "moss":
        ok, reason = moss_available(state.cfg)
        if not ok:
            raise api_error(400, "moss_unavailable", reason)
    return options


def effective_progress(state: AppState, ws: Workspace) -> dict[str, Any]:
    """Latest progress: memory first, then progress.json, then task-derived defaults."""
    mem = get_memory_progress(ws.task_id)
    if mem:
        return mem
    disk = ws.read_progress()
    if isinstance(disk, dict):
        return disk
    task = ws.read_task() or {}
    return {
        "status": task.get("status", "queued"),
        "stage": None,
        "stage_index": 0,
        "stage_count": 0,
        "stage_progress": 0.0,
        "overall_percent": 100.0 if task.get("status") == "done" else 0.0,
        "message": "",
        "error": None,
        "updated_at": task.get("updated_at", time.time()),
    }


def sanitize_upload_filename(raw: str | None) -> str:
    name = (raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    name = name.strip(". ")
    if not name:
        return "audio.bin"
    if len(name) > 180:
        stem, dot, ext = name.rpartition(".")
        if dot and len(ext) <= 10:
            name = stem[: 180 - len(ext) - 1] + "." + ext
        else:
            name = name[:180]
    return name
