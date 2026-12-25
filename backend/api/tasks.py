"""Task routes: upload, list, detail, delete, retry, result, export, speakers, config (docs/design/02 §6)."""
from __future__ import annotations

import logging
import shutil
import subprocess
import time
import uuid
from typing import Any

from fastapi import APIRouter, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse

from backend.api.deps import (
    AppState,
    api_error,
    effective_progress,
    get_state,
    get_workspace,
    sanitize_upload_filename,
)
from backend.pipeline.options import DEFAULT_ENHANCE_MODEL, ENHANCE_MODEL_SAMPLE_RATES, InvalidOption, parse_upload_options
from backend.pipeline.reprocess import segment_enhance_defaults
from backend.services.export import export_review, export_task
from backend.services.vllm_server import moss_available
from backend.services.workspace import (
    Workspace,
    WorkspaceError,
    validate_export_filename,
    validate_speaker_id,
    validate_task_id,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

CHUNK_SIZE = 1024 * 1024


def _task_summary(state: AppState, ws: Workspace) -> dict[str, Any] | None:
    task = ws.read_task()
    if not isinstance(task, dict):
        return None
    progress = effective_progress(state, ws)
    return {
        "task_id": ws.task_id,
        "filename": task.get("filename", ""),
        "duration_ms": task.get("duration_ms"),
        "status": task.get("status", "queued"),
        "stage": progress.get("stage"),
        "overall_percent": progress.get("overall_percent", 0.0),
        "message": progress.get("message", ""),
        "error": progress.get("error"),
        "options": dict(task.get("options") or {}),
        "created_at": task.get("created_at", 0.0),
        "updated_at": task.get("updated_at", 0.0),
    }


def _task_detail(state: AppState, ws: Workspace) -> dict[str, Any]:
    summary = _task_summary(state, ws) or {
        "task_id": ws.task_id, "filename": "", "status": "queued",
        "created_at": 0.0, "updated_at": 0.0,
    }
    ops = []
    for op in ws.list_operations():
        ops.append(
            {
                "op_id": op.get("op_id"),
                "segment_id": op.get("segment_id"),
                "kind": op.get("kind"),
                "status": op.get("status"),
                "stage": op.get("stage"),
                "progress": op.get("progress"),
                "error": op.get("error"),
            }
        )
    # keep only active/last 20 operations
    ops = ops[-20:]
    return {
        "task_id": summary["task_id"],
        "filename": summary["filename"],
        "duration_ms": summary.get("duration_ms"),
        "status": summary["status"],
        "stage": summary.get("stage"),
        "overall_percent": summary.get("overall_percent", 0.0),
        "message": summary.get("message", ""),
        "error": summary.get("error"),
        "options": summary.get("options") or {},
        "created_at": summary.get("created_at", 0.0),
        "updated_at": summary.get("updated_at", 0.0),
        "operations": ops,
    }


@router.post("/tasks", status_code=201)
async def upload_task(
    request: Request,
    file: UploadFile = File(...),
    enhance: str | None = Form(default=None),
    enhance_model: str | None = Form(default=None),
    pre_enhance: str | None = Form(default=None),
    pre_sr: str | None = Form(default=None),
    pre_loudness: str | None = Form(default=None),
    post_enhance: str | None = Form(default=None),
    post_sr: str | None = Form(default=None),
    post_loudness: str | None = Form(default=None),
    asr_engine: str | None = Form(default=None),
) -> dict[str, Any]:
    state = get_state(request)
    cfg = state.cfg
    profile = cfg.profile()
    # task-level options (docs/design/06 §1)
    try:
        options = parse_upload_options(
            profile, enhance_raw=enhance, asr_engine_raw=asr_engine,
            enhance_model_raw=enhance_model if enhance_model is not None else (
                profile["enhance"].get("model") or DEFAULT_ENHANCE_MODEL
            ),
            processing={
                "pre_enhance": pre_enhance, "pre_sr": pre_sr, "pre_loudness": pre_loudness,
                "post_enhance": post_enhance, "post_sr": post_sr, "post_loudness": post_loudness,
            },
        )
    except InvalidOption as exc:
        raise api_error(400, "invalid_option", str(exc)) from exc
    if options["asr_engine"] == "moss":
        ok, reason = moss_available(cfg)
        if not ok:
            raise api_error(400, "moss_unavailable", reason)
    # disk space check
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.upload_tmp_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(cfg.data_dir)).free
    if free < cfg.disk_min_free_bytes:
        raise api_error(507, "insufficient_disk", "insufficient disk space for upload")
    tmp_path = cfg.upload_tmp_dir / f"upload_{uuid.uuid4().hex}.part"
    total = 0
    try:
        with open(tmp_path, "wb") as out:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > cfg.upload_max_bytes:
                    raise api_error(413, "payload_too_large", "file exceeds max_upload_mb")
                out.write(chunk)
        if total == 0:
            raise api_error(400, "empty_file", "uploaded file is empty")
        filename = sanitize_upload_filename(file.filename)
        task_id = state.manager.new_task_id()
        ws = state.manager.create(task_id)
        dst = ws.original_dir / filename
        if not str(dst.resolve()).startswith(str(ws.original_dir.resolve())):
            raise api_error(400, "invalid_path", "invalid filename")
        shutil.move(str(tmp_path), str(dst))
        now = time.time()
        task = {
            "task_id": task_id,
            "filename": filename,
            "source_path": f"original/{filename}",
            "status": "queued",
            "duration_ms": None,
            "options": options,
            "created_at": now,
            "updated_at": now,
            "events": [{"time": now, "stage": "upload", "event": "uploaded", "detail": filename}],
        }
        ws.save_task(task, touch=False)
        try:
            state.queue.enqueue_main(task_id)
        except Exception as exc:  # queue.Full
            task["status"] = "failed"
            task["events"].append({"time": time.time(), "stage": "queue", "event": "failed", "detail": "queue full"})
            ws.save_task(task)
            raise api_error(503, "queue_full", "task queue is full") from exc
        return {"task_id": task_id, "status": "queued", "filename": filename}
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@router.get("/tasks")
def list_tasks(request: Request) -> list[dict[str, Any]]:
    state = get_state(request)
    items: list[dict[str, Any]] = []
    for task_id in state.manager.list_task_ids():
        try:
            ws = state.manager.get(task_id)
        except WorkspaceError:
            continue
        summary = _task_summary(state, ws)
        if summary:
            items.append(summary)
    items.sort(key=lambda t: t.get("created_at", 0.0), reverse=True)
    return items


@router.get("/tasks/{task_id}")
def get_task(request: Request, task_id: str) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    return _task_detail(state, ws)


@router.delete("/tasks/{task_id}", status_code=204)
def delete_task(request: Request, task_id: str) -> None:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    from backend.services.progress import clear_memory_progress

    with state.manager.lock_for(task_id):
        task = ws.read_task() or {}
        status = task.get("status")
        if status in {"queued", "running"}:
            raise api_error(409, "task_active", "cannot delete a queued or running task")
        # refuse when an operation is active (checked under lock to avoid TOCTOU)
        for op in ws.list_operations():
            if op.get("status") in {"queued", "running"}:
                raise api_error(409, "task_active", "cannot delete a task with running operations")
        try:
            state.manager.delete(task_id)
        except WorkspaceError as exc:
            raise api_error(exc.status_code, exc.code, exc.message) from exc
        clear_memory_progress(task_id)
    return None


@router.post("/tasks/{task_id}/retry", status_code=202)
def retry_task(request: Request, task_id: str) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    from backend.services.progress import set_memory_progress

    with state.manager.lock_for(task_id):
        task = ws.read_task() or {}
        if task.get("status") not in {"failed", "interrupted", "cancelled"}:
            raise api_error(409, "invalid_state", f"task status {task.get('status')!r} is not retryable")
        # enqueue FIRST so a full queue leaves the task untouched (still retryable).
        try:
            state.queue.enqueue_main(task_id)
        except Exception as exc:  # queue.Full
            raise api_error(503, "queue_full", "task queue is full") from exc
        now = time.time()
        task["status"] = "queued"
        task["updated_at"] = now
        ws.save_task(task, touch=False)
        ws.append_task_event("task", "retry", "requeued by user")
        progress = ws.read_progress() or {}
        progress.update(
            {
                "status": "queued",
                "stage": None,
                "stage_index": 0,
                "stage_progress": 0.0,
                "overall_percent": 0.0,
                "message": "已重新排队",
                "error": None,
                "updated_at": now,
            }
        )
        write_json_atomic(ws.progress_path, progress)
        set_memory_progress(task_id, progress)
    return {"task_id": task_id, "status": "queued"}


@router.post("/tasks/{task_id}/cancel")
def cancel_task(request: Request, task_id: str) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    try:
        cancelled = state.queue.cancel_main(ws)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.exception("could not stop task %s", task_id)
        raise api_error(503, "stop_failed", "未能结束任务，请重试") from exc
    if not cancelled:
        raise api_error(409, "invalid_state", "任务已结束")
    return {"task_id": task_id, "status": "cancelled"}


@router.get("/tasks/{task_id}/result")
def get_result(
    request: Request,
    task_id: str,
    include_audio_urls: bool = Query(default=True),
) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    result = ws.read_result()
    if not isinstance(result, dict):
        task = ws.read_task() or {}
        if task.get("status") in {"failed", "interrupted", "cancelled"}:
            raise api_error(404, "result_unavailable", "result not available for stopped task")
        raise api_error(404, "result_not_ready", "result is not ready yet")
    if include_audio_urls:
        for seg in result.get("segments") or []:
            rev = seg.get("file_rev") or 0
            seg["audio_url"] = (
                f"/api/tasks/{task_id}/segments/{seg.get('segment_id')}/audio?v={rev}"
            )
    return result


@router.post("/tasks/{task_id}/export", status_code=201)
def create_export(request: Request, task_id: str) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    with state.manager.lock_for(task_id):
        result = ws.read_result()
        if not isinstance(result, dict):
            raise api_error(404, "result_not_ready", "result is not ready yet")
        meta = export_task(ws, result)
    return meta


@router.post("/tasks/{task_id}/export-review", status_code=201)
def create_review_export(request: Request, task_id: str, body: dict[str, Any]) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    speaker, ids = body.get("speaker"), body.get("segment_ids")
    if not isinstance(speaker, str) or not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise api_error(400, "invalid_export", "请填写说话人并选择片段")
    with state.manager.lock_for(task_id):
        result = ws.read_result()
        if not isinstance(result, dict):
            raise api_error(404, "result_not_ready", "result is not ready yet")
        try:
            return export_review(ws, result, speaker, ids)
        except WorkspaceError as exc:
            raise api_error(exc.status_code, exc.code, exc.message) from exc
        except ValueError as exc:
            raise api_error(400, "invalid_export", str(exc)) from exc


@router.get("/tasks/{task_id}/exports/{filename}")
def download_export(request: Request, task_id: str, filename: str):
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    validate_export_filename_or_400(filename)
    path = ws.exports_dir / filename
    if not path.is_file():
        raise api_error(404, "not_found", "export file not found")
    media = "application/zip" if path.suffix == ".zip" else "application/json"
    return FileResponse(path, media_type=media, filename=filename)


@router.get("/config")
def get_public_config(request: Request) -> dict[str, Any]:
    state = get_state(request)
    data = state.cfg.public_config()
    data["processing_options"] = True
    data["segment_reprocess_options"] = True
    data["segment_enhancement"] = {
        "models": list(ENHANCE_MODEL_SAMPLE_RATES),
        "defaults": segment_enhance_defaults(),
    }
    ok, reason = moss_available(state.cfg)
    data["moss"] = {
        "available": ok,
        "unavailable_reason": None if ok else reason,
        "chunk_ms": int(state.cfg.moss.get("chunk_ms", 300000)),
        "overlap_ms": int(state.cfg.moss.get("overlap_ms", 10000)),
    }
    return data


# ---------------- helpers ----------------


def validate_task_id_or_400(task_id: str) -> None:
    try:
        validate_task_id(task_id)
    except WorkspaceError as exc:
        raise api_error(exc.status_code, exc.code, exc.message) from exc


def validate_speaker_id_raw(value: Any) -> str:
    try:
        return validate_speaker_id(value, allow_none=False)  # type: ignore[return-value]
    except WorkspaceError as exc:
        raise api_error(exc.status_code, exc.code, exc.message) from exc


def validate_export_filename_or_400(filename: str) -> None:
    try:
        validate_export_filename(filename)
    except WorkspaceError as exc:
        raise api_error(exc.status_code, exc.code, exc.message) from exc
