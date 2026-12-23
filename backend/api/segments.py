"""Segment routes: audio playback (Range), single segment, PATCH edit, reprocess request."""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from backend.api.deps import api_error, get_state, get_workspace
from backend.api.tasks import validate_task_id_or_400
from backend.pipeline import ffmpeg_utils
from backend.pipeline.options import InvalidOption, parse_upload_options, resolve_task_options
from backend.pipeline.reprocess import TAIL_STEP_MS, parse_segment_enhance, validate_reprocess_bounds, validate_tail_extension
from backend.services.speakers import apply_segment_edit
from backend.services.vllm_server import moss_available
from backend.services.workspace import (
    WorkspaceError,
    validate_result,
    validate_segment_id,
    validate_speaker_id,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/tasks/{task_id}/segments")


def _validate_seg(segment_id: str) -> str:
    try:
        return validate_segment_id(segment_id)
    except WorkspaceError as exc:
        raise api_error(exc.status_code, exc.code, exc.message) from exc


def _find_segment(result: dict[str, Any], segment_id: str) -> dict[str, Any]:
    for seg in result.get("segments") or []:
        if seg.get("segment_id") == segment_id:
            return seg
    raise api_error(404, "not_found", "segment not found")


def _has_active_reprocess(ws, task_id: str, segment_id: str) -> bool:
    for op in ws.list_operations():
        if op.get("segment_id") == segment_id and op.get("status") in {"queued", "running"}:
            return True
    return False


@router.get("/{segment_id}")
def get_segment(request: Request, task_id: str, segment_id: str) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    _validate_seg(segment_id)
    ws = get_workspace(state, task_id)
    result = ws.read_result()
    if not isinstance(result, dict):
        raise api_error(404, "result_not_ready", "result is not ready yet")
    seg = dict(_find_segment(result, segment_id))
    seg["audio_url"] = f"/api/tasks/{task_id}/segments/{segment_id}/audio?v={seg.get('file_rev', 0)}"
    seg["speakers"] = result.get("speakers") or []
    return seg


@router.get("/{segment_id}/audio")
def get_segment_audio(request: Request, task_id: str, segment_id: str):
    """Serve a segment MP3; Starlette FileResponse handles Range requests."""
    state = get_state(request)
    validate_task_id_or_400(task_id)
    _validate_seg(segment_id)
    ws = get_workspace(state, task_id)
    result = ws.read_result()
    if not isinstance(result, dict):
        raise api_error(404, "result_not_ready", "result is not ready yet")
    seg = _find_segment(result, segment_id)
    audio_rel = seg.get("audio_file")
    if not audio_rel:
        raise api_error(404, "not_found", "audio file missing")
    try:
        path = ws.resolve(audio_rel)
    except WorkspaceError as exc:
        raise api_error(exc.status_code, exc.code, exc.message) from exc
    if not path.is_file():
        raise api_error(404, "not_found", "audio file missing")
    return FileResponse(path, media_type="audio/mpeg")


@router.get("/{segment_id}/original-audio")
def get_segment_original_audio(request: Request, task_id: str, segment_id: str):
    """Cut the saved segment bounds from the uploaded recording for A/B playback."""
    state = get_state(request)
    validate_task_id_or_400(task_id)
    _validate_seg(segment_id)
    ws = get_workspace(state, task_id)
    result = ws.read_result()
    if not isinstance(result, dict):
        raise api_error(404, "result_not_ready", "result is not ready yet")
    seg = _find_segment(result, segment_id)
    start_ms, end_ms = seg["start_ms"], seg["end_ms"]
    try:
        source_rel = result.get("source_file") or (ws.read_task() or {}).get("source_path")
        if not source_rel:
            raise api_error(404, "not_found", "找不到原始录音。")
        source = ws.resolve_existing(source_rel)
        preview_dir = ws.resolve("work/original-preview")
    except WorkspaceError as exc:
        raise api_error(exc.status_code, exc.code, exc.message) from exc
    preview = preview_dir / f"{segment_id}_{start_ms}_{end_ms}.wav"
    if not preview.is_file():
        preview_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cut-", dir=preview_dir) as tmp:
            staged = Path(tmp) / "original.wav"
            try:
                ffmpeg_utils.cut_wav(state.cfg, source, staged, start_ms=start_ms, end_ms=end_ms, channels=None)
            except ffmpeg_utils.FfmpegError as exc:
                logger.warning("original preview failed for %s/%s: %s", task_id, segment_id, exc)
                raise api_error(500, "original_preview_failed", "无法截取原始录音。") from exc
            with state.manager.lock_for(task_id):
                if not preview.is_file():
                    staged.replace(preview)
    return FileResponse(preview, media_type="audio/wav")


@router.patch("/{segment_id}")
def patch_segment(request: Request, task_id: str, segment_id: str, body: dict[str, Any]) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    _validate_seg(segment_id)
    ws = get_workspace(state, task_id)
    if "text" in body and body["text"] is not None and not isinstance(body["text"], str):
        raise api_error(400, "invalid_text", "text must be a string")
    if "speaker_id" in body:
        try:
            validate_speaker_id(body["speaker_id"], allow_none=True)
        except WorkspaceError as exc:
            raise api_error(exc.status_code, exc.code, exc.message) from exc
    with state.manager.lock_for(task_id):
        if _has_active_reprocess(ws, task_id, segment_id):
            raise api_error(409, "segment_locked", "该片段正在重新处理，请稍后再试")
        result = ws.read_result()
        if not isinstance(result, dict):
            raise api_error(404, "result_not_ready", "result is not ready yet")
        _find_segment(result, segment_id)
        edit_kwargs: dict[str, Any] = {}
        if "text" in body and body["text"] is not None:
            edit_kwargs["text"] = str(body["text"])
        if "speaker_id" in body:
            edit_kwargs["speaker_id"] = validate_speaker_id(body["speaker_id"], allow_none=True)
        seg, summary = apply_segment_edit(ws, result, segment_id, **edit_kwargs)
        if summary["changed"]:
            issues = validate_result(result, ws)
            if issues:
                logger.warning("result validation warnings after PATCH %s/%s: %s", task_id, segment_id, issues)
                ws.append_task_event("edit", "validation_warning", "; ".join(issues[:5]))
            ws.save_result(result)
        out = dict(seg)
        out["audio_url"] = f"/api/tasks/{task_id}/segments/{segment_id}/audio?v={seg.get('file_rev', 0)}"
        out["speakers"] = result.get("speakers") or []
        return out


@router.post("/{segment_id}/reprocess", status_code=202)
def reprocess_segment(request: Request, task_id: str, segment_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    _validate_seg(segment_id)
    ws = get_workspace(state, task_id)
    body = body or {}
    with state.manager.lock_for(task_id):
        result = ws.read_result()
        if not isinstance(result, dict):
            raise api_error(404, "result_not_ready", "result is not ready yet")
        seg = _find_segment(result, segment_id)
        if _has_active_reprocess(ws, task_id, segment_id):
            raise api_error(409, "segment_locked", "该片段正在重新处理，请稍后再试")
        start_ms = body.get("start_ms", seg["start_ms"])
        end_ms = body.get("end_ms", seg["end_ms"])
        if not isinstance(start_ms, int) or isinstance(start_ms, bool) or not isinstance(end_ms, int) or isinstance(end_ms, bool):
            raise api_error(400, "invalid_bounds", "start_ms/end_ms must be integers")
        try:
            validate_reprocess_bounds(
                seg, start_ms, end_ms, int(result.get("audio_duration_ms") or 0), state.cfg
            )
        except WorkspaceError as exc:
            raise api_error(exc.status_code, exc.code, exc.message) from exc
        extension = body.get("tail_extension_ms", 0)
        if type(extension) is not int or extension < 0 or extension % TAIL_STEP_MS:
            raise api_error(400, "invalid_tail_extension", "尾部扩展须为 100 ms 的整数倍。")
        if extension:
            try:
                validate_tail_extension(result, seg, start_ms, end_ms, extension)
            except WorkspaceError as exc:
                raise api_error(exc.status_code, exc.code, exc.message) from exc
        options = None
        if "options" in body:
            raw = body["options"]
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
            try:
                options = parse_upload_options(
                    profile, asr_engine_raw=requested["asr_engine"], processing=requested,
                )
                if "enhancement" in raw:
                    options["enhancement"] = parse_segment_enhance(raw["enhancement"])
            except InvalidOption as exc:
                raise api_error(400, "invalid_option", str(exc)) from exc
            if options["asr_engine"] == "moss":
                ok, reason = moss_available(state.cfg)
                if not ok:
                    raise api_error(400, "moss_unavailable", reason)
        now = time.time()
        op_id = f"op_{int(now)}_{time.strftime('%H%M%S', time.localtime(now))[-6:]}_{__import__('uuid').uuid4().hex[:6]}"
        op = {
            "op_id": op_id,
            "task_id": task_id,
            "segment_id": segment_id,
            "kind": "segment_reprocess",
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "error": None,
            "result": None,
            "created_at": now,
            "updated_at": now,
        }
        if options is not None:
            op["options"] = options
        if extension:
            op["tail_extension_ms"] = extension
        ws.save_operation(op)
        try:
            state.queue.enqueue_reprocess(
                task_id, {**op, "original_bounds": (seg["start_ms"], seg["end_ms"])},
            )
        except Exception as exc:  # queue.Full
            op["status"] = "failed"
            op["error"] = {"stage": "queue", "message": "queue full", "time": time.time()}
            ws.save_operation(op)
            raise api_error(503, "queue_full", "task queue is full") from exc
    return {"op_id": op_id, "status": "queued"}
