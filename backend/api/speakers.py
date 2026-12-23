"""Speaker routes: list/create/rename speakers."""
from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Request

from backend.api.deps import api_error, get_state, get_workspace
from backend.api.tasks import validate_speaker_id_raw, validate_task_id_or_400
from backend.pipeline.timeline import active_timeline_operation
from backend.services.speakers import default_display_name, ensure_speaker

router = APIRouter(prefix="/api")


@router.get("/tasks/{task_id}/speakers")
def list_speakers(request: Request, task_id: str) -> list[dict[str, Any]]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    result = ws.read_result()
    if not isinstance(result, dict):
        return []
    return list(result.get("speakers") or [])


@router.post("/tasks/{task_id}/speakers", status_code=201)
def create_speaker(request: Request, task_id: str, body: dict[str, Any]) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    speaker_id = validate_speaker_id_raw(body.get("speaker_id"))
    display_name = body.get("display_name")
    with state.manager.lock_for(task_id):
        if active_timeline_operation(ws.list_operations()):
            raise api_error(409, "task_active", "请等待批量操作完成。")
        result = ws.read_result()
        if not isinstance(result, dict):
            raise api_error(404, "result_not_ready", "result is not ready yet")
        existing = any(
            s.get("speaker_id") == speaker_id for s in result.get("speakers") or []
        )
        spk = ensure_speaker(result, speaker_id)
        if display_name:
            spk["display_name"] = str(display_name)
        elif not existing:
            spk["display_name"] = default_display_name(speaker_id)
        result["updated_at"] = time.time()
        ws.save_result(result)
        return spk


@router.patch("/tasks/{task_id}/speakers/{speaker_id}")
def patch_speaker(request: Request, task_id: str, speaker_id: str, body: dict[str, Any]) -> dict[str, Any]:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    speaker_id = validate_speaker_id_raw(speaker_id)
    with state.manager.lock_for(task_id):
        if active_timeline_operation(ws.list_operations()):
            raise api_error(409, "task_active", "请等待批量操作完成。")
        result = ws.read_result()
        if not isinstance(result, dict):
            raise api_error(404, "result_not_ready", "result is not ready yet")
        for spk in result.get("speakers") or []:
            if spk.get("speaker_id") == speaker_id:
                if "display_name" in body and body["display_name"] is not None:
                    spk["display_name"] = str(body["display_name"])
                result["updated_at"] = time.time()
                ws.save_result(result)
                return spk
    raise api_error(404, "not_found", "speaker not found")
