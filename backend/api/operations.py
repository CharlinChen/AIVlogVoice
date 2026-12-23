"""Operation status route: GET /api/operations/{op_id}."""
from __future__ import annotations

from fastapi import APIRouter, Request

from backend.api.deps import api_error, get_state
from backend.services.workspace import OP_ID_RE

router = APIRouter(prefix="/api")


@router.get("/operations/{op_id}")
def get_operation(request: Request, op_id: str) -> dict:
    state = get_state(request)
    if not OP_ID_RE.match(op_id or ""):
        raise api_error(400, "invalid_op_id", "invalid op_id")
    for task_id in state.manager.list_task_ids():
        try:
            ws = state.manager.get(task_id)
        except Exception:  # noqa: BLE001
            continue
        op = ws.read_operation(op_id)
        if op:
            return {
                "op_id": op.get("op_id"),
                "task_id": op.get("task_id"),
                "segment_id": op.get("segment_id"),
                "kind": op.get("kind"),
                "status": op.get("status"),
                "stage": op.get("stage"),
                "progress": op.get("progress", 0.0),
                "message": op.get("message"),
                "start_ms": op.get("start_ms"),
                "end_ms": op.get("end_ms"),
                "error": op.get("error"),
                "result": op.get("result"),
                "created_at": op.get("created_at"),
                "updated_at": op.get("updated_at"),
            }
    raise api_error(404, "not_found", "operation not found")
