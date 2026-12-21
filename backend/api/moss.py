"""MOSS vLLM service routes: status + manual stop (docs/design/06 §3)."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from backend.api.deps import api_error, get_state
from backend.services.vllm_server import get_vllm_manager, moss_available

router = APIRouter(prefix="/api/moss")


@router.get("/status")
def get_moss_status(request: Request) -> dict[str, Any]:
    state = get_state(request)
    mgr = get_vllm_manager(state.cfg)
    status = mgr.status()
    ok, reason = moss_available(state.cfg)
    return {
        **status,
        "available": ok,
        "unavailable_reason": None if ok else reason,
        "busy": mgr.is_busy(),
        "fake_models": bool(state.cfg.fake_models),
    }


@router.post("/stop", status_code=202)
def stop_moss_service(request: Request) -> dict[str, Any]:
    state = get_state(request)
    mgr = get_vllm_manager(state.cfg)
    if mgr.is_busy():
        raise api_error(409, "moss_busy", "有 MOSS 任务正在运行，无法停止 vLLM 服务")
    status = mgr.request_stop()
    return {"state": status.get("state", "stopping"), "base_url": status.get("base_url")}
