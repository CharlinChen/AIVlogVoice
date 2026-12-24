"""Start timeline jobs and apply reviewed speaker changes."""
from __future__ import annotations

import queue
import time
import uuid
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from backend.api.deps import api_error, get_state, get_workspace, parse_reprocess_options
from backend.api.tasks import validate_task_id_or_400
from backend.pipeline.options import InvalidOption, parse_bool_option, resolve_task_options
from backend.pipeline.reprocess import parse_segment_enhance
from backend.pipeline.splitter import audio_rel_path
from backend.pipeline.timeline import (
    DEFAULT_SHORT_GAP_MS, MAX_SHORT_GAP_MS, OPTIMIZE, POSTPROCESS, RECLUSTER,
    RECLUSTER_AUDIO_SOURCE, RECLUSTER_REVIEW_VERSION, speaker_segments,
)
from backend.processor.worker import JobKind, commit_rendered_result
from backend.services.speakers import recompute_speaker_counts
from backend.services.workspace import OP_ID_RE

router = APIRouter(prefix="/api/tasks/{task_id}/timeline")


class SpeakerSelection(BaseModel):
    segment_ids: list[str] = Field(default_factory=list)
    accept_all: bool = False


def _require_idle(ws) -> None:
    if (ws.read_task() or {}).get("status") != "done":
        raise api_error(409, "invalid_state", "任务完成后才能进行此操作。")
    if any(op.get("status") in {"queued", "running"} for op in ws.list_operations()):
        raise api_error(409, "task_active", "请等待当前处理完成。")


def _postprocess_options(state, ws, raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise api_error(400, "invalid_option", "后处理参数必须为对象。")
    profile = state.cfg.profile()
    task_options = resolve_task_options(ws.read_task(), profile)
    defaults = {
        "post_enhance": task_options["enhance"] and bool(profile["enhance"].get("enabled")),
        "post_sr": bool(profile["sr"].get("enabled", True)),
        "post_loudness": bool(state.cfg.loudness.get("enabled", True)),
    }
    try:
        options = {key: parse_bool_option(raw.get(key, task_options.get(key, default)), key)
                   for key, default in defaults.items()}
        if options["post_enhance"] and "enhancement" in raw:
            options["enhancement"] = parse_segment_enhance(raw["enhancement"])
    except InvalidOption as exc:
        raise api_error(400, "invalid_option", str(exc)) from exc
    return options


@router.post("/{kind}", status_code=202)
def start_timeline_job(
    request: Request, task_id: str, kind: Literal["speaker_recluster", "segment_optimize", "speaker_postprocess"],
    body: dict | None = None,
) -> dict:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    with state.manager.lock_for(task_id):
        _require_idle(ws)
        result = ws.read_result()
        if not isinstance(result, dict):
            raise api_error(404, "result_not_ready", "任务结果不可用。")
        op_id = f"op_{uuid.uuid4().hex}"
        op = {
            "op_id": op_id, "task_id": task_id, "kind": kind, "status": "queued",
            "stage": "queued", "progress": 0, "message": "等待处理", "created_at": time.time(),
        }
        if kind == OPTIMIZE:
            short_gap_ms = (body or {}).get("short_gap_ms", DEFAULT_SHORT_GAP_MS)
            if type(short_gap_ms) is not int or not 0 <= short_gap_ms <= MAX_SHORT_GAP_MS:
                raise api_error(400, "invalid_short_gap_ms", f"短空白阈值须为 0–{MAX_SHORT_GAP_MS} ms 的整数。")
            op["short_gap_ms"] = short_gap_ms
            op["options"] = parse_reprocess_options(state, ws, (body or {}).get("options", {}))
        if kind == POSTPROCESS:
            speaker_id = (body or {}).get("speaker_id")
            if ((speaker_id is not None and not isinstance(speaker_id, str))
                    or not speaker_segments(result["segments"], speaker_id)):
                raise api_error(400, "invalid_speaker", "没有可处理的说话人片段。")
            op["speaker_id"] = speaker_id
            op["options"] = _postprocess_options(state, ws, (body or {}).get("options", {}))
        ws.save_operation(op)
        try:
            state.queue.enqueue(JobKind.TIMELINE, task_id, {"op_id": op_id})
        except queue.Full as exc:
            op.update(status="failed", error={"stage": "queued", "message": "处理队列已满，请稍后再试。"})
            ws.save_operation(op)
            raise api_error(503, "queue_full", op["error"]["message"]) from exc
    return {"op_id": op_id, "status": "queued"}


@router.post("/speaker_recluster/{op_id}/apply")
def apply_speaker_changes(request: Request, task_id: str, op_id: str, selection: SpeakerSelection) -> dict:
    state = get_state(request)
    validate_task_id_or_400(task_id)
    ws = get_workspace(state, task_id)
    if not OP_ID_RE.fullmatch(op_id):
        raise api_error(400, "invalid_op_id", "无效的操作 ID。")
    with state.manager.lock_for(task_id):
        _require_idle(ws)
        op = ws.read_operation(op_id)
        if not op or op.get("kind") != RECLUSTER:
            raise api_error(404, "not_found", "找不到重聚类结果。")
        if op.get("status") != "done":
            raise api_error(409, "invalid_state", "重聚类还未完成。")
        review = op["result"]
        if (review.get("audio_source") != RECLUSTER_AUDIO_SOURCE
                or review.get("review_version") != RECLUSTER_REVIEW_VERSION):
            raise api_error(409, "stale_review", "说话人重聚类规则已更新，请重新计算。")
        changes = review["changes"]
        selected_ids = set(selection.segment_ids)
        accepted = set(review.get("accepted_ids") or [])
        if selection.accept_all:
            selected_ids = {change["segment_id"] for change in changes}
        elif selected_ids.difference(change["segment_id"] for change in changes):
            raise api_error(400, "invalid_selection", "所选片段不在变更列表中。")
        pending_ids = selected_ids - accepted
        selected = [c for c in changes if c["segment_id"] in pending_ids]
        if not selected:
            return {"accepted": 0, "result": review}
        original = ws.read_result()
        if not isinstance(original, dict):
            raise api_error(404, "result_not_ready", "任务结果不可用。")
        segments = [dict(segment) for segment in original["segments"]]
        speakers = original.get("speakers") or []
        updated = {**original, "segments": segments, "speakers": [dict(s) for s in speakers]}
        by_id = {segment["segment_id"]: segment for segment in segments}
        claimed_ids = (
            set(review.get("new_speaker_ids") or [])
            & {s["speaker_id"] for s in speakers}
        ) - {c["to_speaker_id"] for c in changes if c["segment_id"] in accepted}
        rendered = []
        now = time.time()
        for change in selected:
            segment_id = change["segment_id"]
            segment = by_id.get(segment_id)
            if (
                segment is None or segment["start_ms"] != change["start_ms"]
                or segment["end_ms"] != change["end_ms"]
                or segment.get("kind") == "non_speech"
            ):
                raise api_error(409, "stale_review", f"{segment_id} 已变化，请重新计算说话人。")
            speaker = change["to_speaker_id"]
            if segment.get("speaker_id") != speaker:
                if (
                    segment.get("speaker_id") != change["from_speaker_id"]
                    or segment.get("file_rev", 0) != change["file_rev"]
                ):
                    raise api_error(409, "stale_review", f"{segment_id} 已变化，请重新计算说话人。")
                # A newly allocated speaker ID may have been claimed since this preview was calculated.
                if speaker in claimed_ids:
                    raise api_error(409, "stale_review", "建议的新说话人 ID 已被使用，请重新计算。")
                old_audio = ws.resolve_existing(segment["audio_file"])
                segment.update(
                    speaker_id=speaker, audio_file=audio_rel_path(speaker, segment_id),
                    file_rev=max(int(now * 1000), int(segment.get("file_rev") or 0) + 1),
                    edited=True, edited_at=now, updated_at=now,
                )
                rendered.append((old_audio, segment))
        if rendered:
            recompute_speaker_counts(updated)
            updated["updated_at"] = now
            commit_rendered_result(ws, original, updated, rendered, verify_all_audio=False)
        review["accepted_ids"] = sorted(accepted | {c["segment_id"] for c in selected})
        ws.save_operation(op)
        return {"accepted": len(selected), "result": review}
