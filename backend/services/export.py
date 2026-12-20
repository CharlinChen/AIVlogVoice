"""Exports JSON snapshot per docs/design/04 §3."""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from backend.services.workspace import Workspace, write_json_atomic


def _iso_local(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def build_export_payload(result: dict[str, Any], *, exported_at: float | None = None) -> dict[str, Any]:
    """Build the external export JSON contract from a result.json dict."""
    ts = exported_at if exported_at is not None else time.time()
    speakers_by_id = {s.get("speaker_id"): s for s in result.get("speakers") or []}
    segments_out: list[dict[str, Any]] = []
    for seg in sorted(result.get("segments") or [], key=lambda s: (s.get("start_ms", 0), s.get("end_ms", 0))):
        sid = seg.get("speaker_id")
        spk = speakers_by_id.get(sid) if sid is not None else None
        audio_file = seg.get("audio_file") or ""
        segments_out.append(
            {
                "segment_id": seg.get("segment_id"),
                "start_ms": seg.get("start_ms"),
                "end_ms": seg.get("end_ms"),
                "speaker_id": sid,
                "speaker_display_name": spk.get("display_name") if spk else None,
                "text": seg.get("text", ""),
                "kind": seg.get("kind", "speech"),
                "audio_file": audio_file.rsplit("/", 1)[-1],
            }
        )
    speakers_out = [
        {"speaker_id": s.get("speaker_id"), "display_name": s.get("display_name")}
        for s in result.get("speakers") or []
    ]
    return {
        "schema_version": 1,
        "task_id": result.get("task_id"),
        "source_file": (result.get("source_file") or "").rsplit("/", 1)[-1],
        "audio_duration_ms": result.get("audio_duration_ms"),
        "exported_at": _iso_local(ts),
        "speakers": speakers_out,
        "segments": segments_out,
    }


def export_task(ws: Workspace, result: dict[str, Any]) -> dict[str, Any]:
    """Write exports/export_<ts>.json atomically and return metadata."""
    now = time.time()
    filename = f"export_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}.json"
    payload = build_export_payload(result, exported_at=now)
    ws.exports_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(ws.exports_dir / filename, payload)
    return {
        "filename": filename,
        "download_url": f"/api/tasks/{ws.task_id}/exports/{filename}",
        "segment_count": len(payload["segments"]),
        "exported_at": payload["exported_at"],
    }
