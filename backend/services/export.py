"""Exports JSON snapshot per docs/design/04 §3."""
from __future__ import annotations

import re
import time
import uuid
import zipfile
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


def _timestamp(ms: int) -> str:
    hours, rest = divmod(ms // 1000, 3600)
    return f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"


def export_review(ws: Workspace, result: dict[str, Any], speaker: str, ids: list[str]) -> dict[str, Any]:
    speaker = speaker.strip()
    if not speaker or len(speaker) > 80 or re.search(r'[\\/:*?"<>|\x00-\x1f]', speaker):
        raise ValueError("请输入有效的文件名前缀，不能包含路径或特殊符号")
    selected = set(ids)
    segments = sorted(
        (s for s in result["segments"] if s["segment_id"] in selected and s.get("review") == "passed"),
        key=lambda s: s["start_ms"],
    )
    if not segments or len(segments) != len(selected):
        raise ValueError("请选择已通过的片段，分类有变动时请刷新页面")
    ws.exports_dir.mkdir(parents=True, exist_ok=True)
    path = ws.exports_dir / f"review_{uuid.uuid4().hex}.zip"
    tmp = path.with_suffix(".tmp")
    try:
        lines = []
        with zipfile.ZipFile(tmp, "x") as archive:
            for index, seg in enumerate(segments, 1):
                name = f"{speaker}_{index:03d}.mp3"
                source = ws.resolve_existing(seg["audio_file"])
                if not source.is_file() or source.suffix.lower() != ".mp3":
                    raise ValueError(f"片段 {seg['segment_id']} 缺少 MP3 文件")
                archive.write(source, name)
                text = re.sub(r"[\r\n\t]+", " ", seg.get("text") or "")
                bounds = f"{_timestamp(seg['start_ms'])} - {_timestamp(seg['end_ms'])}"
                lines.append(f"{bounds}\t{text}\t{name}\n")
            archive.writestr("transcript.txt", "".join(lines))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return {
        "filename": path.name,
        "download_url": f"/api/tasks/{ws.task_id}/exports/{path.name}",
        "segment_count": len(segments),
        "exported_at": _iso_local(time.time()),
    }
