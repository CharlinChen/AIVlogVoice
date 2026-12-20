"""Speaker helpers shared by API, pipeline and worker layers."""
from __future__ import annotations

import logging
import os
import shutil
import time
from typing import Any

from backend.services.workspace import Workspace, WorkspaceError, validate_speaker_id

logger = logging.getLogger(__name__)


def default_display_name(speaker_id: str) -> str:
    if speaker_id.startswith("speaker_"):
        suffix = speaker_id[len("speaker_"):]
        if suffix.isdigit():
            return f"Speaker {int(suffix) + 1}"
    return speaker_id


def ensure_speaker(result: dict[str, Any], speaker_id: str) -> dict[str, Any]:
    speakers = result.setdefault("speakers", [])
    for spk in speakers:
        if spk.get("speaker_id") == speaker_id:
            return spk
    spk = {
        "speaker_id": speaker_id,
        "display_name": default_display_name(speaker_id),
        "folder": f"output/speakers/{speaker_id}",
        "segment_count": 0,
    }
    speakers.append(spk)
    return spk


def recompute_speaker_counts(result: dict[str, Any]) -> None:
    counts: dict[str, int] = {}
    for seg in result.get("segments") or []:
        sid = seg.get("speaker_id")
        if sid is not None:
            counts[sid] = counts.get(sid, 0) + 1
            ensure_speaker(result, sid)
    for spk in result.get("speakers") or []:
        spk["segment_count"] = counts.get(spk.get("speaker_id"), 0)
        spk["folder"] = f"output/speakers/{spk.get('speaker_id')}"


def move_audio_file(ws: Workspace, old_rel: str | None, new_rel: str, *, segment_id: str) -> None:
    """Move one segment's mp3 to a new location (copy + os.replace, then remove old)."""
    old_path = ws.resolve(old_rel) if old_rel else None
    new_path = ws.resolve(new_rel)
    new_path.parent.mkdir(parents=True, exist_ok=True)
    if old_path is not None and old_path.is_file():
        if old_path.resolve() == new_path.resolve():
            return
        tmp = new_path.with_name(new_path.stem + ".move.tmp" + new_path.suffix)
        shutil.copyfile(old_path, tmp)
        os.replace(tmp, new_path)
        try:
            old_path.unlink()
        except OSError:
            pass
        parent = old_path.parent
        if parent.name not in {"speakers", "non_speech"} and parent.is_dir():
            try:
                if not any(parent.iterdir()):
                    parent.rmdir()
            except OSError:
                pass
    elif not new_path.is_file():
        logger.warning("segment %s audio missing during move: %s", segment_id, old_rel)


def apply_segment_edit(
    ws: Workspace,
    result: dict[str, Any],
    segment_id: str,
    *,
    text: str | None = None,
    speaker_id: str | None | type(...) = ...,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply PATCH edit (text and/or speaker) to one segment in-place.

    The caller must hold the workspace lock and persist result.json afterwards.
    Returns (segment, summary).
    """
    from backend.pipeline import splitter

    seg = None
    for item in result.get("segments") or []:
        if item.get("segment_id") == segment_id:
            seg = item
            break
    if seg is None:
        raise WorkspaceError("segment not found", 404, "not_found")
    now = time.time()
    changed = False
    if text is not None:
        new_text = str(text)
        if new_text != seg.get("text", ""):
            seg["text"] = new_text
            if new_text.strip():
                if seg.get("kind") == "non_speech":
                    seg["kind"] = "speech"
            elif seg.get("kind") == "speech":
                seg["kind"] = "low_confidence"
            seg["edited"] = True
            changed = True
    if speaker_id is not ...:
        new_sid = validate_speaker_id(speaker_id, allow_none=True)
        if new_sid != seg.get("speaker_id"):
            new_rel = splitter.audio_rel_path(new_sid, segment_id)
            if new_rel != seg.get("audio_file"):
                move_audio_file(ws, seg.get("audio_file"), new_rel, segment_id=segment_id)
            seg["speaker_id"] = new_sid
            seg["audio_file"] = new_rel
            seg["file_rev"] = int(time.time() * 1000)
            seg["edited"] = True
            changed = True
            if new_sid is not None:
                ensure_speaker(result, new_sid)
    if changed:
        seg["updated_at"] = now
        seg["edited_at"] = now
        result["updated_at"] = now
        recompute_speaker_counts(result)
    return seg, {"changed": changed, "edited": bool(seg.get("edited"))}
