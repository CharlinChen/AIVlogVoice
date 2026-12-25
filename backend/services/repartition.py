"""Manual timeline edits. No model inference or automatic transcription."""
from __future__ import annotations

import logging
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, get_args

from backend.config import Config
from backend.models.schemas import Review
from backend.pipeline import ffmpeg_utils
from backend.pipeline.splitter import audio_rel_path
from backend.services.speakers import recompute_speaker_counts
from backend.services.workspace import Workspace, WorkspaceError, validate_speaker_id

logger = logging.getLogger(__name__)
Block = dict[str, Any]


def neighborhood(result: Block, target: Block) -> tuple[int, list[Block]]:
    segments = result["segments"]
    index = segments.index(target)
    first = max(0, index - 1)
    return first, segments[first:index + 2]


def repartition(cfg: Config, ws: Workspace, result: Block, target: Block, body: Block) -> list[Block]:
    """Under the task lock, replace only changed blocks in the fixed window."""
    first, old = neighborhood(result, target)
    snapshot, blocks = body.get("before"), body.get("blocks")
    keys = ("segment_id", "start_ms", "end_ms", "speaker_id", "text", "file_rev", "review", "updated_at")
    if (not isinstance(snapshot, list) or len(snapshot) != len(old)
            or any(not isinstance(a, dict) or any(a.get(k) != b.get(k) for k in keys)
                   for a, b in zip(snapshot, old))):
        raise WorkspaceError("片段已变化，请刷新时间轴后再调整", 409, "stale_timeline")
    if not isinstance(blocks, list) or not blocks:
        raise WorkspaceError("至少保留一块")
    cursor = old[0]["start_ms"]
    for item in blocks:
        if (not isinstance(item, dict) or type(item.get("start_ms")) is not int
                or item["start_ms"] != cursor or type(item.get("end_ms")) is not int
                or item["end_ms"] <= cursor or not isinstance(item.get("text"), str)
                or "speaker_id" not in item):
            raise WorkspaceError("分块必须连续且包含文本和说话人")
        validate_speaker_id(item["speaker_id"])
        if "review" in item and item["review"] not in get_args(Review):
            raise WorkspaceError("无效的问题分类")
        cursor = item["end_ms"]
    if cursor != old[-1]["end_ms"]:
        raise WorkspaceError("不能改变时间轴两端的范围")

    existing = {(s["start_ms"], s["end_ms"]): s for s in old}
    now = time.time()
    revised: list[Block] = []
    created: list[Path] = []
    try:
        with tempfile.TemporaryDirectory(dir=ws.work_dir) as temp:
            wav = Path(temp) / "clip.wav"
            mp3 = Path(temp) / "clip.mp3"
            for item in blocks:
                a, b = item["start_ms"], item["end_ms"]
                text, speaker = item["text"], item["speaker_id"]
                same = existing.get((a, b))
                # A copied block may carry its old review. Only keep an explicit choice after recutting.
                if same:
                    review = item.get("review", same.get("review", "pending"))
                elif item.get("review_override") is True:
                    review = item.get("review", "needs_review")
                else:
                    review = "needs_review"
                if same and same.get("text", "") == text and same.get("speaker_id") == speaker:
                    if review != same.get("review", "pending"):
                        same = {**same, "review": review, "updated_at": now}
                    revised.append(same)
                    continue
                if same and same.get("speaker_id") == speaker:
                    block = dict(same)
                else:
                    sid = same["segment_id"] if same else "seg_" + uuid.uuid4().hex[:12]
                    rel = audio_rel_path(speaker, sid)
                    dest = ws.resolve(rel)
                    if same:
                        shutil.copyfile(ws.resolve_existing(same["audio_file"]), mp3)
                    else:
                        src = ws.resolve_existing(result["source_file"])
                        ffmpeg_utils.cut_wav(cfg, src, wav, start_ms=a, end_ms=b)
                        ffmpeg_utils.encode_mp3(cfg, wav, mp3)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    mp3.rename(dest)
                    created.append(dest)
                    block = dict(same) if same else {
                        "start_ms": a, "end_ms": b, "confidence": None, "gain_db": 0.0,
                        "measured_lufs": None, "reprocessed": False,
                    }
                    block.update(segment_id=sid, audio_file=rel, file_rev=int(now * 1000))
                kind = "speech" if text.strip() else ("low_confidence" if speaker else "non_speech")
                block.update(speaker_id=speaker, text=text, kind=kind, review=review,
                             edited=True, edited_at=now, updated_at=now)
                revised.append(block)
        result["segments"][first:first + len(old)] = revised
        result["updated_at"] = now
        recompute_speaker_counts(result)
        ws.save_result(result)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise

    retained = {s["audio_file"] for s in result["segments"]}
    for s in old:
        if s["audio_file"] not in retained:
            try:
                ws.resolve(s["audio_file"]).unlink(missing_ok=True)
            except (OSError, WorkspaceError):
                logger.warning("Unable to remove superseded file %s", s["audio_file"])
    return revised
