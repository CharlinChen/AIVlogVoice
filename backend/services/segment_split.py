"""Split the saved, processed audio without rerunning enhancement or recognition."""
from __future__ import annotations

import logging
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import soundfile as sf

from backend.config import Config
from backend.pipeline import ffmpeg_utils
from backend.pipeline.splitter import audio_rel_path
from backend.services.speakers import recompute_speaker_counts
from backend.services.workspace import Workspace

logger = logging.getLogger(__name__)


def split_segment(cfg: Config, ws: Workspace, result: dict[str, Any], seg: dict[str, Any],
                  offset_ms: int, text_index: int) -> list[dict[str, Any]]:
    """Caller holds the task lock. Publish both files before switching result.json."""
    source = ws.resolve_existing(seg["audio_file"])
    samples, rate = sf.read(source, dtype="float32")
    frame = round(offset_ms * rate / 1000)
    if not 0 < frame < len(samples):
        raise ValueError("切点不在实际音频范围内")
    cut = seg["start_ms"] + offset_ms
    text = seg.get("text") or ""
    now = time.time()
    children = []
    created = []
    parts = [
        (seg["start_ms"], cut, samples[:frame], text[:text_index]),
        (cut, seg["end_ms"], samples[frame:], text[text_index:]),
    ]
    try:
        with tempfile.TemporaryDirectory(dir=ws.work_dir) as folder:
            for start, end, audio, transcript in parts:
                sid = "seg_" + uuid.uuid4().hex[:12]
                rel = audio_rel_path(seg.get("speaker_id"), sid)
                dest = ws.resolve(rel)
                wav = Path(folder) / "part.wav"
                mp3 = Path(folder) / "part.mp3"
                sf.write(wav, audio, rate, subtype="FLOAT")
                ffmpeg_utils.encode_mp3(cfg, wav, mp3, sample_rate=rate)
                dest.parent.mkdir(parents=True, exist_ok=True)
                mp3.rename(dest)
                created.append(dest)
                children.append({
                    **seg, "segment_id": sid, "audio_file": rel, "file_rev": 1,
                    "start_ms": start, "end_ms": end, "text": transcript,
                    "review": "needs_review", "edited": True, "edited_at": now, "updated_at": now,
                    "confidence": None, "measured_lufs": None, "measured_peak_db": None,
                })
        segments = result["segments"]
        index = segments.index(seg)
        segments[index:index + 1] = children
        result["updated_at"] = now
        recompute_speaker_counts(result)
        ws.save_result(result)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    try:
        source.unlink()
    except OSError:
        logger.warning("Could not remove superseded audio %s", source)
    return children
