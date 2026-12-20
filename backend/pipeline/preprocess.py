"""Stage 1: preprocess — probe original audio, generate 16k (and optional 48k) mono WAVs."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from backend.config import Config
from backend.pipeline import ffmpeg_utils
from backend.pipeline.errors import PipelineError
from backend.services.progress import ProgressReporter
from backend.services.workspace import Workspace

logger = logging.getLogger(__name__)


def run_preprocess(ws: Workspace, progress: ProgressReporter, cfg: Config, state: dict[str, Any]) -> None:
    task = ws.read_task() or {}
    source_rel = task.get("source_path") or _find_original(ws)
    if not source_rel:
        raise PipelineError("preprocess", "original audio file not found in workspace")
    src = ws.resolve_existing(source_rel)
    progress.update(0.2, "读取音频信息 (ffprobe)")
    try:
        info = ffmpeg_utils.probe_audio(cfg, src)
    except ffmpeg_utils.FfmpegError as exc:
        raise PipelineError("preprocess", f"audio probe failed: {exc}") from exc
    state["audio_duration_ms"] = info["duration_ms"]
    state["audio_start_ms"] = info["audio_start_ms"]
    state["source_sample_rate"] = info["source_sample_rate"]
    state["source_channels"] = info["source_channels"]
    state["source_path"] = source_rel
    state["filename"] = task.get("filename") or Path(source_rel).name
    task["duration_ms"] = info["duration_ms"]
    ws.save_task(task)

    progress.update(0.4, "生成模型输入 16k 单声道 WAV")
    wav16 = ws.work_dir / "audio_original_16k.wav"
    try:
        ffmpeg_utils.to_wav_mono(cfg, src, wav16, sample_rate=16000)
    except ffmpeg_utils.FfmpegError as exc:
        raise PipelineError("preprocess", f"failed to create 16k wav: {exc}") from exc

    profile = state["profile"]
    enhance_sr = 16000
    if profile["enhance"].get("enabled") and "48K" in str(profile["enhance"].get("model", "")):
        enhance_sr = 48000
    if enhance_sr == 48000:
        progress.update(0.7, "生成 48k 单声道 WAV")
        wav48 = ws.work_dir / "audio_original_48k.wav"
        try:
            ffmpeg_utils.to_wav_mono(cfg, src, wav48, sample_rate=48000)
        except ffmpeg_utils.FfmpegError as exc:
            raise PipelineError("preprocess", f"failed to create 48k wav: {exc}") from exc
    state["audio_original_16k"] = ws.rel(wav16)
    from backend.services.workspace import write_json_atomic

    write_json_atomic(
        ws.work_dir / "preprocess.json",
        {
            "audio_duration_ms": info["duration_ms"],
            "audio_start_ms": info["audio_start_ms"],
            "source_sample_rate": info["source_sample_rate"],
            "source_channels": info["source_channels"],
        },
    )
    progress.update(1.0, "预处理完成")
    state["timings"]["preprocess"] = time.time()


def _find_original(ws: Workspace) -> str | None:
    if not ws.original_dir.is_dir():
        return None
    for p in sorted(ws.original_dir.iterdir()):
        if p.is_file():
            return ws.rel(p)
    return None
