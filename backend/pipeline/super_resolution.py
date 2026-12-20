"""Speech super-resolution helper (16 kHz -> 48 kHz) via ClearerVoice.

Used per segment in the output/split stage and in segment reprocessing (see
docs/design/01 §5, §9). ``superresolve_file`` upsamples one WAV; the legacy
full-audio chunked runner is kept for offline/CLI use only and is not part of
the main pipeline.
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from backend.config import Config
from backend.pipeline import ffmpeg_utils, offsets
from backend.pipeline.errors import PipelineError
from backend.pipeline.models import ModelCache
from backend.services.progress import ProgressReporter
from backend.services.workspace import Workspace

logger = logging.getLogger(__name__)


def superresolve_file(
    cfg: Config,
    models: ModelCache,
    src_wav: Path,
    dst_wav: Path,
    *,
    model_name: str,
    input_sr: int,
    output_sr: int,
    retry_once: bool = True,
) -> None:
    """Run ClearerVoice speech_super_resolution on one WAV."""
    cv = models.clearvoice("speech_super_resolution", model_name, output_sr)
    out_tmp = dst_wav.with_name(dst_wav.stem + ".cv" + dst_wav.suffix)
    if out_tmp.exists():
        out_tmp.unlink()
    attempts = 2 if retry_once else 1
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            result = cv(input_path=str(src_wav), online_write=False)
            cv.write(result, output_path=str(out_tmp))
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if out_tmp.exists():
                out_tmp.unlink()
            if attempt + 1 < attempts:
                logger.warning("SR model failed on %s: %s; retrying once", src_wav.name, exc)
    else:
        if last_exc:
            raise RuntimeError(f"super-resolution failed on {src_wav.name}: {last_exc}") from last_exc
    if not out_tmp.is_file() or out_tmp.stat().st_size == 0:
        raise RuntimeError(f"super-resolution produced no output for {src_wav.name}")
    out_tmp.replace(dst_wav)


def run_super_resolution(ws: Workspace, progress: ProgressReporter, cfg: Config, state: dict[str, Any]) -> None:
    profile = state["profile"]
    sr_cfg = profile["sr"]
    dst_wav = ws.work_dir / "audio_superres_48k.wav"
    enh_sr = int(state.get("enhance_sample_rate", 16000))
    src_wav = ws.resolve_existing(state.get("audio_enhanced") or state["audio_original_16k"])
    output_sr = int(sr_cfg.get("output_sr") or 48000)
    if output_sr != 48000:
        output_sr = 48000  # ClearerVoice SR outputs 48k
    if enh_sr >= output_sr:
        # already at or above target: resample for consistent downstream naming
        if enh_sr == output_sr:
            shutil.copyfile(src_wav, dst_wav)
        else:
            ffmpeg_utils.to_wav_mono(cfg, src_wav, dst_wav, sample_rate=output_sr)
        state["sr_applied"] = False
        state["sr_skipped_reason"] = "enhance output already >= target sr"
        state["audio_superres"] = ws.rel(dst_wav)
        progress.update(1.0, "无需超分（增强输出已是目标采样率）")
        state["timings"]["super_resolution"] = time.time()
        return
    if not sr_cfg.get("enabled", True):
        state["sr_applied"] = False
        state["sr_skipped_reason"] = "disabled"
        progress.update(1.0, "已跳过频谱超分 (sr.enabled=false)")
        state["timings"]["super_resolution"] = time.time()
        return
    model_name = str(sr_cfg.get("model") or "MossFormer2_SR_48K")
    duration_ms = int(state["audio_duration_ms"])
    chunk_ms = int(cfg.pipeline.get("chunk_ms", 30000))
    overlap_ms = int(cfg.pipeline.get("overlap_ms", 1000))
    windows = offsets.iter_chunks(duration_ms, chunk_ms, overlap_ms)
    total = len(windows)
    tmp_dir = ws.work_dir / "_chunks" / "sr"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chunk_arrays: list[np.ndarray] = []
    try:
        for i, win in enumerate(windows):
            chunk_in = tmp_dir / f"in_{i:04d}.wav"
            chunk_out = tmp_dir / f"out_{i:04d}.wav"
            ffmpeg_utils.cut_wav(
                cfg, src_wav, chunk_in, start_ms=win.start_ms, end_ms=win.end_ms,
                sample_rate=int(sr_cfg.get("input_sr") or 16000), channels=1,
            )
            superresolve_file(
                cfg, state["models"], chunk_in, chunk_out,
                model_name=model_name, input_sr=int(sr_cfg.get("input_sr") or 16000), output_sr=output_sr,
            )
            data, sr = sf.read(str(chunk_out), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data[:, 0]
            chunk_arrays.append(np.asarray(data, dtype=np.float32))
            progress.update((i + 1) / max(total, 1), f"超分分块 {i + 1}/{total}")
        merged = offsets.merge_audio_chunks(
            chunk_arrays, windows, sr=output_sr, chunk_ms=chunk_ms, overlap_ms=overlap_ms
        )
        expected = int(round(duration_ms * output_sr / 1000.0))
        aligned, mismatch = offsets.align_audio_length(merged, expected, stage="super_resolution")
        if mismatch:
            state["sr_length_mismatch"] = True
            ws.append_task_event("super_resolution", "length_mismatch", f"aligned to {expected} samples")
        sf.write(str(dst_wav), aligned, output_sr, subtype="PCM_16")
    except Exception as exc:  # noqa: BLE001
        # SR failure must NOT block the pipeline: fall back to resampling enhanced audio
        logger.warning("super-resolution failed, falling back to resampled enhanced audio: %s", exc)
        ws.append_task_event("super_resolution", "sr_skipped", str(exc))
        state["sr_skipped"] = True
        state["sr_skipped_reason"] = f"failure: {exc}"
        state["sr_applied"] = False
        if dst_wav.exists():
            dst_wav.unlink()
        try:
            ffmpeg_utils.to_wav_mono(cfg, src_wav, dst_wav, sample_rate=output_sr)
        except Exception as exc2:  # noqa: BLE001
            raise PipelineError("super_resolution", f"SR failed and fallback resample failed: {exc2}") from exc2
        progress.update(1.0, "超分失败，已降级为直接重采样")
        state["timings"]["super_resolution"] = time.time()
        _cleanup(tmp_dir, ws)
        return
    state["sr_applied"] = True
    state["audio_superres"] = ws.rel(dst_wav)
    progress.update(1.0, "频谱超分完成")
    state["timings"]["super_resolution"] = time.time()
    ws.append_task_event("super_resolution", "done", f"model={model_name} chunks={total}")
    _cleanup(tmp_dir, ws)


def _cleanup(tmp_dir: Path, ws: Workspace) -> None:
    try:
        for p in tmp_dir.iterdir():
            p.unlink()
        tmp_dir.rmdir()
        (ws.work_dir / "_chunks").rmdir()
    except OSError:
        pass
