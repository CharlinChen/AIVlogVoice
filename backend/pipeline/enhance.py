"""Stage 2: speech enhancement / denoising via ClearerVoice (chunked with cross-fade)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from backend.config import Config
from backend.pipeline import offsets
from backend.pipeline.models import ModelCache, ModelLoadError
from backend.services.progress import ProgressReporter
from backend.services.workspace import Workspace

logger = logging.getLogger(__name__)

MODEL_SAMPLE_RATE = {
    "FRCRN_SE_16K": 16000,
    "MossFormer2_SE_48K": 48000,
    "MossFormerGAN_SE_16K": 16000,
}


def enhance_sample_rate(model_name: str) -> int:
    return MODEL_SAMPLE_RATE.get(model_name, 16000)


def enhance_file(
    cfg: Config,
    models: ModelCache,
    src_wav: Path,
    dst_wav: Path,
    *,
    model_name: str,
    progress_cb=None,
    stage: str = "enhance",
) -> dict[str, Any]:
    """Run ClearerVoice enhancement on one WAV chunk; returns metadata."""
    out_sr = enhance_sample_rate(model_name)
    try:
        cv = models.clearvoice("speech_enhancement", model_name, out_sr)
    except ModelLoadError as exc:
        raise RuntimeError(str(exc)) from exc
    out_tmp = dst_wav.with_name(dst_wav.stem + ".cv" + dst_wav.suffix)
    if out_tmp.exists():
        out_tmp.unlink()
    try:
        result = cv(input_path=str(src_wav), online_write=False)
        cv.write(result, output_path=str(out_tmp))
    except Exception as exc:  # noqa: BLE001
        if cfg.fake_models:
            raise
        logger.warning("%s model failed on %s: %s; retrying once", model_name, src_wav.name, exc)
        try:
            if out_tmp.exists():
                out_tmp.unlink()
            result = cv(input_path=str(src_wav), online_write=False)
            cv.write(result, output_path=str(out_tmp))
        except Exception as exc2:  # noqa: BLE001
            raise RuntimeError(f"enhance failed on {src_wav.name}: {exc2}") from exc2
    if not out_tmp.is_file() or out_tmp.stat().st_size == 0:
        raise RuntimeError(f"enhance produced no output for {src_wav.name}")
    out_tmp.replace(dst_wav)
    if progress_cb:
        progress_cb()
    return {"sample_rate": out_sr}


def run_enhance(ws: Workspace, progress: ProgressReporter, cfg: Config, state: dict[str, Any]) -> None:
    """Create work/audio_enhanced.wav (model output sample rate) from 16k/48k source."""
    profile = state["profile"]
    enh = profile["enhance"]
    model_name = str(enh.get("model") or "FRCRN_SE_16K")
    out_sr = enhance_sample_rate(model_name)
    src_wav = ws.resolve_existing(
        state.get("audio_original_48k") if out_sr == 48000 and state.get("audio_original_48k")
        else state["audio_original_16k"]
    )
    dst_wav = ws.work_dir / "audio_enhanced.wav"
    if not enh.get("enabled", True):
        # pass-through, normalized to 16k source
        import shutil

        shutil.copyfile(src_wav, dst_wav)
        info = sf.info(str(dst_wav))
        state["enhance_sample_rate"] = info.samplerate
        state["audio_enhanced"] = ws.rel(dst_wav)
        progress.update(1.0, "已跳过增强 (enhance.enabled=false)")
        state["timings"]["enhance"] = time.time()
        return

    duration_ms = int(state["audio_duration_ms"])
    pipeline_cfg = cfg.pipeline
    chunk_ms = int(pipeline_cfg.get("chunk_ms", 30000))
    overlap_ms = int(pipeline_cfg.get("overlap_ms", 1000))
    windows = offsets.iter_chunks(duration_ms, chunk_ms, overlap_ms)
    total = len(windows)
    tmp_dir = ws.work_dir / "_chunks" / "enhance"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    from backend.pipeline import ffmpeg_utils

    chunk_arrays: list[np.ndarray] = []
    for i, win in enumerate(windows):
        chunk_in = tmp_dir / f"in_{i:04d}.wav"
        chunk_out = tmp_dir / f"out_{i:04d}.wav"
        ffmpeg_utils.cut_wav(
            cfg, src_wav, chunk_in, start_ms=win.start_ms, end_ms=win.end_ms,
            sample_rate=out_sr, channels=1,
        )
        enhance_file(cfg, state["models"], chunk_in, chunk_out, model_name=model_name)
        data, sr = sf.read(str(chunk_out), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data[:, 0]
        chunk_arrays.append(np.asarray(data, dtype=np.float32))
        progress.update((i + 1) / max(total, 1), f"增强分块 {i + 1}/{total}")
    merged = offsets.merge_audio_chunks(
        chunk_arrays, windows, sr=out_sr, chunk_ms=chunk_ms, overlap_ms=overlap_ms
    )
    expected = int(round(duration_ms * out_sr / 1000.0))
    aligned, mismatch = offsets.align_audio_length(merged, expected, stage="enhance")
    if mismatch:
        state["enhance_length_mismatch"] = True
        ws.append_task_event("enhance", "length_mismatch", f"aligned to {expected} samples")
    sf.write(str(dst_wav), aligned, out_sr, subtype="PCM_16")
    # cleanup chunk temp dir
    try:
        for p in tmp_dir.iterdir():
            p.unlink()
        tmp_dir.rmdir()
        (ws.work_dir / "_chunks").rmdir()
    except OSError:
        pass
    state["enhance_sample_rate"] = out_sr
    state["audio_enhanced"] = ws.rel(dst_wav)
    progress.update(1.0, "增强完成")
    state["timings"]["enhance"] = time.time()
    ws.append_task_event("enhance", "done", f"model={model_name} sr={out_sr} chunks={total}")
