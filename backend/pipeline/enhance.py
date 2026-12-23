"""Stage 2: speech enhancement / denoising via ClearerVoice (chunked with cross-fade)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from backend.config import Config
from backend.pipeline import ffmpeg_utils, offsets
from backend.pipeline.models import ModelCache, ModelLoadError, process_clearvoice_file
from backend.pipeline.options import DEFAULT_ENHANCE_MODEL, ENHANCE_MODEL_SAMPLE_RATES
from backend.services.progress import ProgressReporter
from backend.services.workspace import Workspace

logger = logging.getLogger(__name__)

def enhance_sample_rate(model_name: str) -> int:
    return ENHANCE_MODEL_SAMPLE_RATES.get(model_name, 16000)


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

    def run_and_write() -> None:
        process_clearvoice_file(cv, src_wav, out_tmp, fake=cfg.fake_models, normalize=model_name == "FRCRN_SE_16K")

    try:
        run_and_write()
    except Exception as exc:  # noqa: BLE001
        if cfg.fake_models:
            raise
        logger.warning("%s model failed on %s: %s; retrying once", model_name, src_wav.name, exc)
        try:
            if out_tmp.exists():
                out_tmp.unlink()
            run_and_write()
        except Exception as exc2:  # noqa: BLE001
            raise RuntimeError(f"enhance failed on {src_wav.name}: {exc2}") from exc2
    if not out_tmp.is_file() or out_tmp.stat().st_size == 0:
        raise RuntimeError(f"enhance produced no output for {src_wav.name}")
    out_tmp.replace(dst_wav)
    if progress_cb:
        progress_cb()
    return {"sample_rate": out_sr}


def boost_samples(samples, cfg, *, options=None):
    if options is None:
        options = cfg.split.get("speaker_gain") or cfg.moss.get("recovery", {})
    ceiling = 10 ** (min(0, options.get("peak_dbfs", -1)) / 20)
    limit = 10 ** (max(0, options.get("max_gain_db", 24)) / 20)
    peak = float(np.max(np.abs(samples)))
    return samples * (max(1, min(limit, ceiling / peak)) if peak else 1)


def enhance_speaker_interval(
    ws: Workspace, cfg: Config, models: ModelCache, profile: dict[str, Any],
    start_ms: int, end_ms: int, folder: Path, *, source: Path | None = None,
) -> Path:
    """Boost and enhance the selected mono samples once, returning a local 16 kHz WAV."""
    model = str(profile["enhance"].get("model") or DEFAULT_ENHANCE_MODEL)
    sr = enhance_sample_rate(model)
    original = source or ws.work_dir / f"audio_original_{sr // 1000}k.wav"
    if not original.is_file():
        original = ws.resolve_existing("work/audio_original_16k.wav")
    boosted, clean = folder / "boost.wav", folder / "clean.wav"
    origin = start_ms * sr // 1000
    if sf.info(original).samplerate != sr:
        converted = folder / "raw.wav"
        ffmpeg_utils.cut_wav(cfg, original, converted, start_ms=start_ms, end_ms=end_ms,
                             sample_rate=sr, channels=1)
        original, origin = converted, 0
    duration = end_ms - start_ms
    windows = offsets.iter_chunks(duration, cfg.pipeline.get("chunk_ms", 30000),
                                  cfg.pipeline.get("overlap_ms", 1000))
    # Keep only the overlap in memory, even for a whole recording without speech.
    tail = np.empty(0, dtype=np.float32)
    wav_format = ffmpeg_utils.float_wav_format(duration * sr // 1000)
    with sf.SoundFile(original) as src, sf.SoundFile(clean, "w", sr, 1, subtype="FLOAT", format=wav_format) as dst:
        for i, win in enumerate(windows):
            src.seek(origin + win.start_ms * sr // 1000)
            count = (win.end_ms - win.start_ms) * sr // 1000
            samples = src.read(count, dtype="float32")
            sf.write(boosted, boost_samples(samples, cfg), sr, subtype="FLOAT")
            enhanced = folder / "enhanced.wav"
            enhance_file(cfg, models, boosted, enhanced, model_name=model)
            data, rate = sf.read(enhanced, dtype="float32")
            if rate != sr or data.ndim != 1 or not data.size or not np.isfinite(data).all():
                raise ValueError("invalid enhanced audio")
            data, _ = offsets.align_audio_length(data, count, stage="speaker enhancement")
            if tail.size:
                fade = np.linspace(0, 1, tail.size, endpoint=False)
                data[:tail.size] = tail * (1 - fade) + data[:tail.size] * fade
            n = count if i + 1 == len(windows) else (windows[i + 1].start_ms - win.start_ms) * sr // 1000
            dst.write(data[:n])
            tail = data[n:]
    if sr == 16000:
        return clean
    wav = folder / "clean_16k.wav"
    ffmpeg_utils.to_wav_mono(cfg, clean, wav, sample_rate=16000)
    return wav


def run_enhance(ws: Workspace, progress: ProgressReporter, cfg: Config, state: dict[str, Any]) -> None:
    """Create work/audio_enhanced.wav (model output sample rate) from 16k/48k source."""
    profile = state["profile"]
    enh = profile["enhance"]
    model_name = str(enh.get("model") or DEFAULT_ENHANCE_MODEL)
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
    sf.write(dst_wav, aligned, out_sr, subtype="FLOAT", format=ffmpeg_utils.float_wav_format(expected))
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
