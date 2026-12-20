"""Stage 7: split segments, per-segment upsampling (MossFormer2_SR_48K), loudness-normalize,
encode MP3 into speaker/non_speech folders.

See docs/design/01 §9.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import soundfile as sf

from backend.config import Config
from backend.pipeline import ffmpeg_utils, loudness
from backend.pipeline.errors import PipelineError
from backend.services.progress import ProgressReporter
from backend.services.workspace import Workspace

logger = logging.getLogger(__name__)


def audio_rel_path(speaker_id: str | None, segment_id: str) -> str:
    """Relative workspace path for a segment's MP3.

    speaker_id != null -> output/speakers/<speaker_id>/<segment_id>.mp3
    speaker_id == null -> output/non_speech/<segment_id>.mp3
    """
    if speaker_id:
        return f"output/speakers/{speaker_id}/{segment_id}.mp3"
    return f"output/non_speech/{segment_id}.mp3"


def select_split_source(ws: Workspace, cfg: Config, state: dict[str, Any]) -> Path:
    """Pick the 16 kHz source audio for segment cutting.

    Default prefers the enhanced 16 kHz audio (so output keeps the denoised voice);
    when enhancement is disabled/unavailable falls back to the original 16 kHz WAV.
    ``split.source: "original"`` forces the original 16 kHz WAV.
    """
    configured = str(cfg.split.get("source") or "enhanced")
    if configured == "original":
        candidates = [state.get("audio_original_16k"), state.get("audio_enhanced")]
    else:
        candidates = [state.get("audio_enhanced"), state.get("audio_original_16k")]
    for rel in candidates:
        if rel:
            path = ws.resolve(rel)
            if path.is_file():
                return path
    raise PipelineError("split", "no source audio available for splitting")


def _sr_or_resample_48k(
    cfg: Config,
    models: Any,
    profile: dict[str, Any],
    src_16k: Path,
    dst_48k: Path,
    *,
    segment_id: str,
    ws: Workspace,
) -> int:
    """Upsample one segment 16 kHz -> 48 kHz with MossFormer2_SR_48K (fallback: resample).

    Returns the output sample rate actually produced.
    """
    sr_cfg = profile.get("sr") or {}
    target_sr = int(sr_cfg.get("output_sr") or 48000)
    if target_sr != 48000:
        target_sr = 48000  # ClearerVoice speech_super_resolution outputs 48 kHz
    if sr_cfg.get("enabled", True) and models is not None:
        try:
            from backend.pipeline.super_resolution import superresolve_file

            superresolve_file(
                cfg,
                models,
                src_16k,
                dst_48k,
                model_name=str(sr_cfg.get("model") or "MossFormer2_SR_48K"),
                input_sr=int(sr_cfg.get("input_sr") or 16000),
                output_sr=target_sr,
            )
            return target_sr
        except Exception as exc:  # noqa: BLE001
            logger.warning("segment %s SR failed, falling back to resample: %s", segment_id, exc)
            ws.append_task_event("split", "sr_skipped", f"{segment_id}: {exc}")
    ffmpeg_utils.to_wav_mono(cfg, src_16k, dst_48k, sample_rate=target_sr)
    return target_sr


def render_segment_audio(
    cfg: Config,
    ws: Workspace,
    models: Any,
    profile: dict[str, Any],
    src_16k: Path,
    *,
    kind: str,
    segment_id: str,
    dst_mp3: Path,
    speaker_id: str | None = None,
) -> dict[str, Any]:
    """Render one 16 kHz segment WAV to MP3.

    Only speaker segments (``speaker_id`` non-null) are upsampled with
    MossFormer2_SR_48K (16k -> 48k) before loudness normalize + MP3 encode.
    Non-speaker segments (non_speech / no speaker) skip both SR and resampling:
    they are loudness-normalized and encoded directly at 16 kHz.
    """
    with tempfile.TemporaryDirectory(prefix="aivlog-enc-", dir=str(ws.work_dir)) as tmp:
        tmp_dir = Path(tmp)
        if speaker_id:
            work_wav = tmp_dir / f"{segment_id}_48k.wav"
            _sr_or_resample_48k(cfg, models, profile, src_16k, work_wav, segment_id=segment_id, ws=ws)
            mp3_sr: int | None = None  # encode at encode.sample_rate (48 kHz)
        else:
            work_wav = src_16k
            mp3_sr = 16000  # no SR / no resample for non-speaker segments
        norm_wav = tmp_dir / f"{segment_id}_norm.wav"
        stats = loudness.normalize_segment_wav(cfg, work_wav, norm_wav, kind=kind)
        dst_mp3.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp3 = dst_mp3.with_name(dst_mp3.stem + ".tmp.mp3")
        ffmpeg_utils.encode_mp3(cfg, norm_wav, tmp_mp3, sample_rate=mp3_sr)
        tmp_mp3.replace(dst_mp3)
        return stats


def process_segment_audio(
    cfg: Config,
    ws: Workspace,
    models: Any,
    profile: dict[str, Any],
    source_wav: Path,
    *,
    segment_id: str,
    start_ms: int,
    end_ms: int,
    kind: str,
    speaker_id: str | None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Cut 16k -> per-segment SR to 48k -> loudness-normalize -> MP3 encode; returns stats."""
    with tempfile.TemporaryDirectory(prefix="aivlog-seg-", dir=str(ws.work_dir)) as tmp:
        tmp_dir = Path(tmp)
        raw_wav = tmp_dir / f"{segment_id}_raw16k.wav"
        ffmpeg_utils.cut_wav(cfg, source_wav, raw_wav, start_ms=start_ms, end_ms=end_ms, sample_rate=16000, channels=1)
        dst = out_path or ws.resolve(audio_rel_path(speaker_id, segment_id))
        stats = render_segment_audio(
            cfg, ws, models, profile, raw_wav,
            kind=kind, segment_id=segment_id, dst_mp3=dst, speaker_id=speaker_id,
        )
        # duration check
        info = sf.info(str(raw_wav))
        actual_ms = int(round(info.frames / float(info.samplerate) * 1000.0))
        expected_ms = end_ms - start_ms
        if abs(actual_ms - expected_ms) > 50:
            ws.append_task_event(
                "split", "duration_mismatch",
                f"{segment_id}: actual={actual_ms}ms expected={expected_ms}ms",
            )
        stats["actual_ms"] = actual_ms
        return stats


def run_split(ws: Workspace, progress: ProgressReporter, cfg: Config, state: dict[str, Any]) -> None:
    segments: list[dict[str, Any]] = state["segments"]
    source_wav = select_split_source(ws, cfg, state)
    state["split_source"] = ws.rel(source_wav)
    models = state.get("models")
    profile = state["profile"]
    total = len(segments)
    if total == 0:
        progress.update(1.0, "无片段可切分")
        state["timings"]["split"] = time.time()
        return

    max_segments = int(cfg.pipeline.get("max_segments", 5000))
    if len(segments) > max_segments > 0:
        segments = segments[:max_segments]
        state["segments"] = segments
        total = len(segments)
        ws.append_task_event("split", "max_segments", f"truncated segments to {max_segments}")

    # remove stale output files from previous runs
    output_dir = ws.output_dir
    if output_dir.exists():
        shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    sr_enabled = bool((profile.get("sr") or {}).get("enabled", True))
    # GPU upsampling is serialized on the worker thread; only the CPU-only ffmpeg steps
    # (cut / loudness / encode) may run concurrently when SR is disabled.
    concurrency = 1 if sr_enabled else max(1, min(8, int(cfg.split.get("concurrency", 4))))
    done = 0
    errors: list[str] = []

    # pre-create speaker folders
    for seg in segments:
        if seg.get("speaker_id"):
            (output_dir / "speakers" / seg["speaker_id"]).mkdir(parents=True, exist_ok=True)
    (output_dir / "non_speech").mkdir(parents=True, exist_ok=True)

    def worker(seg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        stats = process_segment_audio(
            cfg,
            ws,
            models,
            profile,
            source_wav,
            segment_id=seg["segment_id"],
            start_ms=seg["start_ms"],
            end_ms=seg["end_ms"],
            kind=seg["kind"],
            speaker_id=seg.get("speaker_id"),
        )
        return seg, stats

    try:
        if concurrency == 1 or total < 4:
            for seg in segments:
                s, stats = worker(seg)
                _apply_stats(s, stats)
                done += 1
                progress.update(done / total, f"片段升采样与编码 {done}/{total}")
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(worker, seg) for seg in segments]
                for fut in futures:
                    try:
                        s, stats = fut.result()
                        _apply_stats(s, stats)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(str(exc))
                        logger.warning("segment split failed: %s", exc)
                    done += 1
                    progress.update(min(0.99, done / total), f"片段升采样与编码 {done}/{total}")
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("split", f"split failed: {exc}") from exc
    if errors and len(errors) == total:
        raise PipelineError("split", f"all segment splits failed: {errors[0]}")
    if errors:
        state["split_errors"] = errors
        ws.append_task_event("split", "partial_failure", f"{len(errors)} segments failed")
    progress.update(1.0, f"切分完成 ({total} 片段)")
    state["timings"]["split"] = time.time()


def _apply_stats(seg: dict[str, Any], stats: dict[str, Any]) -> None:
    seg["gain_db"] = float(stats.get("gain_db", 0.0))
    seg["measured_lufs"] = stats.get("measured_lufs")
    seg["file_rev"] = int(time.time() * 1000)
