"""Stage 7: split segments, per-segment upsampling (MossFormer2_SR_48K), loudness-normalize,
encode MP3 into speaker/non_speech folders.

See docs/design/01 §9.
"""
from __future__ import annotations

import logging
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import soundfile as sf

from backend.config import Config
from backend.pipeline import enhance, ffmpeg_utils, loudness, voice_batch
from backend.pipeline.errors import PipelineError
from backend.pipeline.options import remaining_steps
from backend.services.progress import ProgressReporter
from backend.services.workspace import Workspace, read_json, write_json_atomic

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
    """Pick the prepared track for cutting, preserving its sample rate.

    Default prefers the enhanced 16 kHz audio (so output keeps the denoised voice);
    when enhancement is disabled/unavailable falls back to the original 16 kHz WAV.
    ``split.source: "original"`` forces the original 16 kHz WAV.
    """
    if state.get("prepared_source"):
        return ws.resolve_existing(state["prepared_source"])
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
    steps: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Only run effects not yet applied to this track, then encode the segment."""
    with tempfile.TemporaryDirectory(prefix="aivlog-enc-", dir=str(ws.work_dir)) as tmp:
        tmp_dir = Path(tmp)
        work_wav = src_16k
        if speaker_id and (steps is None or steps["sr"]):
            work_wav = tmp_dir / f"{segment_id}_48k.wav"
            _sr_or_resample_48k(cfg, models, profile, src_16k, work_wav, segment_id=segment_id, ws=ws)
        # Preserve the full-band track when SR was already applied before ASR.
        mp3_sr = None if speaker_id else sf.info(work_wav).samplerate
        norm_wav = work_wav
        stats = {"gain_db": 0.0, "measured_lufs": None, "measured_peak_db": None}
        if steps is None or steps["loudness"]:
            norm_wav = tmp_dir / f"{segment_id}_norm.wav"
            stats = loudness.normalize_segment_wav(
                cfg, work_wav, norm_wav, kind=kind, enabled=True if steps else None
            )
        dst_mp3.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp3 = dst_mp3.with_name(dst_mp3.stem + ".tmp.mp3")
        ffmpeg_utils.encode_mp3(cfg, norm_wav, tmp_mp3, sample_rate=mp3_sr)
        tmp_mp3.replace(dst_mp3)
        return stats


def _cut(cfg, source, dst, start, end, rate, boost=False):
    # All normal split sources are seekable mono WAVs. Avoid scanning a long file
    # from the start for each short interval. Keep FFmpeg for rate conversion.
    with sf.SoundFile(source) as audio:
        if audio.channels == 1 and audio.samplerate == rate and end - start <= 30000:
            audio.seek(start * rate // 1000)
            samples = audio.read((end - start) * rate // 1000, dtype="float32")
            sf.write(dst, enhance.boost_samples(samples, cfg) if boost else samples, rate, subtype="FLOAT")
            return
    ffmpeg_utils.cut_wav(cfg, source, dst, start_ms=start, end_ms=end, sample_rate=rate, channels=1)
    if boost:
        samples, _ = sf.read(dst, dtype="float32")
        sf.write(dst, enhance.boost_samples(samples, cfg), rate, subtype="FLOAT")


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
    already_enhanced: bool = False,
    steps: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Cut the selected source and apply outstanding effects before encoding."""
    with tempfile.TemporaryDirectory(prefix="aivlog-seg-", dir=str(ws.work_dir)) as tmp:
        tmp_dir = Path(tmp)
        if speaker_id and not already_enhanced and (steps is None or steps["enhance"]):
            raw_wav = enhance.enhance_speaker_interval(
                ws, cfg, models, profile, start_ms, end_ms, tmp_dir, source=source_wav if steps else None
            )
        else:
            rate = sf.info(source_wav).samplerate if steps and not steps["sr"] else 16000
            raw_wav = tmp_dir / f"{segment_id}_raw.wav"
            _cut(cfg, source_wav, raw_wav, start_ms, end_ms, rate)
        dst = out_path or ws.resolve(audio_rel_path(speaker_id, segment_id))
        stats = render_segment_audio(
            cfg, ws, models, profile, raw_wav,
            kind=kind, segment_id=segment_id, dst_mp3=dst, speaker_id=speaker_id, steps=steps,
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

    concurrency = max(1, min(8, int(cfg.split.get("concurrency", 4))))
    checkpoints = ws.work_dir / "split_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    ws.output_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    keys = {}
    cpu, gpu = [], []
    expected = set()
    destinations: dict[str, Path] = {}

    def inputs(seg):
        source, start, end = seg.get("_recovered_audio", (source_wav, seg["start_ms"], seg["end_ms"]))
        steps = remaining_steps(state.get("options", {}), recovered="_recovered_audio" in seg)
        return source, start, end, steps

    def dest(seg):
        return destinations[seg["segment_id"]]

    def stamp(path):
        info = path.stat()
        return [info.st_size, info.st_mtime_ns]

    def finish(seg, stats):
        nonlocal done
        _apply_stats(seg, stats)
        sid = seg["segment_id"]
        write_json_atomic(checkpoints / f"{sid}.json", {
            "key": keys[sid], "file": stamp(dest(seg)), "stats": stats, "rev": seg["file_rev"],
        })
        done += 1
        progress.update(done / total, f"片段后处理与编码 {done}/{total}")

    for seg in segments:
        source, start, end, steps = inputs(seg)
        sid = seg["segment_id"]
        # Resolve workspace paths before workers start creating output folders.
        path = ws.resolve(audio_rel_path(seg.get("speaker_id"), sid))
        destinations[sid] = path
        expected.add(path)
        key = [state.get("split_fingerprint"), ws.rel(source), stamp(source), start, end,
               seg["start_ms"], seg["end_ms"], seg["kind"], seg.get("speaker_id"), steps]
        keys[sid] = key
        record = read_json(checkpoints / f"{sid}.json") if state.get("resume_split") else None
        if (isinstance(record, dict) and record.get("key") == key and path.is_file()
                and record.get("file") == stamp(path) and path.stat().st_size
                and isinstance(record.get("stats"), dict) and isinstance(record.get("rev"), int)):
            _apply_stats(seg, record["stats"])
            seg["file_rev"] = record["rev"]
            done += 1
            continue
        uses_gpu = seg.get("speaker_id") and (steps is None or steps["enhance"] or steps["sr"])
        (gpu if uses_gpu else cpu).append(seg)

    if done:
        progress.update(done / total, f"复用已编码片段 {done}/{total}")

    def worker(seg):
        source, start, end, steps = inputs(seg)
        return process_segment_audio(
            cfg, ws, models, profile, source, segment_id=seg["segment_id"],
            start_ms=start, end_ms=end, kind=seg["kind"], speaker_id=seg.get("speaker_id"),
            out_path=dest(seg), already_enhanced="_recovered_audio" in seg, steps=steps,
        )

    def prepare(seg):
        source, start, end, steps = inputs(seg)
        raw = tmp / (seg["segment_id"] + ".wav")
        _cut(cfg, source, raw, start, end, 16000, boost=steps["enhance"])
        return raw

    def encode(seg, wav):
        steps = dict(inputs(seg)[3], sr=False, enhance=False)
        stats = render_segment_audio(cfg, ws, models, profile, wav, kind=seg["kind"],
                                     segment_id=seg["segment_id"], dst_mp3=dest(seg),
                                     speaker_id=seg["speaker_id"], steps=steps)
        wav.unlink(missing_ok=True)
        return stats

    def length(seg):
        return seg["end_ms"] - seg["start_ms"]

    def batch_key(seg):
        steps = inputs(seg)[3]
        ms = length(seg)
        if (cfg.fake_models or not steps or models is None or ms < 100
                or ms > min(30000, cfg.pipeline.get("chunk_ms", 30000))
                or (steps["enhance"] and profile["enhance"]["model"] != "FRCRN_SE_16K")
                or (steps["sr"] and (profile["sr"]["model"] != "MossFormer2_SR_48K"
                                     or not profile["sr"].get("enabled", True)))):
            return None
        bucket = voice_batch.input_bucket(ms, sr=not steps["enhance"])
        return steps["enhance"], steps["sr"], bucket

    def effects(group, paths, sr):
        outputs = [p.with_suffix(".sr.wav" if sr else ".clean.wav") for p in paths]
        pairs = list(zip(paths, outputs))
        by_path = dict(zip(paths, group))

        def single(src, dst):
            if sr:
                _sr_or_resample_48k(cfg, models, profile, src, dst,
                                    segment_id=by_path[src]["segment_id"], ws=ws)
            else:
                enhance.enhance_file(cfg, models, src, dst, model_name="FRCRN_SE_16K")

        for start, stop in voice_batch.groups([length(s) for s in group], sr=sr):
            voice_batch.run(models, pairs[start:stop], sr=sr, single=single)
        for path in paths:
            path.unlink()
        return outputs

    # A single producer owns both GPU models. Keep CPU work bounded so queued
    # background cuts cannot starve the next GPU batch or fill the temp volume.
    pending = deque()

    def submit(seg, fn, *args):
        pending.append((seg, pool.submit(fn, seg, *args)))
        if len(pending) >= 2 * concurrency:
            collect()

    def collect():
        seg, future = pending.popleft()
        finish(seg, future.result())

    try:
        with tempfile.TemporaryDirectory(prefix="split-", dir=ws.work_dir) as directory, \
                ThreadPoolExecutor(max_workers=concurrency) as pool:
            tmp = Path(directory)
            background = iter(cpu)
            for _ in range(concurrency):
                seg = next(background, None)
                if seg:
                    submit(seg, worker)
            if not cfg.fake_models:
                gpu.sort(key=lambda s: (batch_key(s) or (), length(s)))
            pos = 0
            while pos < len(gpu):
                first = gpu[pos]
                key = batch_key(first)
                stop = pos + 1
                while key and stop < min(pos + 8, len(gpu)) and batch_key(gpu[stop]) == key:
                    stop += 1
                group = gpu[pos:stop]
                pos = stop
                if key is None:
                    finish(first, worker(first))
                else:
                    paths = list(pool.map(prepare, group))
                    if key[0]:
                        paths = effects(group, paths, False)
                    if key[1]:
                        paths = effects(group, paths, True)
                    for seg, wav in zip(group, paths):
                        submit(seg, encode, wav)
                for _ in group:
                    seg = next(background, None)
                    if seg:
                        submit(seg, worker)
            for seg in background:
                submit(seg, worker)
            while pending:
                collect()
    except Exception as exc:
        raise PipelineError("split", f"split failed: {exc}") from exc
    finally:
        if gpu and not cfg.fake_models:
            from backend.pipeline.models import _release_gpu
            _release_gpu()

    for path in ws.output_dir.rglob("seg_*.mp3"):
        if path not in expected:
            path.unlink()
    progress.update(1.0, f"切分完成 ({total} 片段)")
    state["timings"]["split"] = time.time()


def _apply_stats(seg: dict[str, Any], stats: dict[str, Any]) -> None:
    seg["gain_db"] = float(stats.get("gain_db", 0.0))
    seg["measured_lufs"] = stats.get("measured_lufs")
    seg["file_rev"] = int(time.time() * 1000)
