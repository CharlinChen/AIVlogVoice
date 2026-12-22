"""Original-clip segment reprocessing and boundary repair (docs/design/01 §10)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import soundfile as sf

from backend.config import Config
from backend.pipeline import (
    asr as asr_stage,
    enhance as enhance_stage,
    ffmpeg_utils,
    loudness,
    offsets,
    splitter,
    super_resolution,
)
from backend.pipeline.errors import PipelineError
from backend.pipeline.options import remaining_steps
from backend.services.workspace import Workspace, WorkspaceError

logger = logging.getLogger(__name__)
TAIL_STEP_MS = 100


# ---------------------------------------------------------------- reprocess


def validate_reprocess_bounds(
    seg: dict[str, Any], start_ms: int, end_ms: int, duration_ms: int, cfg: Config
) -> None:
    if not (isinstance(start_ms, int) and isinstance(end_ms, int)):
        raise WorkspaceError("start_ms/end_ms must be integers", 400, "invalid_bounds")
    if start_ms < 0 or end_ms > duration_ms or start_ms >= end_ms:
        raise WorkspaceError(
            f"invalid bounds [{start_ms}, {end_ms}) for duration {duration_ms}", 400, "invalid_bounds"
        )
    max_len = int(cfg.reprocess.get("max_segment_ms", 60000))
    if max_len > 0 and (end_ms - start_ms) > max_len:
        raise WorkspaceError(
            f"segment length {end_ms - start_ms}ms exceeds max_segment_ms={max_len}", 400, "invalid_bounds"
        )
    max_expand = int(cfg.reprocess.get("max_expand_ms", 5000))
    orig_start, orig_end = int(seg["start_ms"]), int(seg["end_ms"])
    if start_ms < orig_start - max_expand or end_ms > orig_end + max_expand:
        raise WorkspaceError(
            f"bounds exceed allowed expansion +/-{max_expand}ms around [{orig_start}, {orig_end}]",
            400,
            "bounds_expand_exceeded",
        )


def validate_tail_extension(
    result: dict[str, Any], target: dict[str, Any], start_ms: int, end_ms: int, extension_ms: int
) -> None:
    segments = result["segments"]
    index = segments.index(target)
    neighbor = segments[index + 1] if index + 1 < len(segments) else None
    if (
        not target.get("speaker_id")
        or start_ms != target["start_ms"]
        or end_ms != target["end_ms"] + extension_ms
        or not neighbor
        or neighbor.get("speaker_id")
        or neighbor["kind"] != "non_speech"
        or neighbor.get("text", "").strip()
        or neighbor["start_ms"] != target["end_ms"]
        or neighbor["end_ms"] < end_ms
    ):
        raise WorkspaceError("相邻无语音片段已变化或时长不足，请刷新后重试。", 409, "tail_extension_unavailable")


def _apply_clip_effects(
    cfg: Config, profile: dict[str, Any], models: Any, source: Path,
    steps: dict[str, bool], folder: Path,
) -> tuple[Path, dict[str, Any] | None]:
    folder.mkdir(exist_ok=True)
    current = source
    if steps["enhance"]:
        model = str(profile["enhance"].get("model") or "FRCRN_SE_16K")
        model_input, enhanced = folder / "enhance_input.wav", folder / "enhanced.wav"
        ffmpeg_utils.to_wav_mono(cfg, current, model_input, sample_rate=enhance_stage.enhance_sample_rate(model))
        enhance_stage.enhance_file(cfg, models, model_input, enhanced, model_name=model)
        current = enhanced
    if steps["sr"]:
        sr = profile["sr"]
        input_rate = int(sr.get("input_sr") or 16000)
        sr_input, upsampled = folder / "sr_input.wav", folder / "upsampled.wav"
        ffmpeg_utils.to_wav_mono(cfg, current, sr_input, sample_rate=input_rate)
        super_resolution.superresolve_file(
            cfg, models, sr_input, upsampled,
            model_name=str(sr.get("model") or "MossFormer2_SR_48K"),
            input_sr=input_rate, output_sr=int(sr.get("output_sr") or 48000),
        )
        current = upsampled
    stats = None
    if steps["loudness"]:
        normalized = folder / "normalized.wav"
        stats = loudness.normalize_segment_wav(cfg, current, normalized, kind="speech", enabled=True)
        current = normalized
    return current, stats


def _align_clip(source: Path, target: Path, duration_ms: int) -> Path:
    info = sf.info(source)
    expected = round(duration_ms * info.samplerate / 1000)
    if info.frames == expected:
        return source
    samples, rate = sf.read(source, dtype="float32")
    samples, _ = offsets.align_audio_length(samples, expected, stage="segment reprocess")
    sf.write(target, samples, rate)
    return target


def reprocess_segment_clip(
    ws: Workspace,
    cfg: Config,
    profile: dict[str, Any],
    models: Any,
    *,
    source_rel: str,
    start_ms: int,
    end_ms: int,
    audio_duration_ms: int,
    enhance: bool = True,
    asr_engine: str = "funasr",
    processing: dict[str, Any] | None = None,
    progress_cb=None,
    temp_root: Path,
) -> dict[str, Any]:
    """Recognize the selected interval and return a WAV for the output encoder."""
    asr_cfg = profile["asr"]
    enh_cfg = profile["enhance"]
    pad_ms = max(0, int(cfg.reprocess.get("context_pad_ms", 0))) if processing is None else 0
    cut_start = max(0, start_ms - pad_ms)
    cut_end = min(audio_duration_ms, end_ms + pad_ms)
    lead_pad = start_ms - cut_start
    duration_ms = end_ms - start_ms

    def _p(v: float, msg: str | None = None) -> None:
        if progress_cb:
            progress_cb(v, msg)

    _p(0.05, "切取原始音频片段")
    source = ws.resolve_existing(source_rel)
    raw_orig = temp_root / "orig_clip.wav"
    ffmpeg_utils.cut_wav(
        cfg, source, raw_orig,
        start_ms=cut_start, end_ms=cut_end,
        sample_rate=None, channels=2 if processing is None else 1,
    )
    current = raw_orig
    stats = None
    if processing is not None:
        _p(0.2, "片段预处理")
        current, stats = _apply_clip_effects(
            cfg, profile, models, raw_orig,
            {name: processing[f"pre_{name}"] for name in ("enhance", "sr", "loudness")},
            temp_root / "pre",
        )
        current = _align_clip(current, temp_root / "pre_aligned.wav", duration_ms)
    else:
        _p(0.12, "生成 16k 单声道")
        wav16 = temp_root / "clip_16k.wav"
        ffmpeg_utils.to_wav_mono(cfg, raw_orig, wav16, sample_rate=16000)
        current = wav16
    if processing is None and enhance and enh_cfg.get("enabled"):
        _p(0.2, "降噪增强")
        model_name = str(enh_cfg.get("model") or "FRCRN_SE_16K")
        out_sr = enhance_stage.enhance_sample_rate(model_name)
        if out_sr == 48000:
            wav48 = temp_root / "clip_48k.wav"
            ffmpeg_utils.to_wav_mono(cfg, raw_orig, wav48, sample_rate=48000)
            enh_in = wav48
        else:
            enh_in = current
        enh_wav = temp_root / "clip_enhanced.wav"
        enhance_stage.enhance_file(cfg, models, enh_in, enh_wav, model_name=model_name)
        # ASR always consumes 16 kHz audio
        if _wav_sr(enh_wav) != 16000:
            enh_16k = temp_root / "clip_enhanced_16k.wav"
            ffmpeg_utils.to_wav_mono(cfg, enh_wav, enh_16k, sample_rate=16000)
            current = enh_16k
        else:
            current = enh_wav
        _p(0.5, "增强完成")

    # --- ASR (moss engine: single clip via vLLM; otherwise FunASR without clustering)
    _p(0.7, "ASR 识别（不重跑说话人聚类）")
    asr_input = current
    if processing is not None and _wav_sr(current) != 16000:
        asr_input = temp_root / "asr_16k.wav"
        ffmpeg_utils.to_wav_mono(cfg, current, asr_input, sample_rate=16000)
    if asr_engine == "moss":
        from backend.pipeline import moss_asr

        _p(0.72, "MOSS 识别")
        clip_res = moss_asr.transcribe_clip_moss(cfg, asr_input, duration_ms=duration_ms)
        text = str(clip_res.get("text") or "").strip()
        confidence = None
        kind = "speech" if text else "non_speech"
    else:
        asr_model = models.funasr(profile, with_spk=False)
        generate_kwargs: dict[str, Any] = {
            "batch_size_s": int(asr_cfg.get("batch_size_s", 300)),
            "sentence_timestamp": True,
            "return_spk_res": False,
        }
        try:
            results = asr_model.generate(input=str(asr_input), **generate_kwargs)
        except Exception as exc:  # noqa: BLE001
            raise PipelineError("reprocess", f"ASR failed: {exc}") from exc
        sentences: list[dict[str, Any]] = []
        for item in results or []:
            if not isinstance(item, dict):
                continue
            if item.get("sentence_info"):
                sentences.extend(item["sentence_info"])
            elif item.get("text"):
                sentences.append({"text": item.get("text"), "start": 0, "end": 0})
        text_parts: list[str] = []
        confidences: list[float] = []
        for s in sentences:
            t = str(s.get("text") or s.get("sentence") or "").strip()
            if t:
                text_parts.append(t)
            for key in ("confidence", "score"):
                if s.get(key) is not None:
                    try:
                        confidences.append(float(s[key]))
                    except (TypeError, ValueError):
                        pass
        text = "".join(text_parts).strip()
        confidence = float(sum(confidences) / len(confidences)) if confidences else None
        if confidence is not None:
            confidence = max(0.0, min(1.0, confidence))

        # --- VAD on the clip to decide low_confidence vs non_speech when text empty
        vad_regions: list[tuple[int, int]] = []
        if not text:
            try:
                vad_regions = asr_stage.run_vad(cfg, models, profile, asr_input)
            except Exception:  # noqa: BLE001
                vad_regions = []
        threshold = float(asr_cfg.get("low_confidence_threshold", 0.5))
        if text:
            kind = "low_confidence" if (confidence is not None and confidence < threshold) else "speech"
        else:
            kind = "low_confidence" if vad_regions else "non_speech"

    if processing is not None:
        steps = remaining_steps(processing)
        assert steps is not None
        _p(0.85, "片段后处理")
        current, post_stats = _apply_clip_effects(cfg, profile, models, current, steps, temp_root / "post")
        current = _align_clip(current, temp_root / "post_aligned.wav", duration_ms)
        return {
            "text": text, "confidence": confidence, "kind": kind, "processed_wav": current,
            "loudness": post_stats or stats or {"gain_db": 0.0, "measured_lufs": None},
        }

    # Trim context padding for the legacy processing path.
    _p(0.85, "响度归一与编码")
    target_wav = temp_root / "clip_target.wav"
    clip_end_ms = max(1, end_ms - cut_start)
    if lead_pad > 0 or cut_end > end_ms:
        ffmpeg_utils.cut_wav(
            cfg, current, target_wav,
            start_ms=lead_pad, end_ms=clip_end_ms,
            sample_rate=16000, channels=1,
        )
    else:
        ffmpeg_utils.to_wav_mono(cfg, current, target_wav, sample_rate=16000)
    _p(0.9, "完成")
    return {
        "text": text,
        "confidence": confidence,
        "kind": kind,
        "processed_wav": target_wav,
        "enhanced": bool(enhance and enh_cfg.get("enabled")),
    }


def _wav_sr(path: Path) -> int:
    return int(sf.info(str(path)).samplerate)


# ---------------------------------------------------------------- boundary change


def apply_boundary_change(
    result: dict[str, Any],
    target_id: str,
    new_start: int,
    new_end: int,
    *,
    audio_duration_ms: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Update target segment bounds and repair neighbors to keep continuity.

    Returns (segments_affected_with_new_bounds, notes). Existing surviving
    segments keep their segment_id; new fillers get ids after the max suffix.
    """
    segments = result["segments"]
    notes: list[str] = []
    target = next(s for s in segments if s["segment_id"] == target_id)
    updated: list[dict[str, Any]] = []
    for seg in segments:
        if seg["segment_id"] == target_id:
            seg["start_ms"], seg["end_ms"] = new_start, new_end
            updated.append(seg)
            continue
        s, e = seg["start_ms"], seg["end_ms"]
        if e <= new_start or s >= new_end:
            continue
        # overlapping neighbor
        if s >= new_start and e <= new_end:
            # fully covered: remove
            seg["_deleted"] = True
            notes.append(f"removed neighbor {seg['segment_id']} covered by new bounds")
            continue
        if s < new_start:
            seg["end_ms"] = new_start
            seg["_changed"] = True
            updated.append(seg)
        elif e > new_end:
            seg["start_ms"] = new_end
            seg["_changed"] = True
            updated.append(seg)
    # remove deleted
    result["segments"] = [s for s in segments if not s.pop("_deleted", False)]
    segments = result["segments"]
    # find new fillers needed: uncovered zones within the new bounds? target covers [new_start,new_end)
    # neighbors trimmed may leave gaps not overlapping target: e.g., neighbor split into left/right
    # when target expanded into the middle of a neighbor: left kept [s,new_start], right kept [new_end,e]
    # -> no gap. Verify continuity and insert non_speech fillers for any remaining gaps.
    max_id = max((int(s["segment_id"].split("_")[-1]) for s in segments if s["segment_id"].split("_")[-1].isdigit()), default=0)
    next_id = max_id + 1
    new_fillers: list[dict[str, Any]] = []
    segments.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
    if not segments or segments[0]["start_ms"] > 0:
        gap_end = segments[0]["start_ms"] if segments else audio_duration_ms
        if gap_end > 0:
            new_fillers.append(_filler(0, gap_end, next_id, notes))
            next_id += 1
    for i in range(len(segments) - 1):
        a, b = segments[i], segments[i + 1]
        if b["start_ms"] > a["end_ms"]:
            new_fillers.append(_filler(a["end_ms"], b["start_ms"], next_id, notes))
            next_id += 1
        elif b["start_ms"] < a["end_ms"]:
            # overlap shouldn't happen; trim b
            b["start_ms"] = a["end_ms"]
            b["_changed"] = True
            if b["start_ms"] >= b["end_ms"]:
                segments.pop(i + 1)
    if segments and segments[-1]["end_ms"] < audio_duration_ms:
        new_fillers.append(_filler(segments[-1]["end_ms"], audio_duration_ms, next_id, notes))
        next_id += 1
    segments.extend(new_fillers)
    segments.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
    result["segments"] = segments

    affected: list[dict[str, Any]] = [s for s in segments if s.get("_changed") or s in new_fillers or s["segment_id"] == target_id]
    for seg in affected:
        seg.pop("_changed", None)
        if seg.get("_new"):
            seg.pop("_new", None)
    return affected, notes


def _filler(start_ms: int, end_ms: int, next_id: int, notes: list[str]) -> dict[str, Any]:
    sid = f"seg_{next_id:04d}"
    notes.append(f"inserted non_speech filler {sid} [{start_ms}, {end_ms})")
    return {
        "segment_id": sid,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "speaker_id": None,
        "text": "",
        "kind": "non_speech",
        "confidence": None,
        "gain_db": 0.0,
        "measured_lufs": None,
        "audio_file": splitter.audio_rel_path(None, sid),
        "file_rev": 0,
        "edited": False,
        "reprocessed": False,
        "updated_at": time.time(),
        "_new": True,
    }
