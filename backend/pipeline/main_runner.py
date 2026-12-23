"""Main pipeline orchestration: preprocess -> enhance -> asr -> contiguity -> split -> finalize.

Upsampling to 48 kHz (MossFormer2_SR_48K) happens per segment in the split (output)
stage, not before ASR; ASR uses the 16 kHz audio.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

from backend.config import Config
from backend.pipeline import (
    asr as asr_stage,
    contiguity,
    enhance as enhance_stage,
    loudness,
    super_resolution,
    moss_asr,
    preprocess,
    splitter,
)
from backend.pipeline.errors import PipelineError
from backend.pipeline.options import (
    DEFAULT_ENHANCE_MODEL, apply_task_enhance_model, effective_enhance, prepared_source, resolve_task_options,
)
from backend.models.schemas import SCHEMA_VERSION
from backend.pipeline.models import ModelCache
from backend.services.progress import ProgressReporter
from backend.services.speakers import default_display_name
from backend.services.workspace import (
    Workspace,
    read_json,
    validate_result,
)

logger = logging.getLogger(__name__)


def active_stages(
    cfg: Config, profile: dict[str, Any], options: dict[str, Any] | None = None
) -> list[str]:
    stages: list[str] = ["preprocess"]
    if options is None:
        enh_on = bool(profile["enhance"].get("enabled"))
    else:
        enh_on = effective_enhance(profile, options)
    if enh_on:
        stages.append("enhance")
    if options and options.get("pre_sr"):
        stages.append("super_resolution")
    if options and options.get("pre_loudness"):
        stages.append("pre_loudness")
    stages += ["asr", "normalize+contiguity", "split", "finalize"]
    return stages


def _fingerprint(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _profile_snapshot(
    cfg: Config, profile: dict[str, Any], state: dict[str, Any] | None = None
) -> dict[str, Any]:
    enh = profile["enhance"]
    sr = profile["sr"]
    asr = profile["asr"]
    loud = cfg.loudness
    enc = cfg.encode
    options = (state or {}).get("options") or {}
    engine = str(options.get("asr_engine") or "funasr")
    return {
        "enhance": {
            "enabled": bool((state or {}).get("effective_enhance", enh.get("enabled"))),
            "model": enh.get("model"),
        },
        "processing": {k: v for k, v in options.items() if k.startswith(("pre_", "post_"))},
        "speaker_output": {"enabled": options.get("post_enhance", True), "model": enh.get("model") or DEFAULT_ENHANCE_MODEL},
        "sr": {
            "enabled": bool(sr.get("enabled")),
            "model": sr.get("model"),
            "output_sr": int(sr.get("output_sr") or 48000),
        },
        "asr": {
            "engine": engine,
            "model": str(asr.get("model")) if engine == "funasr" else "moss-transcribe-diarize",
            "device": str(asr.get("device")),
            "input_source": ("prepared" if options.get("pre_sr") or options.get("pre_loudness") else
                             str(asr.get("input_source") or "enhanced")
                             if (state or {}).get("effective_enhance", enh.get("enabled")) else "original"),
            "spk_mode": str(asr.get("spk_mode") or "punc_segment"),
        },
        "loudness": {
            "enabled": options.get("post_loudness", bool(loud.get("enabled", True))),
            "target_lufs": float(loud.get("target_lufs", -16)),
            "max_gain_db": float(loud.get("max_gain_db", 18)),
            "peak_limit_db": float(loud.get("peak_limit_db", -1.0)),
        },
        "encode": {
            "codec": str(enc.get("codec", "libmp3lame")),
            "lame_q": int(enc.get("lame_q", 4)),
            "sample_rate": int(enc.get("sample_rate", 48000)),
        },
    }


def _stage_fp(
    stage: str, cfg: Config, profile: dict[str, Any], options: dict[str, Any] | None = None
) -> str:
    base = {
        "stage": stage,
        "intermediate_wav": "float32",
        "enhance": profile["enhance"],
        "sr": profile["sr"],
        "asr": profile["asr"],
        "pipeline": cfg.pipeline,
        "loudness": cfg.loudness,
        "encode": cfg.encode,
        "split": cfg.split,
        "options": options or {},
    }
    if stage == "asr" and options is not None:
        base["moss"] = cfg.moss
    if stage == "split":
        base["speaker_output"] = "gain_enhance_sr_batch_v2"
        base["legacy_gain"] = cfg.moss.get("recovery", {})
    return _fingerprint(base)


def manifest_done(ws: Workspace, stage: str, fp: str, outputs: list[str]) -> bool:
    entry = ws.read_manifest()["stages"].get(stage)
    if not isinstance(entry, dict) or not entry.get("done"):
        return False
    if entry.get("fingerprint") != fp:
        return False
    for rel in entry.get("outputs") or outputs:
        try:
            if not ws.resolve(rel).exists():
                return False
        except Exception:  # noqa: BLE001
            return False
    return True


def mark_manifest(ws: Workspace, stage: str, fp: str, outputs: list[str]) -> None:
    manifest = ws.read_manifest()
    manifest["stages"][stage] = {"done": True, "fingerprint": fp, "outputs": outputs}
    ws.save_manifest(manifest)


def run_main_pipeline(
    ws: Workspace,
    cfg: Config,
    models: ModelCache,
    *,
    progress: ProgressReporter | None = None,
    allow_resume: bool = True,
) -> dict[str, Any]:
    """Execute the full main pipeline inside the task workspace. Caller holds the workspace lock."""
    profile = cfg.profile()
    task = ws.read_task() or {}
    options = resolve_task_options(task, profile)
    apply_task_enhance_model(profile, options, ws.read_result() if "enhance_model" not in options else None)
    if "pre_enhance" in options:
        profile["enhance"]["enabled"] = options["pre_enhance"]
        profile["sr"]["enabled"] = options["post_sr"]
        profile["asr"]["input_source"] = "enhanced" if options["pre_enhance"] else "original"
    enh_on = effective_enhance(profile, options)
    stages = active_stages(cfg, profile, options)
    progress = progress or ProgressReporter(ws, active_stages=stages)
    state: dict[str, Any] = {
        "profile": profile,
        "models": models,
        "timings": {},
        "timeline_notes": [],
        "options": options,
        "effective_enhance": enh_on,
    }

    def run_stage(name: str, fn) -> None:
        progress.start_stage(name)
        fn(ws, progress, cfg, state)
        progress.finish_stage(name)

    try:
        _run_preprocess_stage(ws, cfg, profile, state, progress, run_stage, allow_resume, options)
        if enh_on:
            _run_enhance_stage(ws, cfg, profile, state, progress, run_stage, allow_resume)
        if options.get("pre_sr"):
            fp = _stage_fp("super_resolution", cfg, profile, options)
            outputs = ["work/audio_superres_48k.wav"]
            if allow_resume and manifest_done(ws, "super_resolution", fp, outputs):
                progress.start_stage("super_resolution")
                state["audio_superres"] = outputs[0]
                state["sr_applied"] = True
                progress.finish_stage("super_resolution")
            else:
                run_stage("super_resolution", super_resolution.run_super_resolution)
                if state.get("sr_applied"):
                    mark_manifest(ws, "super_resolution", fp, outputs)
        if options.get("pre_loudness"):
            progress.start_stage("pre_loudness")
            source = state.get("audio_superres") or state.get("audio_enhanced") or state["audio_original_16k"]
            src = ws.resolve_existing(source)
            fp = _fingerprint([_stage_fp("pre_loudness", cfg, profile, options), src.stat().st_mtime_ns])
            outputs = ["work/audio_normalized.wav"]
            if not (allow_resume and manifest_done(ws, "pre_loudness", fp, outputs)):
                loudness.normalize_segment_wav(cfg, src, ws.resolve(outputs[0]), kind="speech", enabled=True)
                mark_manifest(ws, "pre_loudness", fp, outputs)
            progress.finish_stage("pre_loudness")
        if "pre_enhance" in options:
            state["prepared_source"] = prepared_source(options)

        engine = options["asr_engine"]
        fp_asr = _stage_fp("asr", cfg, profile, options)
        if allow_resume and manifest_done(ws, "asr", fp_asr, ["work/asr_raw.json"]):
            progress.start_stage("asr")
            state["resume_moss"] = engine == "moss"
            state["asr_raw"] = read_json(ws.work_dir / "asr_raw.json", {}) or {}
            progress.update(1.0, "复用已完成的 ASR 结果")
            progress.finish_stage("asr")
        else:
            if engine == "moss":
                run_stage("asr", moss_asr.run_moss_asr)
            else:
                run_stage("asr", asr_stage.run_asr)
            mark_manifest(ws, "asr", fp_asr, ["work/asr_raw.json"])

        # normalize + contiguity
        progress.start_stage("normalize+contiguity")
        asr_raw = state.get("asr_raw") or {}
        is_moss = engine == "moss"
        segments, notes = contiguity.build_contiguous_segments(
            asr_raw.get("sentences") or [],
            audio_duration_ms=int(state["audio_duration_ms"]),
            vad_regions=asr_raw.get("vad_regions") or [],
            # moss: use the model's own cuts (no bridging of short gaps)
            bridge_gap_ms=0 if is_moss else int(cfg.pipeline.get("bridge_gap_ms", 300)),
            min_non_speech_ms=int(cfg.pipeline.get("min_non_speech_ms", 100)),
            low_confidence_threshold=float(profile["asr"].get("low_confidence_threshold", 0.5)),
            max_segments=int(cfg.pipeline.get("max_segments", 5000)),
        )
        if is_moss:
            segments = moss_asr.recover_gaps(ws, progress, cfg, state, segments)
        contiguity.assign_segment_ids(segments)
        # acoustic boundary refinement: snap shared boundaries to nearby silence valleys
        if bool(cfg.pipeline.get("boundary_refine_enabled", True)) and not is_moss:
            try:
                from backend.pipeline import boundary_refine

                asr_input = state.get("asr_input")
                if not asr_input:
                    asr_input = ws.rel(asr_stage.select_asr_input(ws, cfg, profile, state))
                energy_path = ws.resolve_existing(asr_input)
                energy_db = boundary_refine.compute_energy_db(energy_path)
                snapped = boundary_refine.refine_boundaries(
                    segments,
                    energy_db,
                    max_shift_ms=int(cfg.pipeline.get("boundary_max_shift_ms", 350)),
                    min_depth_db=float(cfg.pipeline.get("boundary_min_depth_db", 6.0)),
                    min_segment_ms=int(cfg.pipeline.get("boundary_min_segment_ms", 120)),
                )
                if snapped:
                    notes = list(notes) + snapped
                    logger.info("boundary refine moved %d boundary(ies)", len(snapped))
            except Exception as exc:  # noqa: BLE001
                logger.warning("boundary refinement skipped: %s", exc)
        state["segments"] = segments
        state["timeline_notes"] = notes
        progress.update(1.0, f"生成 {len(segments)} 个连续片段")
        progress.finish_stage("normalize+contiguity")

        # split
        fp_split = _stage_fp("split", cfg, profile, options)
        split_outputs = [splitter.audio_rel_path(s.get("speaker_id"), s["segment_id"]) for s in segments]
        if is_moss and not cfg.fake_models:
            from backend.services.vllm_server import get_vllm_manager
            get_vllm_manager(cfg).stop_owned()
        # Check each output against its source and checkpoint even when all paths exist.
        state["split_fingerprint"] = fp_split
        state["resume_split"] = allow_resume
        run_stage("split", splitter.run_split)
        mark_manifest(ws, "split", fp_split, split_outputs)
        # finalize
        progress.start_stage("finalize")
        result = build_result(ws, cfg, profile, state)
        blocking = validate_result(result, ws)
        if blocking:
            logger.warning("result validation issues (task %s): %s", ws.task_id, blocking)
            ws.append_task_event("finalize", "validation_warning", "; ".join(blocking[:5]))
        ws.save_result(result)
        progress.update(1.0, "结果已写入 result.json")
        progress.finish_stage("finalize")
        progress.complete()
        return result
    except PipelineError as exc:
        progress.fail(exc.stage, exc.message)
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("pipeline failed for task %s", ws.task_id)
        progress.fail(progress.stage or "pipeline", str(exc))
        raise PipelineError(progress.stage or "pipeline", str(exc)) from exc


def _run_preprocess_stage(
    ws, cfg, profile, state, progress, run_stage, allow_resume, options: dict[str, Any] | None = None
) -> None:
    fp = _stage_fp("preprocess", cfg, profile, options)
    outputs = ["work/audio_original_16k.wav"]
    if allow_resume and manifest_done(ws, "preprocess", fp, outputs):
        progress.start_stage("preprocess")
        task = ws.read_task() or {}
        meta = read_json(ws.work_dir / "preprocess.json", None)
        if not isinstance(meta, dict):
            # legacy manifests without preprocess.json: re-probe the read-only original (cheap)
            from backend.pipeline import ffmpeg_utils

            source_rel = task.get("source_path")
            try:
                info = ffmpeg_utils.probe_audio(cfg, ws.resolve_existing(source_rel))
                meta = {
                    "audio_duration_ms": info["duration_ms"],
                    "audio_start_ms": info["audio_start_ms"],
                    "source_sample_rate": info["source_sample_rate"],
                    "source_channels": info["source_channels"],
                }
            except Exception:  # noqa: BLE001
                meta = {
                    "audio_duration_ms": int(task.get("duration_ms") or 0),
                    "audio_start_ms": 0,
                    "source_sample_rate": None,
                    "source_channels": None,
                }
        state["audio_duration_ms"] = int(meta.get("audio_duration_ms") or task.get("duration_ms") or 0)
        state["audio_start_ms"] = int(meta.get("audio_start_ms") or 0)
        state["source_sample_rate"] = meta.get("source_sample_rate")
        state["source_channels"] = meta.get("source_channels")
        state["filename"] = task.get("filename")
        state["source_path"] = task.get("source_path")
        state["audio_original_16k"] = "work/audio_original_16k.wav"
        if (ws.work_dir / "audio_original_48k.wav").exists():
            state["audio_original_48k"] = "work/audio_original_48k.wav"
        progress.update(1.0, "复用已完成的预处理结果")
        progress.finish_stage("preprocess")
        return
    run_stage("preprocess", preprocess.run_preprocess)
    outputs = [state["audio_original_16k"]]
    if state.get("audio_original_48k"):
        outputs.append(state["audio_original_48k"])
    mark_manifest(ws, "preprocess", fp, outputs)


def _run_enhance_stage(
    ws, cfg, profile, state, progress, run_stage, allow_resume
) -> None:
    enh = profile["enhance"]
    fp = _stage_fp("enhance", cfg, profile, state.get("options"))
    if allow_resume and manifest_done(ws, "enhance", fp, ["work/audio_enhanced.wav"]):
        progress.start_stage("enhance")
        state["audio_enhanced"] = "work/audio_enhanced.wav"
        state["enhance_sample_rate"] = enhance_stage.enhance_sample_rate(str(enh.get("model") or DEFAULT_ENHANCE_MODEL))
        progress.update(1.0, "复用已完成的增强结果")
        progress.finish_stage("enhance")
        return
    run_stage("enhance", enhance_stage.run_enhance)
    mark_manifest(ws, "enhance", fp, ["work/audio_enhanced.wav"])


def _speaker_sort_key(speaker_id: str) -> tuple[int, int | str]:
    if speaker_id.startswith("speaker_") and speaker_id[8:].isdigit():
        return (0, int(speaker_id[8:]))
    return (1, speaker_id)


def build_result(ws: Workspace, cfg: Config, profile: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    now = time.time()
    raw_segments: list[dict[str, Any]] = state["segments"]
    segments_out: list[dict[str, Any]] = []
    speakers_map: dict[str, dict[str, Any]] = {}
    for seg in raw_segments:
        sid = seg.get("speaker_id")
        audio_file = splitter.audio_rel_path(sid, seg["segment_id"])
        item = {
            "segment_id": seg["segment_id"],
            "start_ms": int(seg["start_ms"]),
            "end_ms": int(seg["end_ms"]),
            "speaker_id": sid,
            "text": seg.get("text", ""),
            "kind": seg.get("kind", "speech"),
            "confidence": seg.get("confidence"),
            "gain_db": float(seg.get("gain_db", 0.0)),
            "measured_lufs": seg.get("measured_lufs"),
            "audio_file": audio_file,
            "file_rev": int(seg.get("file_rev", int(now * 1000))),
            "edited": False,
            "reprocessed": False,
            "updated_at": now,
        }
        segments_out.append(item)
        if sid is not None:
            spk = speakers_map.setdefault(
                sid,
                {
                    "speaker_id": sid,
                    "display_name": default_display_name(sid),
                    "folder": f"output/speakers/{sid}",
                    "segment_count": 0,
                },
            )
            spk["segment_count"] += 1
    speakers = sorted(speakers_map.values(), key=lambda s: _speaker_sort_key(s["speaker_id"]))
    task = ws.read_task() or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": task.get("task_id") or ws.task_id,
        "source_file": task.get("source_path") or state.get("source_path") or "",
        "audio_duration_ms": int(state["audio_duration_ms"]),
        "source_sample_rate": state.get("source_sample_rate"),
        "source_channels": state.get("source_channels"),
        "pipeline_config": _profile_snapshot(cfg, profile, state),
        "speakers": speakers,
        "segments": segments_out,
        "timeline_notes": list(state.get("timeline_notes") or []),
        "generated_at": now,
        "updated_at": now,
    }
