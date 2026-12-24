"""Worker jobs for whole-timeline operations."""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

from backend.pipeline import ffmpeg_utils
from backend.pipeline.options import apply_task_enhance_model, resolve_task_options
from backend.pipeline.reprocess import postprocess_segment_audio, reprocess_segment_clip
from backend.pipeline.timeline import (
    DEFAULT_SHORT_GAP_MS, OPTIMIZE, POSTPROCESS, RECLUSTER, plan_optimized_segments, propose_speakers, speaker_segments,
)
from backend.processor.worker import Job, WorkerContext, commit_rendered_result
from backend.services.speakers import recompute_speaker_counts
from backend.services.vllm_server import get_vllm_manager
from backend.services.workspace import validate_result

logger = logging.getLogger(__name__)


def run_timeline_job(job: Job, ctx: WorkerContext) -> None:
    ws = ctx.manager.get(job.task_id)
    op = ws.read_operation(job.payload["op_id"])
    if not op:
        return

    def update(**fields) -> None:
        op.update(fields)
        ws.save_operation(op)

    def progress(stage, percent, message) -> None:
        update(stage=stage, progress=round(percent, 1), message=message)

    try:
        is_recluster = op["kind"] == RECLUSTER
        with ctx.manager.lock_for(job.task_id):
            task = ws.read_task() or {}
            original = ws.read_result()
            if not original or task.get("status") != "done":
                raise ValueError("任务结果不可用。")
            issues = validate_result(original)
            if issues:
                raise ValueError(f"时间轴无效：{issues[0]}")
            update(status="running", stage="prepare", progress=2,
                   message="读取片段输出音频" if is_recluster else "准备原始录音")

        options = op.get("options") or {}
        uses_moss = options.get("asr_engine") == "moss"
        manager = get_vllm_manager(ctx.cfg)
        if uses_moss:
            manager.mark_busy(OPTIMIZE)
        try:
            with tempfile.TemporaryDirectory(prefix="timeline-", dir=ws.work_dir) as tmp:
                if is_recluster:
                    manager.stop()
                    summary = propose_speakers(ctx.cfg, ctx.models, ws, original, Path(tmp), progress)
                elif op["kind"] == POSTPROCESS:
                    if options["post_enhance"] or options["post_sr"]:
                        manager.stop()
                    summary = _postprocess_speakers(ctx, ws, task, original, op, Path(tmp), progress)
                else:
                    segments, changed = plan_optimized_segments(
                        original["segments"], short_gap_ms=op.get("short_gap_ms", DEFAULT_SHORT_GAP_MS),
                    )
                    summary = {
                        "changed_segments": len(changed),
                        "removed_segments": len(original["segments"]) - len(segments),
                    }
                    if changed:
                        source_rel = original.get("source_file") or task.get("source_path")
                        if not uses_moss:
                            manager.stop()
                        updated = {**original, "segments": segments}
                        rendered = _render_optimized(ctx, ws, task, updated, changed, options, source_rel,
                                                     Path(tmp), progress)
                        progress("commit", 97, "保存优化结果")
                        with ctx.manager.lock_for(job.task_id):
                            if ws.read_result() != original:
                                raise ValueError("片段列表已变化，请刷新后重新优化。")
                            recompute_speaker_counts(updated)
                            updated["updated_at"] = time.time()
                            commit_rendered_result(ws, original, updated, rendered)
            update(status="done", stage="done", progress=100, message="处理完成", result=summary)
        finally:
            if uses_moss:
                manager.mark_idle(OPTIMIZE)
    except Exception as exc:
        logger.exception("timeline operation %s failed for %s", op["op_id"], job.task_id)
        update(status="failed", error={"stage": op.get("stage"), "message": str(exc), "time": time.time()})


def _postprocess_speakers(ctx, ws, task, original, op, temp_root, progress):
    cfg = ctx.cfg
    profile = cfg.profile()
    apply_task_enhance_model(profile, resolve_task_options(task, profile), original)
    segments = [dict(segment) for segment in original["segments"]]
    selected = speaker_segments(segments, op.get("speaker_id"))
    if not selected:
        raise ValueError("没有可处理的说话人片段。")
    source = ws.resolve_existing(original.get("source_file") or task.get("source_path") or "")
    if source.suffix.lower() != ".wav":
        # Decode compressed uploads once so later cuts can seek directly.
        decoded = temp_root / "original.wav"
        rate = ffmpeg_utils.probe_audio(cfg, source)["source_sample_rate"]
        ffmpeg_utils.to_wav_mono(cfg, source, decoded, sample_rate=rate or 48000)
        source = decoded

    rendered = []
    for index, segment in enumerate(selected):
        progress("postprocess", 5 + 90 * index / len(selected), f"生成片段音频 {index + 1}/{len(selected)}")
        mp3 = temp_root / f"{index}.mp3"
        with tempfile.TemporaryDirectory(prefix="clip-", dir=temp_root) as tmp:
            stats = postprocess_segment_audio(cfg, profile, ctx.models, source, segment, op["options"], Path(tmp), mp3)
        now = time.time()
        segment.update(
            gain_db=stats["gain_db"], measured_lufs=stats["measured_lufs"],
            reprocessed=True, reprocessed_at=now, updated_at=now,
            file_rev=max(int(now * 1000), int(segment.get("file_rev") or 0) + 1),
        )
        rendered.append((mp3, segment))

    progress("commit", 97, "保存后处理音频")
    with ctx.manager.lock_for(ws.task_id):
        if ws.read_result() != original:
            raise ValueError("片段列表已变化，请刷新后重新后处理。")
        updated = {**original, "segments": segments, "updated_at": time.time()}
        commit_rendered_result(ws, original, updated, rendered, verify_all_audio=False)
    return {"processed_segments": len(selected)}


def _render_optimized(ctx, ws, task, result, segments, options, source_rel, temp_root, progress):
    cfg = ctx.cfg
    profile = cfg.profile()
    apply_task_enhance_model(profile, resolve_task_options(task, profile), result)
    rendered = []
    total = len(segments)
    for index, segment in enumerate(segments):
        def on_progress(fraction: float, message: str | None) -> None:
            progress("reprocess", 5 + 90 * (index + fraction) / total,
                     f"片段 {index + 1}/{total} · {message or '处理中'}")

        # Keep only the encoded clip between iterations.
        with tempfile.TemporaryDirectory(prefix="clip-", dir=temp_root) as tmp:
            clip = reprocess_segment_clip(
                ws, cfg, profile, ctx.models, source_rel=source_rel, start_ms=segment["start_ms"],
                end_ms=segment["end_ms"], audio_duration_ms=result["audio_duration_ms"],
                asr_engine=options["asr_engine"], processing=options, progress_cb=on_progress,
                temp_root=Path(tmp),
            )
            on_progress(0.95, "编码音频")
            mp3 = temp_root / f"{index}.mp3"
            ffmpeg_utils.encode_mp3(cfg, clip["processed_wav"], mp3)
            if not mp3.is_file() or not mp3.stat().st_size:
                raise RuntimeError("生成的音频文件为空。")
        now = time.time()
        segment.update(
            text=clip["text"], confidence=clip["confidence"],
            kind="low_confidence" if clip["kind"] == "non_speech" else clip["kind"],
            reprocessed=True, reprocess_options=options, reprocessed_at=now, updated_at=now,
            file_rev=max(int(now * 1000), int(segment.get("file_rev") or 0) + 1),
            **clip["loudness"],
        )
        rendered.append((mp3, segment))
    return rendered
