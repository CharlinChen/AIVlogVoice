"""Worker job dispatch: MainJob (full pipeline) and SegmentReprocessJob (per-segment)."""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from backend.config import Config
from backend.pipeline import ffmpeg_utils, splitter
from backend.pipeline.errors import PipelineError
from backend.pipeline.main_runner import active_stages, run_main_pipeline
from backend.pipeline.models import ModelCache
from backend.pipeline.options import apply_task_enhance_model, prepared_source, remaining_steps, resolve_task_options
from backend.pipeline.reprocess import (
    apply_boundary_change,
    postprocess_segment_audio,
    reprocess_segment_clip,
    validate_tail_extension,
)
from backend.services.progress import ProgressReporter
from backend.services.speakers import ensure_speaker, recompute_speaker_counts
from backend.services.vllm_server import get_vllm_manager
from backend.services.workspace import (
    Workspace,
    WorkspaceManager,
    validate_result,
)

logger = logging.getLogger(__name__)


class JobKind(str, Enum):
    MAIN = "main"
    SEGMENT_REPROCESS = "segment_reprocess"
    TIMELINE = "timeline"


@dataclass(order=True)
class Job:
    priority: int
    seq: int
    kind: JobKind = field(compare=False)
    task_id: str = field(compare=False)
    payload: dict[str, Any] = field(compare=False, default_factory=dict)
    enqueued_at: float = field(compare=False, default_factory=time.time)


class WorkerContext:
    """Shared dependencies passed to job handlers."""

    def __init__(self, cfg: Config, manager: WorkspaceManager, models: ModelCache):
        self.cfg = cfg
        self.manager = manager
        self.models = models


def run_main_job(job: Job, ctx: WorkerContext) -> None:
    cfg = ctx.cfg
    ws = ctx.manager.get(job.task_id)
    with ctx.manager.lock_for(job.task_id):
        task = ws.read_task() or {}
        task["status"] = "running"
        ws.save_task(task)
        ws.append_task_event("task", "running", "main pipeline started")
        options = resolve_task_options(task, cfg.profile())
        progress = ProgressReporter(ws, active_stages=active_stages(cfg, cfg.profile(), options))
        progress.set_status("running", "开始处理")
        engine = options["asr_engine"]
        mgr = get_vllm_manager(cfg)
        if engine == "moss":
            mgr.mark_busy("main")
        try:
            if engine != "moss":
                # free GPU memory (~6 GB on an 8 GB card) before FunASR/ClearerVoice work
                mgr.stop()
            run_main_pipeline(ws, cfg, ctx.models, progress=progress, allow_resume=True)
            task = ws.read_task() or {}
            task["status"] = "done"
            ws.save_task(task)
            ws.append_task_event("task", "done", "main pipeline finished")
        except PipelineError as exc:
            task = ws.read_task() or {}
            task["status"] = "failed"
            ws.save_task(task)
            ws.append_task_event(exc.stage, "failed", exc.message)
            logger.error("task %s failed at %s: %s", job.task_id, exc.stage, exc.message)
        except Exception as exc:  # noqa: BLE001
            logger.exception("task %s crashed", job.task_id)
            task = ws.read_task() or {}
            task["status"] = "failed"
            ws.save_task(task)
            progress.fail(progress.stage or "pipeline", str(exc))
            ws.append_task_event(progress.stage or "pipeline", "failed", str(exc))
        finally:
            if engine == "moss":
                mgr.mark_idle("main")


def run_segment_reprocess_job(job: Job, ctx: WorkerContext) -> None:
    """Reprocess a single segment from the original audio; atomic rollback on failure.

    The task lock is held only while taking the snapshot and while committing the
    result, so other segments can still be edited while models are running.
    """
    cfg = ctx.cfg
    task_id = job.task_id
    payload = job.payload
    op_id = payload["op_id"]
    segment_id = payload["segment_id"]
    ws = ctx.manager.get(task_id)

    def update_op(**kwargs: Any) -> None:
        op = ws.read_operation(op_id) or {
            "op_id": op_id,
            "task_id": task_id,
            "segment_id": segment_id,
            "kind": "segment_reprocess",
            "created_at": time.time(),
        }
        op.update(kwargs)
        ws.save_operation(op)

    def _fail(msg: str) -> None:
        update_op(status="failed", error={"stage": "reprocess", "message": msg, "time": time.time()})
        ws.append_task_event("reprocess", "failed", f"{segment_id}: {msg}")

    # ---- 1. snapshot under lock -------------------------------------
    with ctx.manager.lock_for(task_id):
        task = ws.read_task() or {}
        result = ws.read_result()
        if not isinstance(result, dict):
            update_op(status="failed", error={"stage": "load", "message": "result.json missing", "time": time.time()})
            return
        segment = next((s for s in result.get("segments") or [] if s.get("segment_id") == segment_id), None)
        if segment is None:
            update_op(status="failed", error={"stage": "load", "message": "segment not found", "time": time.time()})
            return
        original_bounds = payload.get("original_bounds")
        if original_bounds is not None and tuple(original_bounds) != (segment["start_ms"], segment["end_ms"]):
            _fail("片段边界已变化，请刷新后重新提交。")
            return
        profile = cfg.profile()
        options = resolve_task_options(task, profile)
        apply_task_enhance_model(profile, options, result)
        override = payload.get("options")
        extension = payload.get("tail_extension_ms", 0)
        steps = remaining_steps(options)
        if steps is not None:
            profile["sr"]["enabled"] = options["post_sr"]
        start_ms = int(payload.get("start_ms", segment["start_ms"]))
        end_ms = int(payload.get("end_ms", segment["end_ms"]))
        source_rel = result.get("source_file") or task.get("source_path") or ""
        if steps is not None and override is None:
            source_rel = prepared_source(options)
        audio_duration_ms = int(result.get("audio_duration_ms") or 0)
        update_op(status="running", stage="prepare", progress=2.0, start_ms=start_ms, end_ms=end_ms, error=None)
        ws.append_task_event("reprocess", "started", f"{segment_id} op={op_id} [{start_ms},{end_ms})")

    engine = (override or options)["asr_engine"]
    mgr = get_vllm_manager(cfg)
    if engine == "moss":
        mgr.mark_busy("reprocess")
    elif engine != "skip" or override["post_enhance"] or override["post_sr"]:
        # Free GPU memory before FunASR or voice enhancement work.
        mgr.stop()
    try:
        # ---- 2. heavy work outside the task lock ------------------------
        with tempfile.TemporaryDirectory(prefix=f"aivlog-reproc-{segment_id}-", dir=str(ws.work_dir)) as tmp:
            temp_root = Path(tmp)

            def on_progress(v: float, msg: str | None = None) -> None:
                stage = "encode" if v >= 0.85 else "asr" if v >= 0.7 else "enhance"
                update_op(stage=stage, progress=round(v * 100.0, 1))

            try:
                if extension:
                    validate_tail_extension(result, segment, start_ms, end_ms, extension)
                mp3_tmp = temp_root / "out.mp3"
                if engine == "skip":
                    update_op(stage="postprocess", progress=20.0)
                    clip = segment
                    loud_stats = postprocess_segment_audio(
                        cfg, profile, ctx.models, ws.resolve_existing(source_rel),
                        segment, override, temp_root, mp3_tmp,
                    )
                else:
                    clip = reprocess_segment_clip(
                        ws,
                        cfg,
                        profile,
                        ctx.models,
                        source_rel=source_rel,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        audio_duration_ms=audio_duration_ms,
                        enhance=steps is None and bool(options["enhance"])
                        and (bool(segment.get("speaker_id")) or bool(segment.get("text", "").strip())),
                        asr_engine=engine,
                        processing=override,
                        progress_cb=on_progress,
                        temp_root=temp_root,
                    )
                    update_op(stage="encode", progress=88.0)
                    if override is not None:
                        loud_stats = clip["loudness"]
                        ffmpeg_utils.encode_mp3(cfg, clip["processed_wav"], mp3_tmp)
                    elif steps is not None or segment.get("speaker_id"):
                        loud_stats = splitter.process_segment_audio(
                            cfg, ws, ctx.models, profile, ws.resolve_existing(source_rel),
                            segment_id=segment_id, start_ms=start_ms, end_ms=end_ms,
                            kind=clip["kind"], speaker_id=segment.get("speaker_id"), out_path=mp3_tmp, steps=steps,
                        )
                    else:
                        loud_stats = splitter.render_segment_audio(
                            cfg, ws, ctx.models, profile, clip["processed_wav"],
                            kind=clip["kind"], segment_id=segment_id, dst_mp3=mp3_tmp,
                        )
                if not mp3_tmp.is_file() or mp3_tmp.stat().st_size == 0:
                    raise RuntimeError("mp3 encode produced empty file")

                # ---- 3. commit under lock (re-read latest result) --------
                with ctx.manager.lock_for(task_id):
                    update_op(stage="commit", progress=95.0)
                    result = ws.read_result()
                    if not isinstance(result, dict):
                        raise PipelineError("commit", "result.json missing at commit")
                    current = next((s for s in result.get("segments") or [] if s["segment_id"] == segment_id), None)
                    if current is None:
                        raise PipelineError("commit", "segment disappeared during reprocess")
                    if extension:
                        validate_tail_extension(result, current, start_ms, end_ms, extension)
                    _commit_reprocess(
                        ws, cfg, ctx, result, segment_id=segment_id,
                        start_ms=start_ms, end_ms=end_ms, clip=clip,
                        loud_stats=loud_stats, mp3_tmp=mp3_tmp, temp_root=temp_root,
                        update_op=update_op, reprocess_options=override,
                    )
            except PipelineError as exc:
                logger.exception("segment reprocess failed: task=%s seg=%s op=%s", task_id, segment_id, op_id)
                _fail(exc.message)
            except Exception as exc:  # noqa: BLE001
                logger.exception("segment reprocess failed: task=%s seg=%s op=%s", task_id, segment_id, op_id)
                _fail(str(exc))
    finally:
        if engine == "moss":
            mgr.mark_idle("reprocess")


def _commit_reprocess(
    ws: Workspace,
    cfg: Config,
    ctx: WorkerContext,
    result: dict[str, Any],
    *,
    segment_id: str,
    start_ms: int,
    end_ms: int,
    clip: dict[str, Any],
    loud_stats: dict[str, Any],
    mp3_tmp: Path,
    temp_root: Path,
    update_op,
    reprocess_options: dict[str, Any] | None,
) -> None:
    """Apply reprocess result to result.json and workspace files with rollback support."""
    new_result = _clone_result(result)
    seg = next(s for s in new_result["segments"] if s["segment_id"] == segment_id)
    boundary_changed = (start_ms != seg["start_ms"]) or (end_ms != seg["end_ms"])
    notes: list[str] = []
    if boundary_changed:
        affected, notes = apply_boundary_change(
            new_result, segment_id, start_ms, end_ms,
            audio_duration_ms=int(new_result["audio_duration_ms"]),
        )
        new_result["timeline_notes"] = list(new_result.get("timeline_notes") or []) + notes
    else:
        affected = [seg]

    now = time.time()
    if not reprocess_options or reprocess_options["asr_engine"] != "skip":
        seg["text"] = clip["text"]
        seg["confidence"] = clip["confidence"]
        seg["kind"] = clip["kind"]
    seg["gain_db"] = loud_stats["gain_db"]
    seg["measured_lufs"] = loud_stats["measured_lufs"]
    seg["reprocessed"] = True
    if reprocess_options is not None:
        seg["reprocess_options"] = reprocess_options
    seg["reprocessed_at"] = now
    seg["updated_at"] = now
    seg["file_rev"] = int(now * 1000)

    # validate invariants before touching any live file
    pending_ids = {s["segment_id"] for s in affected} | {segment_id}
    issues = _validate_before_commit(new_result, ws, pending_segment_ids=pending_ids)
    if issues:
        raise PipelineError("validate", "; ".join(issues[:5]))

    # render affected neighbor segments' mp3 into temp files (target mp3 already at mp3_tmp)
    rendered = [(mp3_tmp, seg)]
    neighbors = [aff for aff in affected if aff["segment_id"] != segment_id]
    if neighbors:
        profile = cfg.profile()
        options = resolve_task_options(ws.read_task(), profile)
        apply_task_enhance_model(profile, options, result)
        steps = remaining_steps(options)
        if steps is not None:
            profile["sr"]["enabled"] = options["post_sr"]
            source_wav = ws.resolve_existing(prepared_source(options))
        else:
            source_wav = splitter.select_split_source(ws, cfg, _split_state_from_manifest(ws))
    for aff in neighbors:
        aff_id = aff["segment_id"]
        out_tmp = temp_root / f"{aff_id}.mp3"
        stats = splitter.process_segment_audio(
            cfg, ws, ctx.models, profile, source_wav,
            segment_id=aff_id, start_ms=aff["start_ms"], end_ms=aff["end_ms"],
            kind=aff.get("kind", "non_speech"), speaker_id=aff.get("speaker_id"),
            out_path=out_tmp, steps=steps,
        )
        aff["gain_db"] = stats["gain_db"]
        aff["measured_lufs"] = stats["measured_lufs"]
        aff["updated_at"] = now
        aff["file_rev"] = int(now * 1000)
        rendered.append((out_tmp, aff))

    for s in new_result["segments"]:
        if s.get("speaker_id"):
            ensure_speaker(new_result, s["speaker_id"])
    recompute_speaker_counts(new_result)
    new_result["updated_at"] = now

    commit_rendered_result(ws, result, new_result, rendered)
    update_op(
        status="done",
        stage="done",
        progress=100.0,
        result={
            "text": seg["text"],
            "kind": seg["kind"],
            "confidence": seg["confidence"],
            "gain_db": seg["gain_db"],
            "start_ms": seg["start_ms"],
            "end_ms": seg["end_ms"],
        },
    )
    ws.append_task_event("reprocess", "done", f"{segment_id}")


def commit_rendered_result(
    ws: Workspace, result: dict, new_result: dict, rendered: list[tuple[Path, dict]],
    *, verify_all_audio: bool = True,
) -> None:
    """Install staged audio and save the result under the task lock."""
    old_files = {s.get("audio_file") for s in result.get("segments") or []}
    # Commit with backup: copy new files next to targets, save result.json, then
    # remove backups and stale files. On any failure restore the old files and
    # leave result.json untouched.
    backups: list[tuple[Path, Path]] = []  # (dst, backup_path)
    created: list[Path] = []
    staged: list[Path] = []
    try:
        for tmp_mp3, aff in rendered:
            dst = ws.resolve(aff["audio_file"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            backup = dst.with_name(dst.name + ".bak")
            if dst.is_file():
                shutil.copyfile(dst, backup)
                backups.append((dst, backup))
            else:
                created.append(dst)
            new_tmp = dst.with_name(dst.stem + ".commit.tmp.mp3")
            staged.append(new_tmp)
            shutil.copyfile(tmp_mp3, new_tmp)
            os.replace(new_tmp, dst)
        audio_required_for = None if verify_all_audio else {segment["segment_id"] for _, segment in rendered}
        final_issues = validate_result(new_result, ws, audio_required_for=audio_required_for)
        if final_issues:
            raise PipelineError("validate", "; ".join(final_issues[:5]))
        ws.save_result(new_result)
    except Exception:
        for dst, backup in backups:
            try:
                if backup.is_file():
                    os.replace(backup, dst)
            except OSError:
                logger.exception("failed to restore backup %s", backup)
        for path in (*created, *staged):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.exception("failed to remove %s during rollback", path)
        raise
    # success: cleanup backups and files that no longer belong to any segment
    for _, backup in backups:
        try:
            if backup.is_file():
                backup.unlink()
        except OSError:
            pass
    new_files = {s.get("audio_file") for s in new_result["segments"]}
    for old in old_files:
        if old and old not in new_files:
            try:
                p = ws.resolve(old)
                if p.is_file():
                    p.unlink()
            except Exception:  # noqa: BLE001
                pass


def _clone_result(result: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(result, ensure_ascii=False))


def _validate_before_commit(result: dict[str, Any], ws: Workspace, pending_segment_ids: set[str]) -> list[str]:
    """Validate invariants while ignoring missing audio files for segments about to be rendered."""
    issues = validate_result(result, ws)
    filtered = []
    for issue in issues:
        if any(sid in issue for sid in pending_segment_ids) and "audio_file missing" in issue:
            continue
        filtered.append(issue)
    return filtered


def _split_state_from_manifest(ws: Workspace) -> dict[str, Any]:
    """Rebuild minimal state dict needed by splitter.select_split_source from disk."""
    state: dict[str, Any] = {}
    if (ws.work_dir / "audio_enhanced.wav").is_file():
        state["audio_enhanced"] = "work/audio_enhanced.wav"
    if (ws.work_dir / "audio_original_16k.wav").is_file():
        state["audio_original_16k"] = "work/audio_original_16k.wav"
    return state


if __name__ == "__main__":
    config = Config(json.load(sys.stdin.buffer))
    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    context = WorkerContext(config, WorkspaceManager(config.workspaces_dir), ModelCache(config))
    run_main_job(Job(0, 0, JobKind.MAIN, sys.argv[1]), context)
