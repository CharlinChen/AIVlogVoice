"""Progress reporting with weighted stages and throttled progress.json persistence (docs/design/02 §4.3)."""
from __future__ import annotations

import threading
import time
from typing import Any

from backend.services.workspace import Workspace

# stage name -> relative weight of each active stage
STAGE_WEIGHTS: dict[str, int] = {
    "preprocess": 5,
    "enhance": 30,
    "super_resolution": 30,
    "pre_loudness": 4,
    "asr": 38,
    "normalize+contiguity": 2,
    "split": 22,
    "finalize": 3,
}

STAGE_LABELS: dict[str, str] = {
    "preprocess": "预处理音频",
    "enhance": "降噪/人声增强",
    "super_resolution": "整轨超分",
    "pre_loudness": "整轨响度归一",
    "asr": "ASR 语音识别与说话人聚类",
    "normalize+contiguity": "时间轴归一化与连续化",
    "split": "片段升采样、响度归一与 MP3 编码",
    "finalize": "写入结果",
}

THROTTLE_SECONDS = 0.5

# in-memory latest progress per task_id (read by HTTP before falling back to disk)
_MEMORY: dict[str, dict[str, Any]] = {}
_MEMORY_LOCK = threading.Lock()


def get_memory_progress(task_id: str) -> dict[str, Any] | None:
    with _MEMORY_LOCK:
        data = _MEMORY.get(task_id)
        return dict(data) if data else None


def set_memory_progress(task_id: str, data: dict[str, Any]) -> None:
    with _MEMORY_LOCK:
        _MEMORY[task_id] = dict(data)


def clear_memory_progress(task_id: str) -> None:
    with _MEMORY_LOCK:
        _MEMORY.pop(task_id, None)


def stage_weight(stage: str) -> int:
    return STAGE_WEIGHTS.get(stage, 0)


def overall_percent(stage: str, stage_progress: float, active_stages: list[str] | None = None) -> float:
    """Compute overall percent given the active (non-skipped) stages."""
    names = active_stages or list(STAGE_WEIGHTS.keys())
    total = sum(stage_weight(s) for s in names) or 1
    done = 0.0
    for name in names:
        if name == stage:
            done += stage_weight(name) * max(0.0, min(1.0, stage_progress))
            break
        done += stage_weight(name)
    return round(done / total * 100.0, 1)


class ProgressReporter:
    """Per-task progress reporter; keeps latest state in memory and writes throttled."""

    def __init__(self, ws: Workspace, active_stages: list[str] | None = None):
        self.ws = ws
        self.active_stages = active_stages or list(STAGE_WEIGHTS.keys())
        self.stage: str | None = None
        self.stage_index = 0
        self.stage_count = len(self.active_stages)
        self.stage_progress = 0.0
        self.overall = 0.0
        self.message = ""
        self.status = "running"
        self.error: dict[str, Any] | None = None
        self._last_write = 0.0
        self._lock = threading.RLock()

    # -- stage lifecycle ------------------------------------------------
    def start_stage(self, stage: str, message: str | None = None) -> None:
        with self._lock:
            self.stage = stage
            if stage in self.active_stages:
                self.stage_index = self.active_stages.index(stage)
            self.stage_progress = 0.0
            self.overall = overall_percent(stage, 0.0, self.active_stages)
            self.message = message or STAGE_LABELS.get(stage, stage)
            self.status = "running"
        self._persist(force=True)

    def update(self, progress: float, message: str | None = None) -> None:
        with self._lock:
            self.stage_progress = max(0.0, min(1.0, progress))
            if self.stage:
                self.overall = overall_percent(self.stage, self.stage_progress, self.active_stages)
            if message is not None:
                self.message = message
            elif self.stage:
                label = STAGE_LABELS.get(self.stage, self.stage)
                self.message = f"{label} ({int(self.stage_progress * 100)}%)"
        self._persist()

    def finish_stage(self, stage: str | None = None) -> None:
        with self._lock:
            if stage is None or self.stage == stage:
                self.stage_progress = 1.0
            if self.stage:
                self.overall = overall_percent(
                    self.stage, max(self.stage_progress, 1.0) if stage is None else self.stage_progress,
                    self.active_stages,
                )
            # advance overall to end of current stage
            if self.stage:
                self.overall = overall_percent(self.stage, 1.0, self.active_stages)
        self._persist(force=True)

    def complete(self) -> None:
        with self._lock:
            self.status = "done"
            self.overall = 100.0
            self.stage_progress = 1.0
            self.message = "处理完成"
        self._persist(force=True)

    def fail(self, stage: str | None, error: str, message: str | None = None) -> None:
        with self._lock:
            self.status = "failed"
            self.error = {"stage": stage or self.stage, "message": error, "time": time.time()}
            self.message = message or f"处理失败: {error}"
        self._persist(force=True)

    def mark_interrupted(self, reason: str = "server_restart") -> None:
        with self._lock:
            self.status = "interrupted"
            self.error = {"stage": self.stage, "message": reason, "time": time.time()}
            self.message = "服务重启，任务中断，可重试"
        self._persist(force=True)

    def set_status(self, status: str, message: str | None = None) -> None:
        with self._lock:
            self.status = status
            if message is not None:
                self.message = message
        self._persist(force=True)

    # -- serialization --------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self.status,
                "stage": self.stage,
                "stage_index": self.stage_index,
                "stage_count": self.stage_count,
                "stage_progress": round(self.stage_progress, 4),
                "overall_percent": self.overall,
                "message": self.message,
                "error": self.error,
                "updated_at": time.time(),
            }

    def _persist(self, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._last_write) < THROTTLE_SECONDS:
                return
            self._last_write = now
            data = self.to_dict()
            set_memory_progress(self.ws.task_id, data)
        try:
            self.ws.save_progress(data)
        except OSError:
            pass


class NullProgress:
    """No-op progress reporter for operation jobs."""

    def start_stage(self, *args: Any, **kwargs: Any) -> None:  # noqa: D401
        pass

    def update(self, *args: Any, **kwargs: Any) -> None:
        pass

    def finish_stage(self, *args: Any, **kwargs: Any) -> None:
        pass
