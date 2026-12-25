"""Workspace storage: atomic JSON IO, path safety, per-task locks (see docs/design/02 §3)."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

TASK_ID_RE = re.compile(r"^[0-9A-Za-z_\-]+$")
SEGMENT_ID_RE = re.compile(r"^[0-9A-Za-z_\-]+$")
SPEAKER_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")
EXPORT_FILE_RE = re.compile(r"^(?:export_[0-9]{8}_[0-9]{6}\.json|review_[0-9a-f]{32}\.zip)$")
OP_ID_RE = re.compile(r"^op_[0-9A-Za-z_\-]+$")
MAX_EVENTS = 100
# Multiple Workspace instances can poll the same operation while the worker
# replaces its status file. Windows can reject an open during that replacement.
_operation_io_lock = threading.Lock()


class WorkspaceError(Exception):
    def __init__(self, message: str, status_code: int = 400, code: str = "bad_request"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def validate_task_id(task_id: str) -> str:
    if not isinstance(task_id, str) or not TASK_ID_RE.match(task_id):
        raise WorkspaceError("invalid task_id", 400, "invalid_task_id")
    return task_id


def validate_segment_id(segment_id: str) -> str:
    if not isinstance(segment_id, str) or not SEGMENT_ID_RE.match(segment_id):
        raise WorkspaceError("invalid segment_id", 400, "invalid_segment_id")
    return segment_id


def validate_speaker_id(speaker_id: str | None, *, allow_none: bool = True) -> str | None:
    if speaker_id is None:
        if allow_none:
            return None
        raise WorkspaceError("invalid speaker_id", 400, "invalid_speaker_id")
    if not isinstance(speaker_id, str) or not SPEAKER_ID_RE.match(speaker_id) or speaker_id.strip() != speaker_id:
        raise WorkspaceError("invalid speaker_id", 400, "invalid_speaker_id")
    return speaker_id


def validate_export_filename(filename: str) -> str:
    if not isinstance(filename, str) or not EXPORT_FILE_RE.match(filename):
        raise WorkspaceError("invalid export filename", 400, "invalid_filename")
    return filename


def write_json_atomic(path: Path, obj: Any) -> None:
    """Atomically write JSON: temp file in same dir -> fsync -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        # On Windows another reader may briefly hold the target open; retry replace.
        for attempt in range(10):
            try:
                os.replace(tmp_name, path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except (json.JSONDecodeError, OSError):
        return default


class Workspace:
    """One task workspace rooted under data/workspaces/<task_id>/."""

    def __init__(self, root: Path, task_id: str):
        self.root = Path(root).resolve()
        self.task_id = task_id

    # -- paths ----------------------------------------------------------
    @property
    def task_path(self) -> Path:
        return self.root / "task.json"

    @property
    def result_path(self) -> Path:
        return self.root / "result.json"

    @property
    def progress_path(self) -> Path:
        return self.root / "progress.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "work" / "manifest.json"

    @property
    def original_dir(self) -> Path:
        return self.root / "original"

    @property
    def work_dir(self) -> Path:
        return self.root / "work"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def exports_dir(self) -> Path:
        return self.root / "exports"

    @property
    def operations_dir(self) -> Path:
        return self.root / "operations"

    def resolve(self, rel_path: str) -> Path:
        """Resolve a workspace-relative path; must stay inside the workspace root."""
        if not rel_path or "\x00" in rel_path:
            raise WorkspaceError("invalid path", 400, "invalid_path")
        candidate = (self.root / rel_path).resolve()
        root_s = os.path.normcase(str(self.root))
        cand_s = os.path.normcase(str(candidate))
        if cand_s != root_s and not cand_s.startswith(root_s + os.sep):
            raise WorkspaceError("path escapes workspace", 400, "invalid_path")
        return candidate

    def resolve_existing(self, rel_path: str) -> Path:
        path = self.resolve(rel_path)
        if not path.is_file():
            raise WorkspaceError("file not found", 404, "not_found")
        return path

    def rel(self, path: Path) -> str:
        """Return POSIX-style path relative to workspace root."""
        return Path(path).resolve().relative_to(self.root).as_posix()

    # -- directory bootstrap -------------------------------------------
    def init_dirs(self) -> None:
        for d in (self.root, self.original_dir, self.work_dir, self.output_dir, self.exports_dir, self.operations_dir):
            d.mkdir(parents=True, exist_ok=True)

    # -- JSON documents -------------------------------------------------
    def read_task(self, default: Any = None) -> Any:
        return read_json(self.task_path, default)

    def save_task(self, task: dict[str, Any], *, touch: bool = True) -> None:
        if touch:
            task["updated_at"] = time.time()
        write_json_atomic(self.task_path, task)

    def append_task_event(self, stage: str, event: str, detail: str = "") -> None:
        task = self.read_task()
        if not isinstance(task, dict):
            return
        events = task.setdefault("events", [])
        events.append({"time": time.time(), "stage": stage, "event": event, "detail": detail})
        if len(events) > MAX_EVENTS:
            del events[: len(events) - MAX_EVENTS]
        self.save_task(task)

    def read_result(self, default: Any = None) -> Any:
        return read_json(self.result_path, default)

    def save_result(self, result: dict[str, Any]) -> None:
        write_json_atomic(self.result_path, result)

    def read_progress(self, default: Any = None) -> Any:
        return read_json(self.progress_path, default)

    def save_progress(self, progress: dict[str, Any]) -> None:
        write_json_atomic(self.progress_path, progress)

    def read_manifest(self) -> dict[str, Any]:
        data = read_json(self.manifest_path, None)
        if not isinstance(data, dict):
            data = {"stages": {}}
        data.setdefault("stages", {})
        return data

    def save_manifest(self, manifest: dict[str, Any]) -> None:
        write_json_atomic(self.manifest_path, manifest)

    # -- operations -----------------------------------------------------
    def operation_path(self, op_id: str) -> Path:
        if not OP_ID_RE.match(op_id or ""):
            raise WorkspaceError("invalid op_id", 400, "invalid_op_id")
        return self.operations_dir / f"{op_id}.json"

    def save_operation(self, op: dict[str, Any]) -> None:
        with _operation_io_lock:
            op["updated_at"] = time.time()
            write_json_atomic(self.operation_path(op["op_id"]), op)

    def read_operation(self, op_id: str) -> dict[str, Any] | None:
        with _operation_io_lock:
            return read_json(self.operation_path(op_id), None)

    def list_operations(self) -> list[dict[str, Any]]:
        ops: list[dict[str, Any]] = []
        with _operation_io_lock:
            if self.operations_dir.is_dir():
                for p in sorted(self.operations_dir.glob("op_*.json")):
                    data = read_json(p, None)
                    if isinstance(data, dict) and data.get("op_id"):
                        ops.append(data)
        ops.sort(key=lambda o: o.get("created_at", 0))
        return ops


class WorkspaceManager:
    """Creates/loads workspaces and owns per-task re-entrant locks."""

    def __init__(self, workspaces_dir: Path):
        self.root = Path(workspaces_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.RLock] = {}
        self._guard = threading.Lock()

    def lock_for(self, task_id: str) -> threading.RLock:
        with self._guard:
            lock = self._locks.get(task_id)
            if lock is None:
                lock = threading.RLock()
                self._locks[task_id] = lock
            return lock

    def path_for(self, task_id: str) -> Path:
        validate_task_id(task_id)
        root_resolved = self.root.resolve()
        candidate = (root_resolved / task_id).resolve()
        if os.path.normcase(str(candidate)) != os.path.normcase(str(root_resolved / task_id)):
            raise WorkspaceError("invalid task workspace path", 400, "invalid_task_id")
        return candidate

    def get(self, task_id: str) -> Workspace:
        ws = Workspace(self.path_for(task_id), task_id)
        if not ws.root.is_dir():
            raise WorkspaceError("task not found", 404, "not_found")
        return ws

    def create(self, task_id: str) -> Workspace:
        path = self.path_for(task_id)
        if path.exists():
            raise WorkspaceError("workspace already exists", 409, "conflict")
        ws = Workspace(path, task_id)
        ws.init_dirs()
        return ws

    def new_task_id(self) -> str:
        base = time.strftime("%Y%m%d_%H%M%S")
        for _ in range(20):
            candidate = f"{base}_{uuid.uuid4().hex[:6]}"
            if not (self.root / candidate).exists():
                return candidate
        raise WorkspaceError("unable to allocate task_id", 500, "internal")

    def list_task_ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and TASK_ID_RE.match(p.name)
        )

    def delete(self, task_id: str) -> None:
        path = self.path_for(task_id)
        root_resolved = self.root.resolve()
        path_resolved = path.resolve()
        if os.path.normcase(str(path_resolved.parent)) != os.path.normcase(str(root_resolved)):
            raise WorkspaceError("refusing to delete outside workspaces dir", 400, "invalid_task_id")
        if path_resolved.exists():
            shutil.rmtree(path_resolved, ignore_errors=False)
        with self._guard:
            self._locks.pop(task_id, None)


# -- result validation --------------------------------------------------


def validate_result(
    result: dict[str, Any], ws: Workspace | None = None, *, audio_required_for: set[str] | None = None,
) -> list[str]:
    """Validate continuity invariants and (optionally) workspace file consistency.

    Returns a list of warning/error strings; empty means valid (see docs/design/04 §4).
    """
    issues: list[str] = []
    segments = result.get("segments")
    if not isinstance(segments, list):
        return ["segments is not a list"]
    duration = result.get("audio_duration_ms")
    if not isinstance(duration, (int, float)) or duration <= 0:
        issues.append("audio_duration_ms must be > 0")
        duration = 0
    if segments:
        if segments[0].get("start_ms") != 0:
            issues.append(f"first segment start_ms={segments[0].get('start_ms')} != 0")
        if segments[-1].get("end_ms") != duration:
            issues.append(
                f"last segment end_ms={segments[-1].get('end_ms')} != audio_duration_ms={duration}"
            )
        for i, seg in enumerate(segments):
            start, end = seg.get("start_ms"), seg.get("end_ms")
            if not isinstance(start, int) or not isinstance(end, int):
                issues.append(f"segment {seg.get('segment_id')} has non-integer bounds")
                continue
            if start >= end:
                issues.append(f"segment {seg.get('segment_id')} start_ms >= end_ms ({start} >= {end})")
            if i > 0 and start != segments[i - 1].get("end_ms"):
                issues.append(
                    f"gap/overlap between {segments[i - 1].get('segment_id')} "
                    f"({segments[i - 1].get('end_ms')}) and {seg.get('segment_id')} ({start})"
                )
    for seg in segments:
        sid = seg.get("speaker_id")
        if sid is not None and not SPEAKER_ID_RE.match(str(sid)):
            issues.append(f"segment {seg.get('segment_id')} invalid speaker_id {sid!r}")
    # speakers consistency
    speakers = result.get("speakers") or []
    speaker_ids = {s.get("speaker_id") for s in speakers}
    counts: dict[str, int] = {}
    for seg in segments:
        sid = seg.get("speaker_id")
        if sid is not None:
            counts[sid] = counts.get(sid, 0) + 1
            if speaker_ids and sid not in speaker_ids:
                issues.append(f"segment {seg.get('segment_id')} references unknown speaker {sid}")
    for spk in speakers:
        if spk.get("segment_count") != counts.get(spk.get("speaker_id"), 0):
            issues.append(
                f"speaker {spk.get('speaker_id')} segment_count={spk.get('segment_count')} "
                f"!= {counts.get(spk.get('speaker_id'), 0)}"
            )
        folder = spk.get("folder")
        if ws is not None and folder:
            try:
                ws.resolve(folder)
            except WorkspaceError:
                issues.append(f"speaker {spk.get('speaker_id')} folder escapes workspace")
    if ws is not None:
        for seg in segments:
            audio_file = seg.get("audio_file")
            if audio_file:
                try:
                    path = ws.resolve(audio_file)
                    if (audio_required_for is None or seg.get("segment_id") in audio_required_for) and not path.is_file():
                        issues.append(
                            f"segment {seg.get('segment_id')} audio_file missing: {audio_file}"
                        )
                except WorkspaceError:
                    issues.append(f"segment {seg.get('segment_id')} audio_file escapes workspace")
    return issues
