"""vLLM subprocess lifecycle for the MOSS-ASR engine (docs/design/06 §3).

Rules:
- started on demand when a MOSS task (main pipeline or reprocess) needs it;
- releases its GPU memory before the main pipeline starts post-processing;
- stopped manually via ``POST /api/moss/stop`` (async) or automatically before a
  FunASR job starts (must free the ~6 GB of GPU memory on an 8 GB card);
- a small state file under ``<data_dir>/vllm_server.json`` lets a restart
  reconcile with (or kill) a server left behind by a previous backend process.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from backend.config import Config, PROJECT_ROOT
from backend.services.workspace import read_json, write_json_atomic

logger = logging.getLogger(__name__)

STATE_STOPPED = "stopped"
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_STOPPING = "stopping"


class MossServerError(RuntimeError):
    """Raised when the vLLM server cannot be started."""

    def __init__(self, message: str, code: str = "moss_start_failed"):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------- helpers


def _which(name: str) -> str | None:
    import shutil

    return shutil.which(name)


def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform.startswith("win"):
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True, text=True, timeout=10,
            ).stdout
            return str(int(pid)) in (out or "")
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _vllm_section(cfg: Config) -> dict[str, Any]:
    moss = cfg.moss or {}
    vllm = moss.get("vllm")
    return vllm if isinstance(vllm, dict) else {}


def _vllm_bin(cfg: Config) -> str:
    configured = _vllm_section(cfg).get("bin")
    if configured:
        return str(configured)
    if sys.platform.startswith("win"):
        return str(Path(sys.prefix) / "Scripts" / "vllm.exe")
    return str(Path(sys.prefix) / "bin" / "vllm")


def _model_dir(cfg: Config) -> Path:
    raw = str(_vllm_section(cfg).get("model_dir") or "./data/models/moss-transcribe-diarize")
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.resolve()


def _cudart_path(cfg: Config) -> str | None:
    configured = _vllm_section(cfg).get("cudart_path")
    if configured:
        return str(configured)
    if not sys.platform.startswith("win"):
        return None
    import site

    candidates: list[Path] = []
    try:
        for sp in site.getsitepackages():
            base = Path(sp)
            candidates.append(base / "nvidia" / "cu13" / "bin" / "x86_64" / "cudart64_13.dll")
            candidates.append(base / "torch" / "lib" / "cudart64_13.dll")
    except Exception:  # noqa: BLE001
        pass
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def moss_available(cfg: Config) -> tuple[bool, str]:
    """Whether the MOSS engine can run here (fake mode always yes)."""
    if cfg.fake_models:
        return True, ""
    reasons: list[str] = []
    vllm_bin = _vllm_bin(cfg)
    if not Path(vllm_bin).is_file() and _which(vllm_bin) is None:
        reasons.append(f"vllm executable not found: {vllm_bin}")
    if not (_model_dir(cfg) / "config.json").is_file():
        reasons.append(f"MOSS model not found: {_model_dir(cfg)}")
    return (not reasons), "; ".join(reasons)


# ---------------------------------------------------------------- manager


class VllmServerManager:
    """Process-wide manager for the vLLM ``vllm serve`` child (MOSS model)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._state = STATE_STOPPED
        self._error: dict[str, Any] | None = None
        self._last_pid: int | None = None
        self._busy: dict[str, int] = {"main": 0, "reprocess": 0}
        self._stop_thread: threading.Thread | None = None
        self._reconcile_on_start()

    # ------------------------------------------------------------------ config
    @property
    def base_url(self) -> str:
        return str(_vllm_section(self.cfg).get("base_url") or "http://127.0.0.1:8898").rstrip("/")

    @property
    def served_model(self) -> str:
        return str(_vllm_section(self.cfg).get("served_model_name") or "moss-transcribe-diarize")

    @property
    def state_file(self) -> Path:
        return self.cfg.data_dir / "vllm_server.json"

    @property
    def log_path(self) -> Path:
        return self.cfg.logs_dir / "vllm.log"

    def _port(self) -> int:
        try:
            return int(self.base_url.rsplit(":", 1)[-1].split("/")[0])
        except ValueError:
            return 8898

    def _server_args(self) -> list[str]:
        vllm = _vllm_section(self.cfg)
        limit = {"audio": {"count": 1, "length": int(vllm.get("audio_limit_samples", 160000))}}
        return [
            _vllm_bin(self.cfg),
            "serve",
            str(_model_dir(self.cfg)),
            "--served-model-name",
            self.served_model,
            "--trust-remote-code",
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port()),
            "--max-model-len",
            str(int(vllm.get("max_model_len", 16384))),
            "--gpu-memory-utilization",
            str(float(vllm.get("gpu_memory_utilization", 0.55))),
            "--max-num-seqs",
            str(int(vllm.get("max_num_seqs", 1))),
            "--limit-mm-per-prompt",
            json.dumps(limit, separators=(",", ":")),
        ]

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        if sys.platform.startswith("win"):
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            cudart = _cudart_path(self.cfg)
            if cudart:
                env["VLLM_CUDART_SO_PATH"] = cudart
        return env

    # ------------------------------------------------------------------ state file
    def _save_state_file(self) -> None:
        pid = self._proc.pid if self._proc is not None else self._last_pid
        try:
            write_json_atomic(
                self.state_file,
                {
                    "pid": pid,
                    "base_url": self.base_url,
                    "served_model": self.served_model,
                    "started_at": time.time(),
                },
            )
        except OSError as exc:
            logger.warning("failed to persist vllm server state: %s", exc)

    def _clear_state_file(self) -> None:
        try:
            self.state_file.unlink()
        except OSError:
            pass

    def _reconcile_on_start(self) -> None:
        rec = read_json(self.state_file, None)
        if not isinstance(rec, dict):
            return
        pid = rec.get("pid")
        if isinstance(pid, int) and _pid_alive(pid) and self._health_ok(timeout=2.0):
            self._last_pid = pid
            self._state = STATE_RUNNING
            logger.info("reconciled with running vLLM server pid=%s url=%s", pid, self.base_url)
            return
        # stale record: kill the leftover process tree (if any) and clear
        if isinstance(pid, int) and _pid_alive(pid):
            self._kill_tree(pid, force=True)
        self._last_pid = None
        self._state = STATE_STOPPED
        self._clear_state_file()

    # ------------------------------------------------------------------ health
    def _health_ok(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=timeout) as resp:  # noqa: S310
                return 200 <= int(resp.status) < 300
        except Exception:  # noqa: BLE001
            return False

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                # child died outside our control
                if self._state == STATE_RUNNING:
                    logger.warning("vLLM server pid=%s exited unexpectedly (code=%s)", self._proc.pid, self._proc.returncode)
                    self._error = {"code": "moss_exited", "message": f"vLLM server exited (code {self._proc.returncode})"}
                self._proc = None
                self._last_pid = None
                if self._state != STATE_STOPPING:
                    self._state = STATE_STOPPED
                    self._clear_state_file()
            pid: int | None = None
            if self._proc is not None and self._proc.poll() is None:
                pid = self._proc.pid
            elif self._state == STATE_RUNNING:
                pid = self._last_pid
            elif self._state == STATE_STOPPED and self._busy["main"]:
                # The main task runs in a child with its own manager.
                record = read_json(self.state_file, None)
                worker_pid = record.get("pid") if isinstance(record, dict) else None
                if isinstance(worker_pid, int):
                    return {
                        "state": STATE_RUNNING if self._health_ok(timeout=0.2) else STATE_STARTING,
                        "base_url": self.base_url,
                        "pid": worker_pid,
                        "model": self.served_model,
                        "error": None,
                    }
            return {
                "state": self._state,
                "base_url": self.base_url,
                "pid": pid,
                "model": self.served_model,
                "error": dict(self._error) if self._error else None,
            }

    # ------------------------------------------------------------------ start
    def ensure_running(self, timeout: float | None = None) -> str:
        """Make sure the vLLM server is up and healthy; returns its base URL.

        Raises MossServerError if it cannot be started within ``timeout`` seconds
        (default ``moss.vllm.startup_timeout_s``).
        """
        proc: subprocess.Popen[bytes] | None = None
        while True:
            with self._lock:
                if self._state == STATE_STOPPING:
                    stop_thread = self._stop_thread
                else:
                    stop_thread = None
                if stop_thread is None:
                    break
            # a manual stop is in progress: wait for it to finish before starting
            stop_thread.join(timeout=35.0)

        with self._lock:
            if self._state == STATE_RUNNING:
                if self._proc is not None and self._proc.poll() is None:
                    return self.base_url
                if self._health_ok(timeout=1.0):
                    # external server or reconciled pid
                    return self.base_url
                # process gone: fall through to relaunch
                self._proc = None
                self._last_pid = None
                self._state = STATE_STOPPED
            if self._state == STATE_STARTING and self._proc is not None:
                proc = self._proc
            else:
                if self._state == STATE_STOPPED and self._health_ok(timeout=1.0):
                    # an externally started server already answers on our URL
                    self._state = STATE_RUNNING
                    self._error = None
                    return self.base_url
                proc = self._launch_locked()

        wait_s = float(timeout if timeout is not None else _vllm_section(self.cfg).get("startup_timeout_s", 300))
        ok = self._wait_health(wait_s, 1.0, proc=proc)
        with self._lock:
            if self._proc is proc and proc is not None and proc.poll() is not None:
                # the child exited while waiting
                self._proc = None
                self._last_pid = None
                self._state = STATE_STOPPED
                self._error = {
                    "code": "moss_start_failed",
                    "message": f"vLLM server exited during startup (code {proc.returncode}); see {self.log_path}",
                }
                self._clear_state_file()
                raise MossServerError(self._error["message"], "moss_start_failed")
        if ok:
            with self._lock:
                self._state = STATE_RUNNING
                self._error = None
                self._save_state_file()
            logger.info("vLLM server ready pid=%s url=%s", proc.pid if proc else None, self.base_url)
            return self.base_url

        # timed out: kill the half-started server
        pid = proc.pid if proc is not None else None
        message = f"vLLM server did not become ready within {wait_s:.0f}s (log: {self.log_path})"
        logger.error(message)
        with self._lock:
            self._error = {"code": "moss_start_failed", "message": message}
            self._state = STATE_STOPPING
        if pid is not None:
            self._kill_tree(pid, force=True)
        with self._lock:
            self._proc = None
            self._last_pid = None
            self._state = STATE_STOPPED
            self._clear_state_file()
        raise MossServerError(message, "moss_start_failed")

    def _launch_locked(self) -> subprocess.Popen[bytes]:
        """Launch ``vllm serve`` (caller holds the lock)."""
        self._error = None
        available, reason = moss_available(self.cfg)
        if not available:
            self._error = {"code": "moss_start_failed", "message": reason}
            raise MossServerError(reason, "moss_start_failed")
        self._state = STATE_STARTING
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stderr": subprocess.STDOUT,
            "env": self._env(),
            "cwd": str(PROJECT_ROOT),
        }
        if sys.platform.startswith("win"):
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                subprocess, "CREATE_NO_WINDOW", 0
            )
        else:
            kwargs["start_new_session"] = True
        try:
            log_file = open(self.log_path, "ab")
            try:
                with log_file:
                    proc = subprocess.Popen(self._server_args(), stdout=log_file, **kwargs)  # noqa: S603
            finally:
                pass
        except Exception as exc:  # noqa: BLE001
            self._state = STATE_STOPPED
            self._error = {"code": "moss_start_failed", "message": str(exc)}
            raise MossServerError(f"failed to launch vLLM: {exc}", "moss_start_failed") from exc
        self._proc = proc
        self._last_pid = proc.pid
        self._save_state_file()
        logger.info("launched vLLM server pid=%s", proc.pid)
        return proc

    def _wait_health(self, timeout_s: float, interval_s: float, *, proc: subprocess.Popen[bytes] | None) -> bool:
        deadline = time.time() + max(0.0, timeout_s)
        while time.time() < deadline:
            if proc is not None and proc.poll() is not None:
                return False
            if self._health_ok(timeout=1.0):
                return True
            time.sleep(interval_s)
        return self._health_ok(timeout=1.0)

    # ------------------------------------------------------------------ stop
    def request_stop(self) -> dict[str, Any]:
        """Begin an asynchronous stop (API); returns current status snapshot."""
        with self._lock:
            if self._state in {STATE_STOPPED, STATE_STOPPING}:
                return self.status()
            self._state = STATE_STOPPING
            thread = threading.Thread(target=self._do_stop, kwargs={"timeout": 20.0}, daemon=True, name="aivlog-vllm-stop")
            self._stop_thread = thread
            thread.start()
        return {"state": STATE_STOPPING, "base_url": self.base_url, "pid": None, "model": self.served_model, "error": None}

    def stop(self, timeout: float = 20.0) -> None:
        """Synchronously stop the server (worker thread before FunASR jobs)."""
        with self._lock:
            thread = self._stop_thread
            if self._state == STATE_STOPPED and thread is None:
                self._clear_state_file()
                return
            self._state = STATE_STOPPING
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout + 10.0)
            return
        self._do_stop(timeout=timeout)

    def _do_stop(self, timeout: float = 20.0) -> None:
        pid: int | None = None
        try:
            with self._lock:
                if self._proc is not None:
                    pid = self._proc.pid
                elif self._last_pid is not None:
                    pid = self._last_pid
                else:
                    rec = read_json(self.state_file, None)
                    if isinstance(rec, dict) and isinstance(rec.get("pid"), int):
                        pid = rec["pid"]
            if pid is not None and _pid_alive(int(pid)):
                self._kill_tree(int(pid))
                deadline = time.time() + max(1.0, timeout)
                while time.time() < deadline and _pid_alive(int(pid)):
                    time.sleep(0.2)
                if _pid_alive(int(pid)):
                    self._kill_tree(int(pid), force=True)
                    time.sleep(0.3)
            logger.info("vLLM server stopped (pid=%s)", pid)
        except Exception:  # noqa: BLE001
            logger.exception("error while stopping vLLM server")
        finally:
            with self._lock:
                self._proc = None
                self._last_pid = None
                self._state = STATE_STOPPED
                self._error = None
                self._clear_state_file()
                if self._stop_thread is threading.current_thread():
                    self._stop_thread = None

    def stop_owned(self) -> None:
        """Free VRAM after ASR. Leave a separately managed endpoint alone."""
        with self._lock:
            if self._busy.get("main", 0) > 1 or any(n for k, n in self._busy.items() if k != "main"):
                return
            owned = ((self._proc is not None and self._proc.poll() is None)
                     or (self._last_pid is not None and self._health_ok(timeout=1.0)))
        if owned:
            self.stop()

    def stop_if_running(self) -> None:
        """Stop the server if anything is running/starting (before FunASR jobs)."""
        with self._lock:
            state = self._state
            has_proc = self._proc is not None and self._proc.poll() is None
            last_pid = self._last_pid
        rec = read_json(self.state_file, None)
        disk_pid = rec.get("pid") if isinstance(rec, dict) else None
        if state in {STATE_RUNNING, STATE_STARTING, STATE_STOPPING} or has_proc or (
            isinstance(last_pid, int) and _pid_alive(last_pid)
        ) or (isinstance(disk_pid, int) and _pid_alive(disk_pid)):
            self.stop()
            # belt and braces: kill any pid recorded on disk that may not be tracked
            if isinstance(disk_pid, int) and _pid_alive(disk_pid):
                self._kill_tree(disk_pid, force=True)

    def _kill_tree(self, pid: int, *, force: bool = False) -> None:
        if sys.platform.startswith("win"):
            # Windows console-less children (CREATE_NO_WINDOW) do not react to
            # the graceful WM_CLOSE of `taskkill` without /F, so always force-kill
            # the tree (the vllm serve process and its EngineCore children).
            args = ["taskkill", "/PID", str(int(pid)), "/T", "/F"]
            try:
                subprocess.run(args, capture_output=True, timeout=30)
            except Exception as exc:  # noqa: BLE001
                logger.warning("taskkill failed for pid %s: %s", pid, exc)
            return
        sig = signal.SIGKILL if force else signal.SIGTERM
        try:
            os.killpg(os.getpgid(int(pid)), sig)
        except ProcessLookupError:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("killpg failed for pid %s: %s", pid, exc)
            try:
                os.kill(int(pid), sig)
            except OSError:
                pass

    # ------------------------------------------------------------------ busy tracking
    def mark_busy(self, kind: str) -> None:
        with self._lock:
            self._busy[kind] = self._busy.get(kind, 0) + 1

    def mark_idle(self, kind: str) -> None:
        with self._lock:
            self._busy[kind] = max(0, self._busy.get(kind, 0) - 1)

    def is_busy(self) -> bool:
        with self._lock:
            return any(v > 0 for v in self._busy.values())


# ---------------------------------------------------------------- singleton

_MANAGER: VllmServerManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_vllm_manager(cfg: Config) -> VllmServerManager:
    """Process-wide manager (one per running config)."""
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None or _MANAGER.cfg is not cfg:
            _MANAGER = VllmServerManager(cfg)
        return _MANAGER


def reset_vllm_manager() -> None:
    """Drop the singleton (tests)."""
    global _MANAGER
    with _MANAGER_LOCK:
        _MANAGER = None
