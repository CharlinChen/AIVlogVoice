"""Shared pytest fixtures: synthetic audio and a TestClient app in fake-model mode."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

TEST_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def _fake_env(tmp_path_factory):
    """Force fake models + isolated data dir for the whole test session."""
    data_dir = tmp_path_factory.mktemp("aivlog-data")
    os.environ["AIVLOG_FAKE_MODELS"] = "1"
    os.environ["AIVLOG_DATA_DIR"] = str(data_dir)
    os.environ["AIVLOG_CONFIG"] = str(TEST_ROOT / "configs" / "default.yaml")
    from backend.config import load_config

    cfg = load_config()
    from backend.config import ensure_runtime_dirs

    ensure_runtime_dirs(cfg)
    yield cfg
    # cleanup
    import shutil

    shutil.rmtree(data_dir, ignore_errors=True)


@pytest.fixture(scope="session")
def sample_wav(tmp_path_factory) -> Path:
    """8s synthetic audio: alternating tones and silence (16k mono WAV)."""
    sr = 16000
    t = np.arange(int(sr * 8.0)) / sr
    audio = np.zeros_like(t, dtype=np.float32)
    # speech-like bursts matching the fake model schedule: [0.2,2.2] and [3.2,5.4]
    for a, b in [(0.2, 2.2), (3.2, 5.4)]:
        mask = (t >= a) & (t < b)
        audio[mask] = 0.3 * np.sin(2 * np.pi * 220 * t[mask]) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t[mask]))
    p = tmp_path_factory.mktemp("audio") / "sample_8s.wav"
    sf.write(str(p), audio, sr, subtype="PCM_16")
    return p


@pytest.fixture(scope="session")
def client(_fake_env):
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from backend.processor.worker import run_main_job

    cfg = _fake_env
    app = create_app(cfg)
    # Pipeline tests patch individual processing stages in the test process.
    with TestClient(app) as c:
        task_queue = app.state.aivlog.queue
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(task_queue, "_run_main", lambda job: run_main_job(job, task_queue.ctx))
            yield c


def wait_for_task(client, task_id: str, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = client.get(f"/api/tasks/{task_id}")
        assert r.status_code == 200, r.text
        last = r.json()
        if last["status"] in {"done", "failed", "interrupted", "cancelled"}:
            return last
        time.sleep(0.1)
    raise AssertionError(f"task {task_id} did not finish in time: {last}")


def wait_for_operation(client, op_id: str, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = client.get(f"/api/operations/{op_id}")
        assert r.status_code == 200, r.text
        last = r.json()
        if last["status"] in {"done", "failed"}:
            return last
        time.sleep(0.1)
    raise AssertionError(f"operation {op_id} did not finish in time: {last}")
