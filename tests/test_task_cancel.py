import subprocess
import sys
import time

from fastapi.testclient import TestClient

from backend.services.task_queue import TaskQueue
from tests.conftest import wait_for_task


def test_force_end_running_and_queued_tasks(tmp_path, monkeypatch, sample_wav, _fake_env):
    from backend.main import create_app

    monkeypatch.setenv("AIVLOG_DATA_DIR", str(tmp_path))
    start_main_process = TaskQueue._start_main_process
    processes = []

    def start_process(task_queue, job):
        if processes:
            return start_main_process(task_queue, job)
        process = subprocess.Popen(
            [sys.executable, "-c", "import sys, time; sys.stdin.buffer.read(); time.sleep(60)"],
            stdin=subprocess.PIPE,
            start_new_session=sys.platform != "win32",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
        )
        processes.append(process)
        ws = task_queue.manager.get(job.task_id)
        task = ws.read_task()
        task["status"] = "running"
        ws.save_task(task)
        return process

    monkeypatch.setattr(TaskQueue, "_start_main_process", start_process)
    app = create_app(_fake_env)
    with TestClient(app) as client:
        def submit():
            with sample_wav.open("rb") as audio:
                response = client.post("/api/tasks", files={"file": (sample_wav.name, audio, "audio/wav")})
            assert response.status_code == 201, response.text
            return "/api/tasks/" + response.json()["task_id"]

        running = submit()
        for _ in range(100):
            if client.get(running).json()["status"] == "running":
                break
            time.sleep(0.05)
        assert client.get(running).json()["status"] == "running"
        assert processes[0].poll() is None

        queued = submit()
        assert client.get(queued).json()["status"] == "queued"
        assert client.post(queued + "/cancel").json()["status"] == "cancelled"
        assert app.state.aivlog.queue.pending_count() == 0
        assert processes[0].poll() is None

        assert client.post(running + "/cancel").json()["status"] == "cancelled"
        assert processes[0].poll() is not None
        assert client.get(running).json()["status"] == "cancelled"
        assert client.post(running + "/cancel").status_code == 200

        assert client.post(running + "/retry").status_code == 202
        assert wait_for_task(client, running.rsplit("/", 1)[-1])["status"] == "done"
        assert client.post(running + "/cancel").status_code == 409
        assert client.get(queued).json()["status"] == "cancelled"
