import json
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

from tests.conftest import wait_for_operation, wait_for_task


def _upload(client, sample_wav: Path, name: str = "sample_8s.wav"):
    with open(sample_wav, "rb") as f:
        r = client.post("/api/tasks", files={"file": (name, f, "audio/wav")})
    return r


def _create_done_task(client, sample_wav: Path):
    r = _upload(client, sample_wav)
    assert r.status_code == 201, r.text
    body = r.json()
    tid = body["task_id"]
    detail = wait_for_task(client, tid)
    assert detail["status"] == "done", detail
    return tid


def test_config_endpoint(client):
    r = client.get("/api/config")
    assert r.status_code == 200
    cfg = r.json()
    assert cfg["model_profile"] == "default"
    assert cfg["profile"]["asr"]["model"] == "paraformer-zh"
    assert cfg["limits"]["max_upload_mb"] > 0


def test_upload_and_full_pipeline_fake(client, sample_wav):
    tid = _create_done_task(client, sample_wav)
    # task list contains it
    r = client.get("/api/tasks")
    assert r.status_code == 200
    assert any(t["task_id"] == tid for t in r.json())
    # detail
    d = client.get(f"/api/tasks/{tid}").json()
    assert d["status"] == "done" and d["duration_ms"] == 8000
    assert abs(d["overall_percent"] - 100.0) < 1e-6
    # result
    res = client.get(f"/api/tasks/{tid}/result").json()
    assert res["schema_version"] == 1
    assert res["audio_duration_ms"] == 8000
    assert res["task_id"] == tid
    segs = res["segments"]
    assert len(segs) >= 4
    # continuity invariants
    assert segs[0]["start_ms"] == 0 and segs[-1]["end_ms"] == 8000
    for a, b in zip(segs, segs[1:]):
        assert a["end_ms"] == b["start_ms"]
        assert a["start_ms"] < a["end_ms"]
    # kinds present & speaker dirs
    kinds = {s["kind"] for s in segs}
    assert "speech" in kinds
    assert all(s["audio_url"].startswith(f"/api/tasks/{tid}/segments/{s['segment_id']}/audio?v=") for s in segs)
    speakers = {s["speaker_id"] for s in segs if s["speaker_id"]}
    assert speakers == {"speaker_0", "speaker_1"}
    for s in segs:
        if s["speaker_id"]:
            assert s["audio_file"] == f"output/speakers/{s['speaker_id']}/{s['segment_id']}.mp3"
        else:
            assert s["audio_file"] == f"output/non_speech/{s['segment_id']}.mp3"
        # audio file exists & playable
        a = client.get(s["audio_url"])
        assert a.status_code == 200
        assert a.headers["content-type"].startswith("audio/mpeg")
        assert len(a.content) > 100
    # speakers endpoint
    sp = client.get(f"/api/tasks/{tid}/speakers").json()
    assert {s["speaker_id"] for s in sp} == {"speaker_0", "speaker_1"}
    assert all(s["segment_count"] > 0 for s in sp)


def test_range_request_support(client, sample_wav):
    tid = _create_done_task(client, sample_wav)
    res = client.get(f"/api/tasks/{tid}/result").json()
    seg = res["segments"][0]
    r = client.get(seg["audio_url"], headers={"Range": "bytes=0-99"})
    assert r.status_code in (206, 200)
    if r.status_code == 206:
        assert len(r.content) == 100
        assert "content-range" in {k.lower() for k in r.headers.keys()}


def test_original_audio_preview_matches_saved_segment_and_supports_seeking(client, sample_wav, tmp_path):
    mono, rate = sf.read(sample_wav, dtype="float32")
    stereo = np.column_stack((mono, mono * -0.5))
    upload = tmp_path / "stereo.wav"
    sf.write(upload, stereo, rate, subtype="FLOAT")
    tid = _create_done_task(client, upload)
    result = client.get(f"/api/tasks/{tid}/result").json()
    seg = next(s for s in result["segments"] if s["kind"] == "speech")
    url = f"/api/tasks/{tid}/segments/{seg['segment_id']}/original-audio"
    ws = client.app.state.aivlog.manager.get(tid)
    cache = ws.work_dir / "original-preview"
    assert not cache.exists()

    response = client.get(url).raise_for_status()
    assert response.headers["content-type"] == "audio/wav"
    actual, actual_rate = sf.read(BytesIO(response.content), dtype="float32")
    assert actual_rate == rate
    start, end = (seg[key] * rate // 1000 for key in ("start_ms", "end_ms"))
    np.testing.assert_array_equal(actual, stereo[start:end])
    cached, = cache.glob("*.wav")
    assert not list(cache.glob("cut-*"))
    mtime = cached.stat().st_mtime_ns
    partial = client.get(url, headers={"Range": "bytes=64-127"})
    assert partial.status_code == 206
    assert partial.content == response.content[64:128]
    assert cached.stat().st_mtime_ns == mtime


def test_patch_segment_text_and_speaker_moves_file(client, sample_wav):
    tid = _create_done_task(client, sample_wav)
    res = client.get(f"/api/tasks/{tid}/result").json()
    seg = next(s for s in res["segments"] if s["speaker_id"] == "speaker_0")
    sid = seg["segment_id"]
    # edit text
    r = client.patch(f"/api/tasks/{tid}/segments/{sid}", json={"text": "修改后的文本"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["text"] == "修改后的文本" and body["edited"] is True
    # change speaker to speaker_1 (moves mp3)
    r2 = client.patch(f"/api/tasks/{tid}/segments/{sid}", json={"speaker_id": "speaker_1"})
    assert r2.status_code == 200, r2.text
    b2 = r2.json()
    assert b2["speaker_id"] == "speaker_1"
    assert b2["audio_file"] == f"output/speakers/speaker_1/{sid}.mp3"
    # new audio playable from new location
    a = client.get(b2["audio_url"])
    assert a.status_code == 200 and len(a.content) > 100
    # persisted
    res2 = client.get(f"/api/tasks/{tid}/result").json()
    seg2 = next(s for s in res2["segments"] if s["segment_id"] == sid)
    assert seg2["text"] == "修改后的文本" and seg2["speaker_id"] == "speaker_1"
    # old file removed
    assert not (client.app.state.aivlog.manager.get(tid).root / seg["audio_file"]).exists()
    # invalid speaker id rejected
    bad = client.patch(f"/api/tasks/{tid}/segments/{sid}", json={"speaker_id": "bad id!"})
    assert bad.status_code == 400


def test_patch_none_speaker_moves_to_non_speech(client, sample_wav):
    tid = _create_done_task(client, sample_wav)
    res = client.get(f"/api/tasks/{tid}/result").json()
    seg = next(s for s in res["segments"] if s["speaker_id"] == "speaker_0")
    r = client.patch(f"/api/tasks/{tid}/segments/{seg['segment_id']}", json={"speaker_id": None})
    assert r.status_code == 200
    body = r.json()
    assert body["speaker_id"] is None
    assert body["audio_file"] == f"output/non_speech/{seg['segment_id']}.mp3"
    assert client.get(body["audio_url"]).status_code == 200


def test_reprocess_flow_and_result(client, sample_wav):
    tid = _create_done_task(client, sample_wav)
    res = client.get(f"/api/tasks/{tid}/result").json()
    seg = next(s for s in res["segments"] if s["kind"] == "speech")
    sid = seg["segment_id"]
    before_rev = seg["file_rev"]
    r = client.post(f"/api/tasks/{tid}/segments/{sid}/reprocess", json={})
    assert r.status_code == 202, r.text
    op_id = r.json()["op_id"]
    # concurrent request refused while active (may complete fast; check op state)
    op = wait_for_operation(client, op_id)
    assert op["status"] == "done", op
    assert op["result"]["kind"] in {"speech", "low_confidence"}
    # segment updated
    seg_after = client.get(f"/api/tasks/{tid}/segments/{sid}").json()
    assert seg_after["reprocessed"] is True
    assert seg_after["file_rev"] > before_rev
    assert seg_after["speaker_id"] == seg["speaker_id"]  # speaker preserved (no re-clustering)
    assert client.get(seg_after["audio_url"]).status_code == 200
    # other segments unchanged
    res_after = client.get(f"/api/tasks/{tid}/result").json()
    others_before = {s["segment_id"]: (s["text"], s["file_rev"]) for s in res["segments"] if s["segment_id"] != sid}
    others_after = {s["segment_id"]: (s["text"], s["file_rev"]) for s in res_after["segments"] if s["segment_id"] != sid}
    assert others_before == others_after


def test_reprocess_bounds_validation(client, sample_wav):
    tid = _create_done_task(client, sample_wav)
    res = client.get(f"/api/tasks/{tid}/result").json()
    seg = next(s for s in res["segments"] if s["kind"] == "speech")
    sid = seg["segment_id"]
    # invalid: end <= start
    r = client.post(f"/api/tasks/{tid}/segments/{sid}/reprocess", json={"start_ms": 1000, "end_ms": 500})
    assert r.status_code == 400
    # invalid: exceeds expansion
    r2 = client.post(
        f"/api/tasks/{tid}/segments/{sid}/reprocess",
        json={"start_ms": 0, "end_ms": seg["end_ms"] + 6000},
    )
    assert r2.status_code == 400
    # invalid: out of duration
    r3 = client.post(f"/api/tasks/{tid}/segments/{sid}/reprocess", json={"start_ms": 0, "end_ms": 999999})
    assert r3.status_code == 400


def test_reprocess_boundary_change_keeps_contiguity(client, sample_wav):
    tid = _create_done_task(client, sample_wav)
    res = client.get(f"/api/tasks/{tid}/result").json()
    # pick a speech segment touching a non_speech neighbor
    seg = next(s for s in res["segments"] if s["kind"] == "speech")
    sid = seg["segment_id"]
    new_start = max(0, seg["start_ms"] - 100)
    new_end = min(8000, seg["end_ms"] + 100)
    r = client.post(
        f"/api/tasks/{tid}/segments/{sid}/reprocess",
        json={"start_ms": new_start, "end_ms": new_end},
    )
    assert r.status_code == 202, r.text
    op = wait_for_operation(client, r.json()["op_id"])
    assert op["status"] == "done", op
    res_after = client.get(f"/api/tasks/{tid}/result").json()
    segs = res_after["segments"]
    assert any(s["segment_id"] == sid and s["start_ms"] == new_start and s["end_ms"] == new_end for s in segs)
    assert segs[0]["start_ms"] == 0 and segs[-1]["end_ms"] == 8000
    for a, b in zip(segs, segs[1:]):
        assert a["end_ms"] == b["start_ms"]
        assert a["start_ms"] < a["end_ms"]
    for s in segs:
        p = client.app.state.aivlog.manager.get(tid).resolve(s["audio_file"])
        assert p.is_file(), s["audio_file"]


def test_export_download_and_fields(client, sample_wav):
    tid = _create_done_task(client, sample_wav)
    r = client.post(f"/api/tasks/{tid}/export")
    assert r.status_code == 201, r.text
    meta = r.json()
    assert meta["filename"].startswith("export_") and meta["filename"].endswith(".json")
    d = client.get(meta["download_url"])
    assert d.status_code == 200
    payload = json.loads(d.content.decode("utf-8"))
    assert payload["task_id"] == tid
    assert payload["source_file"] == "sample_8s.wav"
    assert len(payload["segments"]) == meta["segment_count"]
    for s in payload["segments"]:
        assert set(["segment_id", "start_ms", "end_ms", "speaker_id", "speaker_display_name", "text", "kind", "audio_file"]) <= set(s)
        assert "/" not in s["audio_file"] and s["audio_file"].endswith(".mp3")
        assert "audio_url" not in s
    # invalid export filename rejected
    assert client.get(f"/api/tasks/{tid}/exports/..%2Ftask.json").status_code in (400, 404)
    assert client.get(f"/api/tasks/{tid}/exports/evil.json").status_code == 400


def test_delete_rules_and_retry_state_machine(client, sample_wav, tmp_path):
    tid = _create_done_task(client, sample_wav)
    # force a failed state on disk? Use retry endpoint on done -> 409
    assert client.post(f"/api/tasks/{tid}/retry").status_code == 409
    # delete done task works
    r = client.delete(f"/api/tasks/{tid}")
    assert r.status_code == 204
    assert client.get(f"/api/tasks/{tid}").status_code == 404


def test_path_traversal_rejected(client):
    assert client.get("/api/tasks/..%2Fetc").status_code in (400, 404)
    assert client.get("/api/tasks/bad id").status_code in (400, 404)
    assert client.get("/api/tasks/nonexistent_id/result").status_code == 404
    assert client.get("/api/operations/not-an-op").status_code == 400


def test_speaker_create_and_rename(client, sample_wav):
    tid = _create_done_task(client, sample_wav)
    r = client.post(f"/api/tasks/{tid}/speakers", json={"speaker_id": "speaker_9", "display_name": "特别来宾"})
    assert r.status_code == 201
    assert r.json()["display_name"] == "特别来宾"
    r2 = client.patch(f"/api/tasks/{tid}/speakers/speaker_9", json={"display_name": "改名"})
    assert r2.status_code == 200 and r2.json()["display_name"] == "改名"
    assert client.post(f"/api/tasks/{tid}/speakers", json={"speaker_id": "bad id"}).status_code == 400


def test_retry_queue_full_leaves_task_retryable(client, sample_wav):
    """If the queue is full during retry, the task must not stick in queued."""
    tid = _create_done_task(client, sample_wav)
    ws = client.app.state.aivlog.manager.get(tid)
    with client.app.state.aivlog.manager.lock_for(tid):
        task = ws.read_task()
        task["status"] = "failed"
        ws.save_task(task)
    # force enqueue to fail
    q = client.app.state.aivlog.queue
    orig = q.enqueue_main
    def boom(task_id):
        raise RuntimeError("queue full")
    q.enqueue_main = boom
    try:
        r = client.post(f"/api/tasks/{tid}/retry")
        assert r.status_code == 503
        # task must still be failed (retryable), not stuck queued
        d = client.get(f"/api/tasks/{tid}").json()
        assert d["status"] == "failed"
    finally:
        q.enqueue_main = orig


def test_reprocess_failure_keeps_original_files_and_data(client, sample_wav, monkeypatch):
    tid = _create_done_task(client, sample_wav)
    res = client.get(f"/api/tasks/{tid}/result").json()
    seg = next(s for s in res["segments"] if s["kind"] == "speech")
    sid = seg["segment_id"]
    ws = client.app.state.aivlog.manager.get(tid)
    old_bytes = ws.resolve(seg["audio_file"]).read_bytes()
    old_text = seg["text"]
    # make the clip reprocess fail at ASR
    from backend.processor import worker as worker_mod
    def fail_clip(*a, **k):
        raise RuntimeError("boom in reprocess")
    monkeypatch.setattr(worker_mod, "reprocess_segment_clip", fail_clip)
    r = client.post(f"/api/tasks/{tid}/segments/{sid}/reprocess", json={})
    assert r.status_code == 202
    op = wait_for_operation(client, r.json()["op_id"])
    assert op["status"] == "failed" and "boom" in op["error"]["message"]
    # original segment + mp3 untouched
    seg_after = client.get(f"/api/tasks/{tid}/segments/{sid}").json()
    assert seg_after["text"] == old_text
    assert seg_after["reprocessed"] is False
    assert ws.resolve(seg["audio_file"]).read_bytes() == old_bytes
    # no leftover .bak files
    assert not list(ws.root.rglob("*.bak"))


def test_patch_other_segment_not_blocked_while_reprocess_running(client, sample_wav):
    """While one segment is reprocessing (heavy work outside lock), editing another succeeds immediately."""
    tid = _create_done_task(client, sample_wav)
    res = client.get(f"/api/tasks/{tid}/result").json()
    speech_a = next(s for s in res["segments"] if s["kind"] == "speech")
    other = next(s for s in res["segments"] if s["segment_id"] != speech_a["segment_id"])
    # Patch should work while an op file for another segment exists as running
    ws = client.app.state.aivlog.manager.get(tid)
    import time

    now = time.time()
    ws.save_operation({
        "op_id": "op_test_running_1", "task_id": tid, "segment_id": speech_a["segment_id"],
        "kind": "segment_reprocess", "status": "running", "stage": "enhance", "progress": 10.0,
        "start_ms": speech_a["start_ms"], "end_ms": speech_a["end_ms"], "created_at": now, "updated_at": now,
    })
    r = client.patch(f"/api/tasks/{tid}/segments/{other['segment_id']}", json={"text": "其他片段可编辑"})
    assert r.status_code == 200, r.text
    # PATCH on the locked segment returns 409
    r2 = client.patch(f"/api/tasks/{tid}/segments/{speech_a['segment_id']}", json={"text": "锁定片段"})
    assert r2.status_code == 409
