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

    for item in (result["segments"][0], result["segments"][-1]):
        window = client.get(f"/api/tasks/{tid}/segments/{item['segment_id']}/original-audio?context=true")
        window.raise_for_status()
        padding = int(client.app.state.aivlog.cfg.reprocess.get("max_expand_ms", 5000))
        start = max(0, item["start_ms"] - padding)
        end = min(result["audio_duration_ms"], item["end_ms"] + padding)
        assert int(window.headers["x-preview-start"]) == start
        assert int(window.headers["x-preview-end"]) == end
        samples, _ = sf.read(BytesIO(window.content), dtype="float32")
        np.testing.assert_array_equal(samples, stereo[start * rate // 1000:end * rate // 1000])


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


def test_review_and_export(client, sample_wav):
    import io
    import zipfile

    base = f"/api/tasks/{_create_done_task(client, sample_wav)}"
    segments = client.get(base + "/result").json()["segments"]
    first, second = segments[:2]
    url = base + "/segments/" + first["segment_id"]
    assert client.patch(url, json={"review": "invalid"}).status_code == 400
    for review in ("asr_error", "poor_quality", "truncated", "multiple_speakers", "excluded", "needs_review", "pending"):
        assert client.patch(url, json={"review": review}).json()["review"] == review
    assert client.patch(url, json={"review": "passed", "text": "测试\t文本\n换行"}).is_success
    assert client.get(base + "/result").json()["segments"][0]["review"] == "passed"
    payload = {"speaker": "小明", "segment_ids": [first["segment_id"], second["segment_id"]]}
    assert client.post(base + "/export-review", json=payload).status_code == 400
    payload["segment_ids"].pop()
    assert client.post(base + "/export-review", json={**payload, "speaker": "../bad"}).status_code == 400
    meta = client.post(base + "/export-review", json=payload).json()
    with zipfile.ZipFile(io.BytesIO(client.get(meta["download_url"]).content)) as archive:
        assert archive.namelist() == ["小明_001.mp3", "transcript.txt"]
        assert archive.read("小明_001.mp3") == client.get(url + "/audio").content
        end = first["end_ms"] // 1000
        assert archive.read("transcript.txt").decode() == f"00:00:00 - 00:00:{end:02d}\t测试 文本 换行\t小明_001.mp3\n"

    second_url = base + "/segments/" + second["segment_id"]
    assert client.patch(second_url, json={"review": "passed"}).is_success
    payload["segment_ids"].insert(0, second["segment_id"])
    meta = client.post(base + "/export-review", json=payload).json()
    with zipfile.ZipFile(io.BytesIO(client.get(meta["download_url"]).content)) as archive:
        assert archive.namelist() == ["小明_001.mp3", "小明_002.mp3", "transcript.txt"]
        assert archive.read("小明_001.mp3") == client.get(url + "/audio").content
        assert archive.read("小明_002.mp3") == client.get(second_url + "/audio").content
        assert archive.read("transcript.txt").decode().splitlines()[1].endswith("\t小明_002.mp3")


def test_split_processed_segment(client, sample_wav, monkeypatch):
    import io

    import soundfile as sf

    from backend.pipeline import ffmpeg_utils

    base = f"/api/tasks/{_create_done_task(client, sample_wav)}"
    before = client.get(base + "/result").json()
    seg = next(s for s in before["segments"] if s["speaker_id"] and s["end_ms"] - s["start_ms"] > 500)
    url = base + "/segments/" + seg["segment_id"]
    original = client.get(url + "/audio").content
    saved = client.patch(url, json={"review": "passed", "text": "甲乙丙丁"}).json()
    body = {**saved, "offset_ms": 423, "text_index": 2}
    assert client.post(url + "/split", json={**body, "offset_ms": 0}).status_code == 400
    assert client.post(url + "/split", json={**body, "text": "stale"}).status_code == 409

    encode = ffmpeg_utils.encode_mp3
    calls = []

    def fail_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ffmpeg_utils.FfmpegError("test failure")
        encode(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ffmpeg_utils, "encode_mp3", fail_second)
        assert client.post(url + "/split", json=body).status_code == 500
        assert len(calls) == 2
        assert client.get(url + "/audio").content == original
        assert client.get(url).json()["review"] == "passed"

    response = client.post(url + "/split", json=body)
    assert response.is_success, response.text
    a, b = response.json()["segments"]
    assert a["start_ms"] == seg["start_ms"]
    assert a["end_ms"] == b["start_ms"] == seg["start_ms"] + 423
    assert b["end_ms"] == seg["end_ms"]
    assert [a["text"], b["text"]] == ["甲乙", "丙丁"]
    after = client.get(base + "/result").json()
    i = before["segments"].index(seg)
    assert len(after["segments"]) == len(before["segments"]) + 1
    assert [s["segment_id"] for s in after["segments"][i:i+2]] == [a["segment_id"], b["segment_id"]]
    for child in (a, b):
        assert child["review"] == "needs_review"
        assert child["speaker_id"] == seg["speaker_id"]
        child_url = base + "/segments/" + child["segment_id"]
        info = sf.info(io.BytesIO(client.get(child_url + "/audio").content))
        assert abs(info.duration * 1000 - (child["end_ms"] - child["start_ms"])) < 2
        assert client.patch(child_url, json={"review": "passed"}).is_success
    assert client.get(url).status_code == 404


def test_manual_repartition(client, sample_wav, monkeypatch):
    from backend.pipeline import ffmpeg_utils

    base = f"/api/tasks/{_create_done_task(client, sample_wav)}"
    all_segments = client.get(base + "/result").json()["segments"]
    old = all_segments[:3]
    target = old[1]
    url = base + "/segments/" + target["segment_id"]
    preview = client.get(url + "/original-audio?neighbors=true").raise_for_status()
    assert int(preview.headers["x-preview-start"]) == old[0]["start_ms"]
    assert int(preview.headers["x-preview-end"]) == old[-1]["end_ms"]
    cut = (target["start_ms"] + target["end_ms"]) // 2
    blocks = [old[0], {**target, "end_ms": cut, "text": "第一段", "speaker_id": "guest", "review": "passed"},
              {**target, "start_ms": cut, "text": "第二段", "speaker_id": "speaker_0"}, *old[2:]]
    endpoint = url + "/repartition"
    payload = {"before": old, "blocks": blocks}
    bad = [{**blocks[0], "start_ms": 1}, *blocks[1:]]
    assert client.post(endpoint, json={**payload, "blocks": bad}).status_code == 400
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise ffmpeg_utils.FfmpegError("encoding failed")
        patch.setattr(ffmpeg_utils, "encode_mp3", fail)
        assert client.post(endpoint, json=payload).status_code == 500
        assert client.get(base + "/result").json()["segments"] == all_segments
    blocks[1]["review_override"] = True
    response = client.post(endpoint, json=payload).raise_for_status()
    revised = response.json()["segments"]
    assert revised[1]["text"] == "第一段" and revised[1]["speaker_id"] == "guest"
    assert revised[2]["text"] == "第二段" and revised[2]["speaker_id"] == "speaker_0"
    assert revised[1]["review"] == "passed"
    assert revised[2]["review"] == "needs_review"
    result = client.get(base + "/result").json()["segments"]
    assert result[0] == old[0] and result[3:] == all_segments[2:]
    assert client.get(base + "/segments/" + revised[1]["segment_id"] + "/audio").is_success
    url = base + "/segments/" + revised[1]["segment_id"]
    merged = {**revised[1], "text": "第一段第二段", "end_ms": target["end_ms"]}
    payload = {"before": result[:3], "blocks": [result[0], merged]}
    assert client.post(url + "/repartition", json=payload).is_success
    result = client.get(base + "/result").json()["segments"]
    assert result[1]["text"] == "第一段第二段" and result[1]["speaker_id"] == "guest"
    assert result[1]["review"] == "needs_review"
    assert client.get(base + "/segments/" + result[1]["segment_id"] + "/audio").is_success
    url = base + "/segments/" + result[1]["segment_id"]
    audio = client.get(url + "/audio").content
    edited = {**result[1], "review": "passed", "text": "校对完成", "speaker_id": "guest2"}
    payload = {"before": result[:3], "blocks": [result[0], edited, *result[2:3]]}
    assert client.post(url + "/repartition", json=payload).is_success
    result = client.get(base + "/result").json()["segments"]
    assert result[1]["review"] == "passed" and result[1]["text"] == "校对完成"
    assert result[1]["speaker_id"] == "guest2"
    assert client.get(url + "/audio").content == audio
    payload = {"before": result[:3], "blocks": result[:3]}
    assert client.patch(url, json={"text": "稍后改过"}).is_success
    assert client.post(url + "/repartition", json=payload).status_code == 409
