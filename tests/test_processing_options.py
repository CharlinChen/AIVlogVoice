"""Audio effect inheritance across recognition, export and manual edits."""
from itertools import product

import soundfile as sf

from backend.pipeline import enhance, loudness, super_resolution
from backend.pipeline.options import parse_upload_options, remaining_steps
from tests.conftest import wait_for_operation, wait_for_task


def test_all_processing_combinations():
    names = ("enhance", "sr", "loudness")
    keys = [f"{stage}_{name}" for stage in ("pre", "post") for name in names]
    for values in product([False, True], repeat=6):
        raw = dict(zip(keys, values))
        opt = parse_upload_options({"enhance": {"enabled": True}}, processing=raw)
        for name in names:
            before, after = raw[f"pre_{name}"], raw[f"post_{name}"]
            assert opt[f"post_{name}"] == (before or after)
            assert remaining_steps(opt)[name] == (after and not before)
            assert remaining_steps(opt, recovered=True)[name] == (name != "enhance" and (before or after))


def upload(client, sample_wav, fields):
    with sample_wav.open("rb") as f:
        r = client.post("/api/tasks", files={"file": ("sample.wav", f, "audio/wav")}, data=fields)
    assert r.status_code == 201, r.text
    tid = r.json()["task_id"]
    task = wait_for_task(client, tid)
    assert task["status"] == "done", task
    return tid, task["options"], client.get(f"/api/tasks/{tid}/result").json()


def test_retry_reuses_prepared_audio_and_completed_outputs(client, sample_wav, monkeypatch):
    from backend.pipeline import ffmpeg_utils

    fields = {f"pre_{fx}": "true" for fx in ("enhance", "sr", "loudness")}
    tid, _, result = upload(client, sample_wav, fields)
    manager = client.app.state.aivlog.manager
    ws = manager.get(tid)
    prepared = ws.work_dir / "audio_normalized.wav"
    before = prepared.stat().st_mtime_ns
    segments = result["segments"]
    assert len(segments) > 1
    encoded = []
    encode = ffmpeg_utils.encode_mp3

    def tracked(cfg, wav, dst, **kwargs):
        encoded.append(dst.name)
        return encode(cfg, wav, dst, **kwargs)

    monkeypatch.setattr(ffmpeg_utils, "encode_mp3", tracked)
    with manager.lock_for(tid):
        ws.resolve(segments[-1]["audio_file"]).unlink()
        task = ws.read_task()
        task["status"] = "interrupted"
        ws.save_task(task)
    client.post(f"/api/tasks/{tid}/retry").raise_for_status()
    assert wait_for_task(client, tid)["status"] == "done"
    assert prepared.stat().st_mtime_ns == before
    assert encoded == [segments[-1]["segment_id"] + ".tmp.mp3"]
    after = client.get(f"/api/tasks/{tid}/result").json()["segments"]
    for old, new in zip(segments[:-1], after[:-1], strict=True):
        for key in ("file_rev", "gain_db", "measured_lufs", "start_ms", "end_ms"):
            assert old[key] == new[key]


def test_preprocessing_is_inherited(client, sample_wav, monkeypatch):
    events = []
    def spy(module, name):
        fn = getattr(module, name)
        def tracked(*args, **kwargs):
            events.append(name)
            return fn(*args, **kwargs)
        monkeypatch.setattr(module, name, tracked)
    spy(enhance, "enhance_file")
    spy(super_resolution, "superresolve_file")
    spy(loudness, "normalize_segment_wav")
    fields = {f"{stage}_{fx}": str(stage == "pre") for stage in ("pre", "post")
              for fx in ("enhance", "sr", "loudness")}
    tid, opt, result = upload(client, sample_wav, fields)
    assert all(opt[k] for k in fields)
    ws = client.app.state.aivlog.manager.get(tid)
    assert sf.info(ws.work_dir / "audio_normalized.wav").samplerate == 48000
    assert sf.info(ws.work_dir / "audio_asr_16k.wav").samplerate == 16000
    assert events == ["enhance_file", "superresolve_file", "normalize_segment_wav"]
    sid = next(s["segment_id"] for s in result["segments"] if s["speaker_id"])
    events.clear()
    r = client.post(f"/api/tasks/{tid}/segments/{sid}/reprocess", json={})
    assert wait_for_operation(client, r.json()["op_id"])["status"] == "done"
    assert events == []

    fields = dict.fromkeys(fields, "false")
    _, _, result = upload(client, sample_wav, fields)
    assert events == []
    assert all(s["gain_db"] == 0 for s in result["segments"])
    fields["asr_engine"] = "moss"
    tid, _, result = upload(client, sample_wav, fields)
    assert events == ["enhance_file", "enhance_file"]
    assert len(list((client.app.state.aivlog.manager.get(tid).work_dir / "moss/recovery").iterdir())) == 2
