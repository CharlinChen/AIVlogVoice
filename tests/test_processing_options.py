"""Audio effect inheritance across recognition, export and manual edits."""
from itertools import product
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from backend.pipeline import enhance, ffmpeg_utils, loudness, moss_asr, super_resolution
from backend.pipeline.models import restore_sr_tail
from backend.pipeline.options import parse_upload_options, remaining_steps
from backend.services import task_queue
from tests.conftest import wait_for_operation, wait_for_task


@pytest.mark.parametrize("output_rate", [16000, 48000])
def test_single_clip_clearvoice_preserves_float_headroom(tmp_path, monkeypatch, output_rate):
    from clearvoice.utils import decode

    source = tmp_path / "input.wav"
    output = tmp_path / "enhanced.wav"
    quiet = np.full(5, 0.000001, dtype=np.float32)
    expected = np.array([quiet[0], 1.02, 1.0, -1.02, -0.75], dtype=np.float32)
    sf.write(source, quiet, output_rate, subtype="FLOAT")

    def infer(model, device, inputs, args):
        np.testing.assert_array_equal(inputs, quiet[None, :])
        return expected

    monkeypatch.setattr(decode, "decode_one_audio", infer)
    network = SimpleNamespace(model=None, device="cpu", args=SimpleNamespace(sampling_rate=output_rate))
    models = SimpleNamespace(clearvoice=lambda *_: SimpleNamespace(models=[network]))
    cfg = SimpleNamespace(fake_models=False)
    if output_rate == 16000:
        enhance.enhance_file(cfg, models, source, output, model_name="FRCRN_SE_16K")
    else:
        super_resolution.superresolve_file(
            cfg, models, source, output, model_name="MossFormer2_SR_48K", input_sr=output_rate, output_sr=output_rate,
        )

    samples, rate = sf.read(output, dtype="float32")
    assert rate == output_rate
    assert sf.info(output).subtype == "FLOAT"
    np.testing.assert_array_equal(samples, expected)


def test_super_resolution_keeps_the_original_sub_frame_tail():
    samples = np.ones(5, dtype=np.float32)
    source = np.full(7, 0.4, dtype=np.float32)
    result = restore_sr_tail(samples, source, hop_size=3)
    np.testing.assert_allclose(result, [1.0, 1.0, 1.0, 0.7, 0.4, 0.4, 0.4])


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
    for name in ("audio_original_16k", "audio_enhanced", "audio_superres_48k", "audio_normalized", "audio_asr_16k"):
        assert sf.info(ws.work_dir / f"{name}.wav").subtype == "FLOAT"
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


def test_tail_extension_commits_with_clip_options(client, sample_wav, monkeypatch):
    effects = ("enhance", "sr", "loudness")
    disabled = {f"{stage}_{effect}": False for stage in ("pre", "post") for effect in effects}
    tid, task_options, result = upload(client, sample_wav, disabled)
    segment, silence = next(
        (a, b) for a, b in zip(result["segments"], result["segments"][1:])
        if a["speaker_id"] and b["kind"] == "non_speech" and b["end_ms"] - b["start_ms"] > 100
    )
    route = f"/api/tasks/{tid}/segments/{segment['segment_id']}/reprocess"
    ws = client.app.state.aivlog.manager.get(tid)
    old_audio = ws.resolve(segment["audio_file"]).read_bytes()
    request = {
        "start_ms": segment["start_ms"], "end_ms": segment["end_ms"] + 100,
        "tail_extension_ms": 100,
        "options": {**disabled, "asr_engine": "moss", "pre_sr": True, "post_enhance": True},
    }
    invalid_tail = {**request, "end_ms": request["end_ms"] + 100}
    assert client.post(route, json=invalid_tail).status_code == 409
    assert client.post(route, json={**request, "options": {"asr_engine": "missing"}}).status_code == 400

    recognizing, resume = Event(), Event()
    events = []
    superresolve = super_resolution.superresolve_file
    recognize = moss_asr.transcribe_clip_moss
    enhance_clip = enhance.enhance_file

    def track_sr(*args, **kwargs):
        events.append("sr")
        return superresolve(*args, **kwargs)

    def wait_at_asr(cfg, source, **kwargs):
        events.append("moss")
        recognizing.set()
        assert resume.wait(15)
        assert sf.info(source).samplerate == 16000
        return recognize(cfg, source, **kwargs)

    def track_enhance(*args, **kwargs):
        events.append("enhance")
        return enhance_clip(*args, **kwargs)

    monkeypatch.setattr(super_resolution, "superresolve_file", track_sr)
    monkeypatch.setattr(moss_asr, "transcribe_clip_moss", wait_at_asr)
    monkeypatch.setattr(enhance, "enhance_file", track_enhance)
    response = client.post(route, json=request)
    assert response.status_code == 202, response.text
    try:
        assert recognizing.wait(15)
        assert client.get(f"/api/tasks/{tid}/result").json()["segments"] == result["segments"]
        assert ws.resolve(segment["audio_file"]).read_bytes() == old_audio
    finally:
        resume.set()

    operation = wait_for_operation(client, response.json()["op_id"])
    assert operation["status"] == "done", operation
    assert events == ["sr", "moss", "enhance"]
    updated = {
        s["segment_id"]: s for s in client.get(f"/api/tasks/{tid}/result").json()["segments"]
    }
    new_segment, new_silence = updated[segment["segment_id"]], updated[silence["segment_id"]]
    assert new_segment["end_ms"] == new_silence["start_ms"] == request["end_ms"]
    assert new_segment["speaker_id"] == segment["speaker_id"]
    assert new_silence["end_ms"] == silence["end_ms"]
    assert new_silence["file_rev"] != silence["file_rev"]
    assert client.get(f"/api/tasks/{tid}").json()["options"] == task_options


def test_reprocess_with_all_effects_off_serves_original_clip(client, sample_wav, tmp_path, monkeypatch):
    tid, _, result = upload(client, sample_wav, {"pre_enhance": True})
    assert client.get("/api/config").json()["segment_reprocess_options"] is True
    segment = next(s for s in result["segments"] if s["speaker_id"])
    route = f"/api/tasks/{tid}/segments/{segment['segment_id']}"
    cfg = client.app.state.aivlog.cfg
    raw, expected = tmp_path / "raw.wav", tmp_path / "expected.mp3"
    ffmpeg_utils.cut_wav(
        cfg, sample_wav, raw, start_ms=segment["start_ms"], end_ms=segment["end_ms"],
    )
    ffmpeg_utils.encode_mp3(cfg, raw, expected)
    before = client.get(segment["audio_url"]).content
    assert before != expected.read_bytes()

    def unexpected_effect(*args, **kwargs):
        raise AssertionError("an effect ran despite all options being off")

    monkeypatch.setattr(enhance, "enhance_file", unexpected_effect)
    monkeypatch.setattr(super_resolution, "superresolve_file", unexpected_effect)
    monkeypatch.setattr(loudness, "normalize_segment_wav", unexpected_effect)
    options = {
        f"{stage}_{effect}": False for stage in ("pre", "post")
        for effect in ("enhance", "sr", "loudness")
    }
    response = client.post(f"{route}/reprocess", json={"options": options})
    assert response.status_code == 202, response.text
    operation = wait_for_operation(client, response.json()["op_id"])
    assert operation["status"] == "done", operation
    after = client.get(route).json()
    assert after["audio_url"] != segment["audio_url"]
    assert client.get(after["audio_url"]).content == expected.read_bytes()


@pytest.mark.parametrize("before_asr", [True, False])
def test_segment_enhancement_settings(client, sample_wav, monkeypatch, before_asr):
    disabled = {f"{stage}_{effect}": False for stage in ("pre", "post")
                for effect in ("enhance", "sr", "loudness")}
    tid, original_options, result = upload(client, sample_wav, disabled)
    segment = next(s for s in result["segments"] if s["speaker_id"])
    route = f"/api/tasks/{tid}/segments/{segment['segment_id']}"
    config = client.get("/api/config").json()["segment_enhancement"]
    assert config["defaults"] == {
        "model": "MossFormerGAN_SE_16K", "chunk_ms": 30000, "overlap_ms": 1000,
        "max_gain_db": 0, "peak_dbfs": -1,
    }
    model = "MossFormer2_SE_48K"
    assert model in config["models"]
    settings = {"model": model, "chunk_ms": 1000, "overlap_ms": 250, "max_gain_db": 12, "peak_dbfs": -6}
    options = {**disabled, "pre_enhance": before_asr, "post_enhance": True, "enhancement": settings}
    for invalid in ({"overlap_ms": 501}, {"model": "../wrong-model"}, {"max_gain_db": -1}):
        bad_options = {**options, "enhancement": {**settings, **invalid}}
        assert client.post(f"{route}/reprocess", json={"options": bad_options}).status_code == 400

    calls = []
    enhance_file = enhance.enhance_file
    finished = Event()
    run_reprocess = task_queue.run_segment_reprocess_job

    def track(cfg, models, source, target, *, model_name):
        samples, rate = sf.read(source, dtype="float32")
        assert rate == 48000 and sf.info(source).subtype == "FLOAT"
        calls.append((model_name, source.parent.name, samples))
        return enhance_file(cfg, models, source, target, model_name=model_name)

    def track_completion(*args):
        try:
            run_reprocess(*args)
        finally:
            finished.set()

    monkeypatch.setattr(enhance, "enhance_file", track)
    monkeypatch.setattr(task_queue, "run_segment_reprocess_job", track_completion)
    response = client.post(f"{route}/reprocess", json={"options": options})
    assert response.status_code == 202, response.text
    assert finished.wait(15)
    operation = client.get(f"/api/operations/{response.json()['op_id']}").raise_for_status().json()
    assert operation["status"] == "done", operation
    assert [(m, folder) for m, folder, _ in calls] == [(model, "pre" if before_asr else "post")] * 3
    first, second, _ = [samples for _, _, samples in calls]
    assert first.size == second.size == 48000
    np.testing.assert_array_equal(first[-12000:], second[:12000])
    assert max(np.max(np.abs(samples)) for _, _, samples in calls) == pytest.approx(10 ** (-6 / 20), abs=1e-5)
    assert client.get(route).json()["reprocess_options"]["enhancement"] == settings
    assert client.get(f"/api/tasks/{tid}").json()["options"] == original_options


def test_upload_persists_selected_enhancement_model(client, sample_wav, monkeypatch):
    default_model = "MossFormerGAN_SE_16K"
    assert client.get("/api/config").json()["profile"]["enhance"]["model"] == default_model
    with sample_wav.open("rb") as upload_file:
        rejected = client.post("/api/tasks", files={"file": ("sample.wav", upload_file)},
                               data={"enhance_model": "wrong-model"})
    assert rejected.status_code == 400

    calls = []
    infer = enhance.enhance_file

    def track(*args, **kwargs):
        calls.append(kwargs["model_name"])
        return infer(*args, **kwargs)

    monkeypatch.setattr(enhance, "enhance_file", track)
    for selection, expected_model, pre in (({}, default_model, True),
                                            ({"enhance_model": "FRCRN_SE_16K"}, "FRCRN_SE_16K", False)):
        calls.clear()
        tid, options, result = upload(client, sample_wav, {
            **selection, "pre_enhance": str(pre), "post_enhance": "true", "post_sr": "false",
        })
        assert options["enhance_model"] == expected_model
        assert client.get(f"/api/tasks/{tid}").json()["options"]["enhance_model"] == expected_model
        assert result["pipeline_config"]["enhance"]["model"] == expected_model
        assert calls and set(calls) == {expected_model}


def test_skip_asr_runs_only_postprocessing(client, sample_wav, monkeypatch):
    from backend.processor import worker

    tid, _, result = upload(client, sample_wav, {})
    seg = next(s for s in result["segments"] if s["speaker_id"])
    url = f"/api/tasks/{tid}/segments/{seg['segment_id']}"
    saved = client.patch(url, json={"text": "手动校对", "review": "needs_review"}).raise_for_status().json()
    events = []
    normalize = loudness.normalize_segment_wav

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected recognition or unselected effect")

    def track(*args, **kwargs):
        events.append("normalize")
        return normalize(*args, **kwargs)

    monkeypatch.setattr(worker, "reprocess_segment_clip", forbidden)
    monkeypatch.setattr(enhance, "enhance_file", forbidden)
    monkeypatch.setattr(super_resolution, "superresolve_file", forbidden)
    monkeypatch.setattr(loudness, "normalize_segment_wav", track)
    options = dict(asr_engine="skip", pre_enhance=True, pre_sr=True, pre_loudness=True,
                   post_enhance=False, post_sr=False, post_loudness=True)
    r = client.post(url + "/reprocess", json={"options": options}).raise_for_status()
    op = wait_for_operation(client, r.json()["op_id"])
    assert op["status"] == "done", op
    assert events == ["normalize"]
    after = client.get(url).json()
    assert after["file_rev"] != saved["file_rev"]
    for field in ("text", "kind", "confidence", "review", "speaker_id", "start_ms", "end_ms"):
        assert after[field] == saved[field]
    assert after["reprocess_options"]["asr_engine"] == "skip"
    assert not any(after["reprocess_options"]["pre_" + fx] for fx in ("enhance", "sr", "loudness"))
