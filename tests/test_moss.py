"""Tests for MOSS-ASR helpers and task options (docs/design/06)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.pipeline import moss_asr
from backend.pipeline.options import (
    InvalidOption,
    effective_enhance,
    parse_upload_options,
    resolve_task_options,
)


# ---------------------------------------------------------------- options


def _profile(enhance_enabled: bool = True) -> dict:
    return {"enhance": {"enabled": enhance_enabled, "model": "FRCRN_SE_16K"}}


def test_parse_upload_options_defaults_follow_profile():
    assert parse_upload_options(_profile(True)) == {"enhance": True, "asr_engine": "funasr"}
    assert parse_upload_options(_profile(False)) == {"enhance": False, "asr_engine": "funasr"}
    assert parse_upload_options(_profile(True), enhance_raw="false", asr_engine_raw="moss") == {
        "enhance": False,
        "asr_engine": "moss",
    }


def test_parse_upload_options_rejects_invalid():
    for bad in ({"enhance_raw": "maybe"}, {"asr_engine_raw": "whisper"}):
        try:
            parse_upload_options(_profile(), **bad)
            raise AssertionError("expected InvalidOption")
        except InvalidOption:
            pass


def test_resolve_task_options_legacy_and_effective_enhance():
    # legacy task without options -> defaults
    assert resolve_task_options({}, _profile(True)) == {"enhance": True, "asr_engine": "funasr"}
    # profile disable always wins
    assert effective_enhance(_profile(False), {"enhance": True}) is False
    assert effective_enhance(_profile(True), {"enhance": False}) is False
    assert effective_enhance(_profile(True), {"enhance": True}) is True


# ---------------------------------------------------------------- chunk planning


def test_plan_chunks_five_minute_overlap_10s():
    chunks = moss_asr.plan_chunks(600_000)
    assert chunks == [
        {"index": 0, "start_ms": 0, "end_ms": 300_000},
        {"index": 1, "start_ms": 290_000, "end_ms": 600_000},
    ]


def test_plan_chunks_short_audio_single_chunk():
    assert moss_asr.plan_chunks(300_000) == [{"index": 0, "start_ms": 0, "end_ms": 300_000}]
    assert moss_asr.plan_chunks(0) == []
    # short tail is absorbed into the previous chunk
    assert moss_asr.plan_chunks(305_000) == [{"index": 0, "start_ms": 0, "end_ms": 305_000}]
    # three chunks for 12 minutes
    chunks = moss_asr.plan_chunks(720_000)
    assert [c["start_ms"] for c in chunks] == [0, 290_000, 580_000]
    assert chunks[-1]["end_ms"] == 720_000
    # consecutive chunks overlap by exactly overlap_ms
    for a, b in zip(chunks, chunks[1:]):
        assert a["end_ms"] - b["start_ms"] == 10_000


# ---------------------------------------------------------------- reference prefix


def _tone_wav(path: Path, seconds: float, freq: float = 220.0) -> Path:
    t = np.arange(int(16000 * seconds)) / 16000.0
    sf.write(str(path), (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32), 16000, subtype="PCM_16")
    return path


def test_build_reference_prefix_gap_and_pad(tmp_path):
    r0 = _tone_wav(tmp_path / "s0.wav", 2.0)
    r1 = _tone_wav(tmp_path / "s1.wav", 1.2)
    data, total_ms = moss_asr.build_reference_prefix([r0, r1], gap_ms=3000, pad_multiple_ms=5000)
    # 2.0 + 3.0 + 1.2 + 3.0 = 9.2 s -> padded to 10 s
    assert total_ms == 10_000
    assert abs(data.size - 16000 * 10.0) < 2
    # silence between speaker 0 ref and speaker 1 ref
    gap_start = int(2.0 * 16000) + 160
    gap_slice = data[gap_start : int(2.0 * 16000) + 3000 * 16 - 160]
    assert float(np.abs(gap_slice).max()) < 1e-4


def test_build_reference_prefix_empty():
    data, total_ms = moss_asr.build_reference_prefix([])
    assert data.size == 0 and total_ms == 0


# ---------------------------------------------------------------- mapping / merge


def test_speaker_mapper_keeps_ids_across_chunks():
    m = moss_asr.SpeakerMapper()
    assert m.map_chunk(["S01", "S02"]) == {"S01": "speaker_0", "S02": "speaker_1"}
    m.add_reference_speaker("speaker_0")
    m.add_reference_speaker("speaker_1")
    # later chunk: reference speakers keep order 1..N; a new label allocates next id
    assert m.map_chunk(["S01", "S02", "S03"]) == {
        "S01": "speaker_0",
        "S02": "speaker_1",
        "S03": "speaker_2",
    }
    # one known speaker missing from a chunk: labels still map by order of refs
    assert m.map_chunk(["S02"]) == {"S02": "speaker_1"}


def test_convert_chunk_segments_drops_prefix_and_shifts():
    raw = [
        {"text": "参考句", "start_ms": 500, "end_ms": 1500, "speaker": "S01"},  # inside prefix
        {"text": "hello", "start_ms": 5200, "end_ms": 7000, "speaker": "S01"},
        {"text": "world", "start_ms": 9000, "end_ms": 11000, "speaker": "S02"},
    ]
    out = moss_asr.convert_chunk_segments(
        raw, {"S01": "speaker_0", "S02": "speaker_1"}, chunk_start_ms=290_000, ref_total_ms=5000
    )
    assert [s["text"] for s in out] == ["hello", "world"]
    assert out[0]["start_ms"] == 290_000 + 200 and out[0]["end_ms"] == 290_000 + 2000
    assert out[1]["speaker_id"] == "speaker_1"
    assert out[1]["confidence"] is None


def test_merge_chunk_segments_midpoint_and_dedupe():
    chunks = [
        {"index": 0, "start_ms": 0, "end_ms": 300_000},
        {"index": 1, "start_ms": 290_000, "end_ms": 600_000},
    ]
    per = [
        [
            {"start_ms": 296_000, "end_ms": 299_000, "text": "重叠区", "speaker_id": "speaker_0"},
            {"start_ms": 299_000, "end_ms": 301_000, "text": "切在边上", "speaker_id": "speaker_0"},
        ],
        [
            {"start_ms": 299_000, "end_ms": 303_000, "text": "切在边上更完整", "speaker_id": "speaker_0"},
            {"start_ms": 310_000, "end_ms": 312_000, "text": "后半段", "speaker_id": "speaker_1"},
        ],
    ]
    merged = moss_asr.merge_chunk_segments(chunks, per)
    texts = [s["text"] for s in merged]
    # chunk0 keeps start < midpoint (295000): both drop; chunk1 keeps start >= 295000
    assert texts == ["切在边上更完整", "后半段"]
    # missing text dedupe
    per2 = [
        [{"start_ms": 1000, "end_ms": 2000, "text": "同句", "speaker_id": "speaker_0"}],
        [{"start_ms": 1000, "end_ms": 2000, "text": "同句", "speaker_id": "speaker_0"},
         {"start_ms": 3000, "end_ms": 4000, "text": "别句", "speaker_id": "speaker_1"}],
    ]
    merged2 = moss_asr.merge_chunk_segments([{"start_ms": 0, "end_ms": 5000}], per2[:1])
    assert len(merged2) == 1


def test_parse_moss_response_shapes():
    payload = {
        "text": "x",
        "segments": [
            {"start": 1.0, "end": 2.5, "text": " 你好 ", "speaker": "S01"},
            {"start": 2.5, "end": 2.5, "text": "zero", "speaker": "S01"},
            {"start": 3.0, "end": 4.0, "text": "", "speaker": "S01"},
            {"start": 4.0, "end": 5.0, "text": "世界", "speaker": "S02"},
        ],
    }
    out = moss_asr.parse_moss_response(payload)
    assert [(s["start_ms"], s["end_ms"], s["text"], s["speaker"]) for s in out] == [
        (1000, 2500, "你好", "S01"),
        (4000, 5000, "世界", "S02"),
    ]


def test_join_segment_texts():
    assert moss_asr.join_segment_texts(["你好。", "世界"]) == "你好。世界"
    assert moss_asr.join_segment_texts(["hello", "world"]) == "hello world"
    assert moss_asr.join_segment_texts(["", "  "]) == ""


# ---------------------------------------------------------------- fake-model pipeline


def test_moss_pipeline_in_fake_mode(client, sample_wav: Path):
    """Full API flow with asr_engine=moss and enhance=false, using the fake MOSS client."""
    from tests.conftest import wait_for_task

    with open(sample_wav, "rb") as f:
        r = client.post(
            "/api/tasks",
            files={"file": ("moss_8s.wav", f, "audio/wav")},
            data={"enhance": "false", "asr_engine": "moss"},
        )
    assert r.status_code == 201, r.text
    tid = r.json()["task_id"]
    detail = wait_for_task(client, tid)
    assert detail["status"] == "done", detail
    res = client.get(f"/api/tasks/{tid}/result").json()
    segs = res["segments"]
    assert segs and segs[0]["start_ms"] == 0 and segs[-1]["end_ms"] == 8000
    for a, b in zip(segs, segs[1:]):
        assert a["end_ms"] == b["start_ms"]
    assert res["pipeline_config"]["asr"]["engine"] == "moss"
    assert res["pipeline_config"]["asr"]["model"] == "moss-transcribe-diarize"
    assert res["pipeline_config"]["enhance"]["enabled"] is False
    # MOSS path: no low_confidence kind (no confidence data), speech segments have speakers
    assert all(s["kind"] in {"speech", "non_speech"} for s in segs)
    speech = [s for s in segs if s["kind"] == "speech"]
    assert speech and all(s["speaker_id"] in {"speaker_0", "speaker_1"} for s in speech)
    # asr_raw.json written in the FunASR-shaped contract
    raw = json.loads(Path(client.app.state.aivlog.cfg.data_dir / "workspaces" / tid / "work" / "asr_raw.json").read_text(encoding="utf-8"))
    assert raw["vad_regions"] == []
    assert all({"text", "start_ms", "end_ms", "speaker_id"} <= set(s) for s in raw["sentences"])


def test_moss_resume_skips_completed_gaps(client, sample_wav, monkeypatch):
    from tests.conftest import wait_for_task

    monkeypatch.setattr(moss_asr, "DEFAULT_CHUNK_MS", 3000)
    calls = []

    def transcribe(cfg, url, chunk, wav, *, prompt):
        calls.append(chunk["end_ms"])
        if len(calls) == 1:
            return {"segments": [{"start": 1, "end": 6, "speaker": "S01", "text": "first"}]}
        return {"segments": []}

    monkeypatch.setattr(moss_asr, "transcribe_chunk", transcribe)
    with sample_wav.open("rb") as audio:
        r = client.post("/api/tasks", files={"file": ("resume.wav", audio, "audio/wav")},
                        data={"enhance": "false", "asr_engine": "moss"})
    tid = r.json()["task_id"]
    assert wait_for_task(client, tid)["status"] == "done"
    assert calls == [8000, 1000, 2000]
    manager = client.app.state.aivlog.manager
    ws = manager.get(tid)
    with manager.lock_for(tid):
        marker = ws.work_dir / "moss/recovery_batches/2/chunk_meta.json"
        marker.write_text("[]", encoding="utf-8")
        task = ws.read_task()
        task["status"] = "interrupted"
        ws.save_task(task)
    client.post(f"/api/tasks/{tid}/retry").raise_for_status()
    assert wait_for_task(client, tid)["status"] == "done"
    assert calls == [8000, 1000, 2000, 2000]


def test_recovery_layout_and_mixed_sentences():
    gaps = [{"start_ms": 100, "end_ms": 100 + n} for n in (2300, 1500, 293000, 300001)]
    batches = list(moss_asr.plan_recovery_batches(gaps, range(4)))
    assert [[(s.start_ms, s.end_ms) for s in b] for b in batches] == [
        [(0, 2300), (4000, 5500), (7000, 300000)], [(0, 300001)]]
    retry = set()
    rows = [{"start_ms": a + 5000, "end_ms": b + 5000}
            for a, b in [(0, 100), (2100, 4300), (5600, 6700), (6900, 7200)]]
    assert moss_asr._filter_batch(rows, 5000, batches[0], retry) == [
        {"start_ms": 12000, "end_ms": 12200}]
    assert retry == {0, 1}


def test_moss_retries_only_mixed_slots_and_replays_batch(client, sample_wav, monkeypatch):
    from tests.conftest import wait_for_task

    calls = []

    def transcribe(cfg, url, chunk, wav, *, prompt):
        calls.append((chunk["end_ms"], chunk["ref_count"]))
        t = chunk["ref_total_ms"] / 1000
        if len(calls) == 1:
            return {"segments": [
                {"start": 1, "end": 2, "speaker": "S01", "text": "a"},
                {"start": 3, "end": 6, "speaker": "S01", "text": "b"}]}
        if len(calls) == 2:
            return {"segments": [
                {"start": t + .1, "end": t + 2.5, "speaker": "S03", "text": "mixed"},
                {"start": t + 4, "end": t + 5, "speaker": "S02", "text": "valid"}]}
        if len(calls) == 3:
            raise RuntimeError("simulated recovery failure")
        return {"segments": [{"start": t, "end": t + 1, "speaker": "S02", "text": "retry"}]}

    monkeypatch.setattr(moss_asr, "transcribe_chunk", transcribe)
    with sample_wav.open("rb") as audio:
        r = client.post("/api/tasks", files={"file": ("mixed.wav", audio, "audio/wav")},
                        data={"enhance": "false", "asr_engine": "moss"})
    tid = r.json()["task_id"]
    assert wait_for_task(client, tid)["status"] == "done"
    assert calls == [(8000, 0), (6000, 1), (1000, 2), (1000, 2)]
    segs = client.get(f"/api/tasks/{tid}/result").json()["segments"]
    assert [(s["start_ms"], s["text"]) for s in segs] == [
        (0, ""), (1000, "a"), (2000, "retry"), (3000, "b"), (6000, "valid"), (7000, "")]
    assert segs[2]["speaker_id"] == segs[4]["speaker_id"] == "speaker_1"
    manager = client.app.state.aivlog.manager
    ws = manager.get(tid)
    with manager.lock_for(tid):
        task = ws.read_task()
        task["status"] = "interrupted"
        ws.save_task(task)
    client.post(f"/api/tasks/{tid}/retry").raise_for_status()
    assert wait_for_task(client, tid)["status"] == "done"
    # Reuse the batch and the successful retry. Only the failed slot needs inference.
    assert calls[4:] == [(1000, 2)]


def test_upload_rejects_invalid_options(client, sample_wav: Path):
    with open(sample_wav, "rb") as f:
        r = client.post(
            "/api/tasks",
            files={"file": ("bad.wav", f, "audio/wav")},
            data={"asr_engine": "unknown"},
        )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_option"


def test_moss_gap_recovery(client, sample_wav, monkeypatch):
    from backend.pipeline import splitter
    from tests.conftest import wait_for_task

    from backend.pipeline import enhance, super_resolution
    from tests.conftest import wait_for_operation

    chain = []
    denoise = enhance.enhance_file
    upsample = super_resolution.superresolve_file

    def record_denoise(cfg, models, src, dst, **kwargs):
        chain.append(("enhance", sf.info(src).frames))
        return denoise(cfg, models, src, dst, **kwargs)

    def record_sr(cfg, models, src, dst, **kwargs):
        chain.append(("sr", sf.info(src).frames))
        return upsample(cfg, models, src, dst, **kwargs)

    monkeypatch.setattr(enhance, "enhance_file", record_denoise)
    monkeypatch.setattr(super_resolution, "superresolve_file", record_sr)
    calls, cuts = [], []
    process = splitter.process_segment_audio

    def capture(*args, **kwargs):
        cuts.append((args[4].name, kwargs["start_ms"], kwargs["end_ms"]))
        return process(*args, **kwargs)

    def transcribe(cfg, url, chunk, wav, *, prompt):
        calls.append((chunk["end_ms"], chunk["ref_count"]))
        if len(calls) == 1:
            return {"segments": [
                {"start": .499, "end": 1, "speaker": "S01", "text": "first"},
                {"start": 1.5, "end": 6, "speaker": "S01", "text": "second"},
            ]}
        if len(calls) == 3:
            # Manual ASR still receives the unboosted clip when preprocessing is off.
            assert .1 < np.abs(sf.read(wav)[0]).max() < .31
            return {"segments": [{"start": 0, "end": .501, "speaker": "S01", "text": "manual"}]}
        t = chunk["ref_total_ms"] / 1000
        body = sf.read(wav)[0][int(t * 16000):]
        assert .8 < np.abs(body[:8000]).max() < 1
        assert not body[8000:32000].any()
        return {"segments": [
            {"start": 0, "end": .4, "speaker": "S01", "text": "prefix"},
            {"start": t, "end": t + .2, "speaker": "S01", "text": "known"},
            {"start": t + .2, "end": t + .7, "speaker": "S02", "text": "new"},
            {"start": t + .8, "end": t + 1.3, "speaker": "S03", "text": "padding"},
            {"start": t + 2.3, "end": t + 3.2, "speaker": "S02", "text": "later"},
        ]}

    monkeypatch.setattr(moss_asr, "transcribe_chunk", transcribe)
    monkeypatch.setattr(splitter, "process_segment_audio", capture)
    with sample_wav.open("rb") as audio:
        r = client.post("/api/tasks", files={"file": ("gap.wav", audio, "audio/wav")},
                        data={"enhance": "false", "asr_engine": "moss"})
    tid = r.json()["task_id"]
    assert wait_for_task(client, tid)["status"] == "done"
    segs = client.get(f"/api/tasks/{tid}/result").json()["segments"]
    assert calls == [(8000, 0), (4000, 1)]
    assert [(s["start_ms"], s["end_ms"], s["speaker_id"], s["text"]) for s in segs] == [
        (0, 499, None, ""), (499, 1000, "speaker_0", "first"),
        (1000, 1200, "speaker_0", "known"), (1200, 1500, "speaker_1", "new"),
        (1500, 6000, "speaker_0", "second"), (6000, 6300, None, ""),
        (6300, 7200, "speaker_1", "later"), (7200, 8000, None, "")]
    assert ("clean.wav", 0, 200) in cuts and ("clean.wav", 200, 500) in cuts
    assert ("clean.wav", 300, 1200) in cuts

    # Two recovery attempts, then only first-pass speech needs fresh enhancement.
    assert chain == [
        ("enhance", 500 * 16), ("enhance", 2000 * 16),
        ("enhance", 501 * 16), ("sr", 501 * 16),
        ("sr", 200 * 16), ("sr", 300 * 16),
        ("enhance", 4500 * 16), ("sr", 4500 * 16),
        ("sr", 900 * 16),
    ]
    chain.clear()
    sid = segs[1]["segment_id"]
    r = client.post(f"/api/tasks/{tid}/segments/{sid}/reprocess", json={})
    op = wait_for_operation(client, r.json()["op_id"])
    assert op["status"] == "done", op
    assert op["result"]["text"] == "manual"
    assert chain == [("enhance", 501 * 16), ("sr", 501 * 16)]
