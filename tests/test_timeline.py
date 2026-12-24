"""Batch timeline rules, review/apply and failure rollback."""
from __future__ import annotations

import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import soundfile as sf

from backend.pipeline import ffmpeg_utils
from backend.pipeline.splitter import audio_rel_path
from backend.pipeline.timeline import plan_optimized_segments
from backend.services.speakers import recompute_speaker_counts
from conftest import wait_for_operation


OPTIONS = {
    "asr_engine": "funasr",
    "pre_enhance": False, "pre_sr": False, "pre_loudness": False,
    "post_enhance": False, "post_sr": False, "post_loudness": False,
}


def _seed_task(client, intervals, *, output_frequencies=None):
    state = client.app.state.aivlog
    task_id = state.manager.new_task_id()
    ws = state.manager.create(task_id)
    source = ws.original_dir / "timeline.WAV"
    samples = []
    segments = []
    start = 0
    for i, (end, speaker, frequency) in enumerate(intervals):
        duration = (end - start) * 16
        samples.append(0.2 * np.sin(np.arange(duration) * (2 * np.pi * frequency / 16000)))
        segment_id = f"seg_{i + 1:04d}"
        segments.append({
            "segment_id": segment_id, "start_ms": start, "end_ms": end,
            "speaker_id": speaker, "kind": "speech" if frequency else "non_speech",
            "text": "原文本" if frequency else "", "file_rev": 1,
            "audio_file": audio_rel_path(speaker, segment_id),
        })
        start = end
    sf.write(source, np.concatenate(samples), 16000)
    encoded = ws.work_dir / "example.mp3"
    ffmpeg_utils.encode_mp3(state.cfg, source, encoded)
    for index, segment in enumerate(segments):
        destination = ws.resolve(segment["audio_file"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        if output_frequencies is None:
            shutil.copyfile(encoded, destination)
        else:
            # Simulate per-clip processed outputs at a different rate from the recording.
            rate = 48000
            frames = (segment["end_ms"] - segment["start_ms"]) * rate // 1000
            tone = 0.2 * np.sin(np.arange(frames) * (2 * np.pi * output_frequencies[index] / rate))
            clip = ws.work_dir / "output-clip.wav"
            sf.write(clip, np.column_stack((tone, tone)), rate)
            ffmpeg_utils.encode_mp3(state.cfg, clip, destination, sample_rate=rate)
    result = {
        "task_id": task_id, "source_file": ws.rel(source), "segments": segments,
        "audio_duration_ms": start, "speakers": [],
    }
    recompute_speaker_counts(result)
    ws.save_task({"task_id": task_id, "status": "done", "source_path": ws.rel(source), "filename": source.name})
    ws.save_result(result)
    return ws


def _run(client, ws, kind, payload=None):
    response = client.post(f"/api/tasks/{ws.task_id}/timeline/{kind}", json=payload)
    assert response.status_code == 202, response.text
    return wait_for_operation(client, response.json()["op_id"])


def test_recluster_preview_selective_and_all_accept(client):
    ws = _seed_task(client, [
        (500, "a", 880), (1000, "a", 880), (1500, "b", 880), (2000, "b", 880),
        (2500, "b", 880), (3000, "a", 880), (3250, None, 0), (3300, "a", 880),
        (3800, "b", 880),
    ], output_frequencies=[220, 220, 220, 440, 440, 440, 0, 220, 440])
    original = ws.read_result()
    ws.resolve_existing(original["source_file"]).unlink()
    ws.resolve_existing(original["segments"][-1]["audio_file"]).unlink()
    operation = _run(client, ws, "speaker_recluster")
    assert operation["status"] == "done", operation
    assert operation["progress"] == 100
    assert operation["result"]["audio_source"] == "output"
    assert operation["result"]["skipped"] == 2
    assert operation["result"]["unavailable"] == 1
    assert operation["result"]["analyzed"] == 6
    assert ws.read_result() == original
    changes = operation["result"]["changes"]
    assert [(change["segment_id"], change["to_speaker_id"]) for change in changes] == [
        ("seg_0003", "a"), ("seg_0006", "b"),
    ]
    path = f"/api/tasks/{ws.task_id}"
    preview = client.get(f"{path}/segments/seg_0003/audio")
    assert preview.status_code == 200
    assert preview.headers["content-type"] == "audio/mpeg"
    assert preview.content == ws.resolve_existing(original["segments"][2]["audio_file"]).read_bytes()
    apply_url = f"{path}/timeline/speaker_recluster/{operation['op_id']}/apply"
    stored = ws.read_operation(operation["op_id"])
    for field in ("audio_source", "review_version"):
        value = stored["result"].pop(field)
        ws.save_operation(stored)
        assert client.post(apply_url, json={"accept_all": True}).status_code == 409
        assert ws.read_result() == original
        stored["result"][field] = value
    ws.save_operation(stored)
    partial = client.post(apply_url, json={"segment_ids": ["seg_0003"]})
    assert partial.status_code == 200, partial.text
    assert partial.json()["result"]["accepted_ids"] == ["seg_0003"]
    assert ws.read_result()["segments"][5] == original["segments"][5]
    assert client.post(apply_url, json={"accept_all": True}).json()["accepted"] == 1
    assert client.post(apply_url, json={"accept_all": True}).json()["accepted"] == 0
    updated = ws.read_result()
    for index in (2, 5):
        before, after = original["segments"][index], updated["segments"][index]
        assert after["file_rev"] > before["file_rev"]
        assert after["text"] == before["text"]
        assert ws.resolve_existing(after["audio_file"]).is_file()
        assert not ws.resolve(before["audio_file"]).exists()


def test_recluster_keeps_weak_cross_speaker_changes_out_of_preview(client, monkeypatch):
    ws = _seed_task(client, [
        (500, "speaker_0", 220), (1000, "speaker_0", 220), (1500, "speaker_0", 220),
        (2000, "speaker_1", 440), (2500, "speaker_1", 440), (3000, "speaker_1", 220),
    ], output_frequencies=[220, 220, 220, 440, 440, 220])
    from backend.pipeline import timeline

    cluster = timeline.cluster_by_cosine
    monkeypatch.setattr(timeline, "cluster_by_cosine", lambda vectors, _, **kwargs: cluster(vectors, 1, **kwargs))
    operation = _run(client, ws, "speaker_recluster")
    assert operation["status"] == "done", operation
    assert [(change["segment_id"], change["to_speaker_id"]) for change in operation["result"]["changes"]] == [
        ("seg_0006", "speaker_0"),
    ]


def test_optimize_rules_reprocess_only_changed_segments(client):
    ws = _seed_task(client, [
        (300, "a", 220), (650, "a", 220), (849, None, 0), (1200, "a", 220),
        (1499, None, 0), (1899, "b", 440), (2399, None, 0), (2799, "b", 440), (2849, None, 0),
    ])
    original = ws.read_result()["segments"]
    operation = _run(client, ws, "segment_optimize", {"options": OPTIONS})
    assert operation["status"] == "done", operation
    assert operation["result"] == {"changed_segments": 2, "removed_segments": 4}
    segments = ws.read_result()["segments"]
    assert [(s["start_ms"], s["end_ms"], s["speaker_id"]) for s in segments] == [
        (0, 1349, "a"), (1349, 1899, "b"), (1899, 2399, None), (2399, 2799, "b"), (2799, 2849, None),
    ]
    assert segments[2:] == original[6:]
    for segment in segments[:2]:
        assert segment["reprocessed"]
        assert segment["reprocess_options"]["post_loudness"] is False
        assert segment["file_rev"] > 1
        clip = ffmpeg_utils.probe_audio(client.app.state.aivlog.cfg, ws.resolve_existing(segment["audio_file"]))
        assert abs(clip["duration_ms"] - (segment["end_ms"] - segment["start_ms"])) < 150
    assert plan_optimized_segments(segments)[1] == []


def test_optimize_uses_submitted_short_gap_threshold(client):
    ws = _seed_task(client, [
        (500, "a", 220), (2499, None, 0), (2999, "a", 220),
        (4999, None, 0), (5499, "b", 440), (7498, None, 0), (7998, "a", 220),
    ])
    original = ws.read_result()
    url = f"/api/tasks/{ws.task_id}/timeline/segment_optimize"
    for invalid in (-1, 2001, 1.5, True, "1000"):
        response = client.post(url, json={"short_gap_ms": invalid, "options": OPTIONS})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_short_gap_ms"
    assert _run(client, ws, "segment_optimize", {"short_gap_ms": 0, "options": OPTIONS})["result"] == {
        "changed_segments": 0, "removed_segments": 0,
    }
    assert ws.read_result() == original

    operation = _run(client, ws, "segment_optimize", {"short_gap_ms": 2000, "options": OPTIONS})
    assert operation["status"] == "done", operation
    assert operation["result"] == {"changed_segments": 3, "removed_segments": 3}
    assert [(s["start_ms"], s["end_ms"], s["speaker_id"]) for s in ws.read_result()["segments"]] == [
        (0, 2999, "a"), (2999, 4999, None), (4999, 6498, "b"), (6498, 7998, "a"),
    ]


def test_optimization_failure_rolls_back_all_clips(client, monkeypatch):
    from backend.processor import timeline

    ws = _seed_task(client, [(400, "a", 220), (600, None, 0), (1000, "b", 440)])
    original = ws.read_result()
    audio = {segment["audio_file"]: ws.resolve_existing(segment["audio_file"]).read_bytes()
             for segment in original["segments"]}
    render = timeline.reprocess_segment_clip

    def fail_second(*args, **kwargs):
        assert kwargs["source_rel"] == original["source_file"]
        if kwargs["start_ms"]:
            raise RuntimeError("test ASR failure")
        return render(*args, **kwargs)

    monkeypatch.setattr(timeline, "reprocess_segment_clip", fail_second)
    operation = _run(client, ws, "segment_optimize", {"options": OPTIONS})
    assert operation["status"] == "failed"
    assert operation["error"]["message"] == "test ASR failure"
    assert ws.read_result() == original
    assert {path: ws.resolve_existing(path).read_bytes() for path in audio} == audio


def test_speaker_postprocess_uses_original_audio_without_asr(client, monkeypatch):
    from backend.pipeline import moss_asr

    ws = _seed_task(client, [(500, "a", 220), (1000, "b", 440), (1500, "a", 660), (2000, None, 0)],
                    output_frequencies=[880, 990, 880, 0])
    task = ws.read_task()
    task["options"] = {"asr_engine": "moss"}
    ws.save_task(task)
    original = ws.read_result()
    files = [ws.resolve_existing(s["audio_file"]) for s in original["segments"]]
    audio = [path.read_bytes() for path in files]

    def unexpected_asr(*args, **kwargs):
        raise AssertionError("audio-only processing must skip ASR")

    monkeypatch.setattr(moss_asr, "transcribe_clip_moss", unexpected_asr)
    monkeypatch.setattr(client.app.state.aivlog.models, "funasr", unexpected_asr)
    url = f"/api/tasks/{ws.task_id}/timeline/speaker_postprocess"
    assert client.post(url, json={"speaker_id": "missing"}).status_code == 400
    options = {key: value for key, value in OPTIONS.items() if key.startswith("post_")}
    operation = _run(client, ws, "speaker_postprocess", {"speaker_id": "a", "options": options})
    assert operation["status"] == "done", operation
    assert operation["result"] == {"processed_segments": 2}

    updated = ws.read_result()
    assert updated["speakers"] == original["speakers"]
    for index, frequency in [(0, 220), (2, 660)]:
        before, after = original["segments"][index], updated["segments"][index]
        for key in ("start_ms", "end_ms", "speaker_id", "text", "kind", "audio_file"):
            assert after[key] == before[key]
        assert after["file_rev"] > before["file_rev"]
        samples, rate = sf.read(files[index])
        frequencies = np.fft.rfftfreq(len(samples), d=1 / rate)
        assert frequencies[np.argmax(np.abs(np.fft.rfft(samples)))] == pytest.approx(frequency, abs=3)
    for index in (1, 3):
        assert updated["segments"][index] == original["segments"][index]
        assert files[index].read_bytes() == audio[index]


@pytest.mark.parametrize("silence_kind", ["low_confidence", "speech"])
def test_unknown_speech_is_not_a_blank(silence_kind):
    segments = [
        {"segment_id": "a", "speaker_id": "a", "kind": "speech", "start_ms": 0, "end_ms": 100},
        {"segment_id": "b", "speaker_id": None, "kind": silence_kind, "start_ms": 100, "end_ms": 200},
        {"segment_id": "c", "speaker_id": "a", "kind": "speech", "start_ms": 200, "end_ms": 300},
    ]
    assert plan_optimized_segments(segments) == (segments, [])


@pytest.mark.parametrize(
    ("budget_ms", "chunks_ms", "transcripts", "expected"),
    [
        (8000, [8000], ["纯文本"], ("纯文本", "speech")),
        (8000, [8000], ["  "], ("", "non_speech")),
        (3000, [3000, 3000, 2000], ["one", "two", "three"], ("one two three", "speech")),
    ],
)
def test_moss_reprocess_plain_transcript(
    _fake_env, sample_wav, monkeypatch, budget_ms, chunks_ms, transcripts, expected,
):
    from backend.pipeline import moss_asr

    monkeypatch.setenv("AIVLOG_FAKE_MODELS", "0")
    monkeypatch.setattr(moss_asr, "DEFAULT_CHUNK_MS", budget_ms)
    monkeypatch.setattr(moss_asr, "get_vllm_manager", lambda cfg: SimpleNamespace(
        ensure_running=lambda: "http://moss.test",
    ))
    received_frames = []

    def post(url, *, data, files, timeout):
        assert url == "http://moss.test/v1/audio/transcriptions"
        assert data["response_format"] == "json"
        assert "只输出转写文本" in data["prompt"]
        transcript = transcripts[len(received_frames)]
        received_frames.append(sf.info(files["file"][1]).frames)
        return SimpleNamespace(status_code=200, json=lambda: {"text": transcript})

    monkeypatch.setattr(requests, "post", post)
    result = moss_asr.transcribe_clip_moss(_fake_env, sample_wav)
    assert received_frames == [ms * 16 for ms in chunks_ms]
    assert result == {"text": expected[0], "kind": expected[1], "confidence": None}
