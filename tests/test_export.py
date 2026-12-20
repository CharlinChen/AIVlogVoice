from backend.services.export import build_export_payload


def _result():
    return {
        "schema_version": 1,
        "task_id": "t1",
        "source_file": "original/vlog_001.wav",
        "audio_duration_ms": 8000,
        "speakers": [
            {"speaker_id": "speaker_0", "display_name": "Speaker 1", "folder": "output/speakers/speaker_0", "segment_count": 1},
            {"speaker_id": "speaker_1", "display_name": "Speaker 2", "folder": "output/speakers/speaker_1", "segment_count": 1},
        ],
        "segments": [
            {"segment_id": "seg_0002", "start_ms": 3200, "end_ms": 5400, "speaker_id": "speaker_1", "text": "b", "kind": "speech", "audio_file": "output/speakers/speaker_1/seg_0002.mp3"},
            {"segment_id": "seg_0001", "start_ms": 0, "end_ms": 3200, "speaker_id": "speaker_0", "text": "a", "kind": "low_confidence", "audio_file": "output/speakers/speaker_0/seg_0001.mp3"},
            {"segment_id": "seg_0003", "start_ms": 5400, "end_ms": 8000, "speaker_id": None, "text": "", "kind": "non_speech", "audio_file": "output/non_speech/seg_0003.mp3"},
        ],
    }


def test_export_payload_contract():
    payload = build_export_payload(_result())
    assert payload["schema_version"] == 1
    assert payload["task_id"] == "t1"
    assert payload["source_file"] == "vlog_001.wav"
    assert payload["audio_duration_ms"] == 8000
    # sorted by time, includes all kinds
    ids = [s["segment_id"] for s in payload["segments"]]
    assert ids == ["seg_0001", "seg_0002", "seg_0003"]
    assert [s["kind"] for s in payload["segments"]] == ["low_confidence", "speech", "non_speech"]
    s0 = payload["segments"][0]
    for key in ("segment_id", "start_ms", "end_ms", "speaker_id", "speaker_display_name", "text", "kind", "audio_file"):
        assert key in s0
    # audio_file is basename only
    assert s0["audio_file"] == "seg_0001.mp3"
    assert payload["segments"][2]["audio_file"] == "seg_0003.mp3"
    assert payload["segments"][2]["speaker_id"] is None and payload["segments"][2]["speaker_display_name"] is None
    # no runtime fields leaked
    assert "audio_url" not in s0 and "confidence" not in s0 and "gain_db" not in s0
    assert isinstance(payload["exported_at"], str) and "T" in payload["exported_at"]
