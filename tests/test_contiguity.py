from backend.pipeline.asr import normalize_sentence_info
from backend.pipeline.contiguity import assign_segment_ids, build_contiguous_segments


def test_normalize_text_or_sentence_and_speaker_mapping():
    raw = [
        {"start": 100, "end": 2000, "text": "你好", "spk": 0, "confidence": 0.9},
        {"start": 2100, "end": 4000, "sentence": "世界", "spk": 2},
        {"start": 4100, "end": 5000, "text": "", "spk": -1},
        {"start": 6000, "end": 6000, "text": "zero-length"},
        {"start": 7000, "end": 100, "text": "reversed"},
    ]
    out = normalize_sentence_info(raw, audio_duration_ms=10000)
    by_text = {o["text"]: o for o in out}
    assert by_text["你好"]["speaker_id"] == "speaker_0"
    assert abs(by_text["你好"]["confidence"] - 0.9) < 1e-9
    assert by_text["世界"]["speaker_id"] == "speaker_2"
    assert by_text[""]["speaker_id"] is None
    # zero-length dropped; reversed swapped onto the original timeline
    assert "zero-length" not in by_text
    assert by_text["reversed"]["start_ms"] == 100 and by_text["reversed"]["end_ms"] == 7000
    # empty text kept with null speaker
    assert by_text[""]["text"] == ""


def test_normalize_clamps_and_audio_start():
    raw = [{"start": 0, "end": 500, "text": "a", "spk": 1}]
    out = normalize_sentence_info(raw, audio_duration_ms=1000, audio_start_ms=600)
    assert out[0]["start_ms"] == 600 and out[0]["end_ms"] == 1000


def _contiguity_sentences():
    return [
        {"start_ms": 200, "end_ms": 2200, "text": "今天我们来测试这款设备。", "speaker_id": "speaker_0", "confidence": 0.93},
        {"start_ms": 3200, "end_ms": 5400, "text": "看起来声音效果不错。", "speaker_id": "speaker_1", "confidence": 0.88},
    ]


def test_contiguity_head_gap_and_tail_coverage():
    segs, notes = build_contiguous_segments(_contiguity_sentences(), audio_duration_ms=8000)
    assert segs[0]["start_ms"] == 0 and segs[0]["kind"] == "non_speech"
    assert segs[-1]["end_ms"] == 8000 and segs[-1]["kind"] == "non_speech"
    for a, b in zip(segs, segs[1:]):
        assert a["end_ms"] == b["start_ms"]


def test_contiguity_bridge_small_gap():
    sentences = [
        {"start_ms": 0, "end_ms": 1000, "text": "a", "speaker_id": "speaker_0", "confidence": 0.9},
        {"start_ms": 1200, "end_ms": 2000, "text": "b", "speaker_id": "speaker_0", "confidence": 0.9},
    ]
    segs, notes = build_contiguous_segments(sentences, audio_duration_ms=2000, bridge_gap_ms=300)
    assert len(segs) == 2
    assert segs[0]["end_ms"] == segs[1]["start_ms"] == 1100
    assert segs[-1]["end_ms"] == 2000


def test_contiguity_low_confidence_and_vad_filler():
    sentences = [
        {"start_ms": 100, "end_ms": 1100, "text": "低置信文本", "speaker_id": "speaker_0", "confidence": 0.2},
        {"start_ms": 2100, "end_ms": 3100, "text": "", "speaker_id": None, "confidence": None},
    ]
    vad = [(2100, 3100), (3500, 3800)]
    segs, notes = build_contiguous_segments(
        sentences, audio_duration_ms=5000, vad_regions=vad, low_confidence_threshold=0.5
    )
    # head gap [0,100) equals min_non_speech_ms so a non_speech filler is kept
    head = segs[0]
    assert head["start_ms"] == 0 and head["end_ms"] == 100 and head["kind"] == "non_speech"
    lc = next(s for s in segs if s["start_ms"] == 100)
    assert lc["kind"] == "low_confidence" and lc["end_ms"] == 1100
    # gap [1100,2100) does not overlap any VAD region -> non_speech
    mid = next(s for s in segs if s["start_ms"] == 1100)
    assert mid["end_ms"] == 2100 and mid["kind"] == "non_speech"
    # empty-text segment with VAD overlap [2100,3100) becomes low_confidence, speaker cleared
    empty = next(s for s in segs if s["start_ms"] == 2100)
    assert empty["kind"] == "low_confidence" and empty["text"] == "" and empty["speaker_id"] is None
    # tail gap [3100,5000) overlaps VAD (3500,3800) -> low_confidence filler
    tail = next(s for s in segs if s["start_ms"] == 3100)
    assert tail["kind"] == "low_confidence" and tail["end_ms"] == 5000


def test_contiguity_no_speech_full_filler_and_ids():
    segs, _ = build_contiguous_segments([], audio_duration_ms=4000)
    assert len(segs) == 1 and segs[0]["start_ms"] == 0 and segs[0]["end_ms"] == 4000
    assert segs[0]["kind"] == "non_speech"
    assign_segment_ids(segs)
    assert segs[0]["segment_id"] == "seg_0001"


def test_contiguity_overlap_resolution_and_invariants():
    sentences = [
        {"start_ms": 300, "end_ms": 1500, "text": "one", "speaker_id": "speaker_0", "confidence": 0.9},
        {"start_ms": 1200, "end_ms": 2500, "text": "two", "speaker_id": "speaker_1", "confidence": 0.9},
    ]
    segs, _ = build_contiguous_segments(sentences, audio_duration_ms=3000)
    assert segs[0]["end_ms"] == segs[1]["start_ms"]
    for a, b in zip(segs, segs[1:]):
        assert a["end_ms"] == b["start_ms"] and a["start_ms"] < a["end_ms"]
    assert segs[0]["start_ms"] == 0 and segs[-1]["end_ms"] == 3000
