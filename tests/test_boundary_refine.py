"""Unit tests for sentence splitting on internal silence and acoustic boundary refinement."""
from __future__ import annotations

import numpy as np

from backend.pipeline.asr import parse_alignment_units, split_sentences_on_silence
from backend.pipeline.boundary_refine import refine_boundaries


def test_parse_alignment_units_cjk_and_ascii():
    assert parse_alignment_units("放开眼睛嗯，") == ["放", "开", "眼", "睛", "嗯，"]
    assert parse_alignment_units("那个 yeah，") == ["那", "个", "yeah，"]
    assert parse_alignment_units("good good II like you。") == ["good", "good", "II", "like", "you。"]


def test_split_sentences_on_silence_splits_long_internal_gap():
    item = {
        "text": "放开眼睛嗯，",
        "start": 14730,
        "end": 27840,
        "spk": 0,
        "timestamp": [[14730, 14890], [14890, 15010], [15010, 15170], [15170, 15405], [27600, 27840]],
    }
    out = split_sentences_on_silence([item], min_gap_ms=1000)
    assert len(out) == 2
    assert out[0]["text"] == "放开眼睛" and out[0]["start"] == 14730 and out[0]["end"] == 15405
    assert out[1]["text"] == "嗯，" and out[1]["start"] == 27600 and out[1]["end"] == 27840
    assert out[0]["spk"] == 0 and out[1]["spk"] == 0


def test_split_sentences_keeps_normal_sentence_intact():
    item = {
        "text": "他们都说好，",
        "start": 4840,
        "end": 5580,
        "spk": 0,
        "timestamp": [[4840, 4920], [4920, 5060], [5060, 5260], [5260, 5340], [5340, 5580]],
    }
    out = split_sentences_on_silence([item], min_gap_ms=1000)
    assert len(out) == 1 and out[0]["text"] == "他们都说好，"


def test_split_sentences_without_timestamps_passthrough():
    item = {"text": "无时间戳", "start": 0, "end": 1000, "spk": 1}
    out = split_sentences_on_silence([item], min_gap_ms=1000)
    assert out == [item]


def _energy_with_valley(n=2000, valley_at=1000, valley_width=5, depth=30.0, floor=-20.0):
    db = np.full(n, floor, dtype=np.float32)
    db[valley_at - valley_width : valley_at + valley_width] = -depth
    return db


def test_refine_boundaries_snaps_to_valley():
    # boundary at frame 1000 (10s); valley 30 frames = 300ms later? no, put valley at 1030
    db = _energy_with_valley(valley_at=1030)
    segs = [
        {"segment_id": "seg_0001", "start_ms": 0, "end_ms": 10000},
        {"segment_id": "seg_0002", "start_ms": 10000, "end_ms": 20000},
    ]
    notes = refine_boundaries(segs, db, frame_ms=10, max_shift_ms=350, min_depth_db=6.0, min_segment_ms=120)
    # valley plateau spans 1025..1035 frames; the smoothed minimum may land anywhere inside it
    assert segs[0]["end_ms"] == segs[1]["start_ms"]
    assert 10250 <= segs[0]["end_ms"] <= 10350
    assert segs[0]["end_ms"] != 10000
    assert len(notes) == 1


def test_refine_boundaries_respects_max_shift_and_min_segment():
    db = _energy_with_valley(valley_at=1100)  # valley 1000ms away, beyond 350ms
    segs = [
        {"segment_id": "s1", "start_ms": 0, "end_ms": 10000},
        {"segment_id": "s2", "start_ms": 10000, "end_ms": 20000},
    ]
    refine_boundaries(segs, db, max_shift_ms=350, min_depth_db=6.0, min_segment_ms=120)
    assert segs[0]["end_ms"] == 10000 and segs[1]["start_ms"] == 10000


def test_refine_boundaries_ignores_shallow_dips():
    db = np.full(2000, -20.0, dtype=np.float32)
    db[1000:1010] = -22.0  # only 2 dB dip < 6 dB
    segs = [
        {"segment_id": "s1", "start_ms": 0, "end_ms": 10000},
        {"segment_id": "s2", "start_ms": 10000, "end_ms": 20000},
    ]
    refine_boundaries(segs, db, min_depth_db=6.0)
    assert segs[0]["end_ms"] == 10000 and segs[1]["start_ms"] == 10000


def test_refine_boundaries_min_segment_guard():
    # valley at 9950 which would shrink s2 start... boundary would move left by 50ms
    db = np.full(2000, -20.0, dtype=np.float32)
    db[995:1000] = -40.0
    segs = [
        {"segment_id": "s1", "start_ms": 0, "end_ms": 10000},
        {"segment_id": "s2", "start_ms": 10000, "end_ms": 10050},
    ]
    # min_segment_ms=120 blocks moving s2 start to 9950 because s2 would be 100ms < 120
    refine_boundaries(segs, db, max_shift_ms=350, min_depth_db=6.0, min_segment_ms=120)
    assert segs[0]["end_ms"] == 10000
