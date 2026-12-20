from backend.pipeline import offsets


def test_iter_chunks_overlap_and_coverage():
    windows = offsets.iter_chunks(65000, 30000, 1000)
    assert [(w.start_ms, w.end_ms) for w in windows] == [
        (0, 30000),
        (29000, 59000),
        (58000, 65000),
    ]
    assert windows[-1].end_ms == 65000


def test_iter_chunks_short_audio():
    windows = offsets.iter_chunks(5000, 30000, 1000)
    assert len(windows) == 1
    assert windows[0].start_ms == 0 and windows[0].end_ms == 5000


def test_apply_offset_and_audio_start():
    assert offsets.apply_offset(100, 900, 29000) == (29100, 29900)
    assert offsets.apply_audio_start_ms(100, 900, 50) == (150, 950)


def test_merge_audio_chunks_crossfade_and_length():
    sr = 1000
    chunk_ms, overlap_ms = 1000, 200
    windows = offsets.iter_chunks(1800, chunk_ms, overlap_ms)
    c0 = offsets.np.ones(1000, dtype="float32")
    c1 = offsets.np.full(800, 2.0, dtype="float32")
    merged = offsets.merge_audio_chunks([c0, c1], windows, sr=sr, chunk_ms=chunk_ms, overlap_ms=overlap_ms)
    assert merged.shape == (1800,)
    # steady regions equal source levels
    assert abs(float(merged[100]) - 1.0) < 1e-3
    assert abs(float(merged[1500]) - 2.0) < 1e-3
    # crossfade keeps value between 1 and 2
    mid = float(merged[900])
    assert 1.0 <= mid <= 2.0


def test_align_audio_length_truncate_and_pad():
    arr = offsets.np.arange(10, dtype="float32")
    out, mismatch = offsets.align_audio_length(arr, 5, stage="t")
    assert mismatch and out.shape == (5,)
    out2, mismatch2 = offsets.align_audio_length(arr, 12, stage="t")
    assert mismatch2 and out2.shape == (12,) and out2[-1] == 0.0
    out3, mismatch3 = offsets.align_audio_length(arr, 10, stage="t")
    assert not mismatch3 and out3.shape == (10,)


def test_dedupe_chunk_segments_overlap_window():
    windows = offsets.iter_chunks(39000, 30000, 1000)  # chunk0 [0,30000), chunk1 [29000,39000)
    segs_chunk1 = [
        {"start": 29050, "end": 29400, "text": "dup"},   # in first half of overlap -> dropped
        {"start": 29100, "end": 29800, "text": "dup2"},  # dropped
        {"start": 29050, "end": 29300, "text": "second"},  # wait, start < cutoff
    ]
    # cutoff = 29000 + 1000/2 = 29500; local start values below (29500-29000)=500 dropped
    segs_chunk1 = [
        {"start": 100, "end": 400, "text": "dup"},          # local 100 -> original 29100 < 29500 dropped
        {"start": 400, "end": 900, "text": "dup2"},         # 29400 < 29500 dropped
        {"start": 800, "end": 1500, "text": "kept"},        # 29800 >= 29500 kept
    ]
    out = offsets.dedupe_chunk_segments(1, segs_chunk1, windows)
    assert len(out) == 1
    assert out[0]["text"] == "kept"
    assert out[0]["start_ms"] == 29800 and out[0]["end_ms"] == 30500
