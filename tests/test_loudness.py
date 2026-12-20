from backend.pipeline.loudness import compute_gain


def test_silence_skips_gain():
    assert compute_gain(-80.0, -40.0, kind="speech", target_lufs=-16, min_gain_db=-12, max_gain_db=18, peak_limit_db=-1.0, silence_lufs=-60) == 0.0


def test_non_speech_skips_gain_by_default():
    assert compute_gain(-30.0, -20.0, kind="non_speech", target_lufs=-16, min_gain_db=-12, max_gain_db=18, peak_limit_db=-1.0) == 0.0


def test_gain_clamped_to_max():
    assert compute_gain(-50.0, -40.0, kind="speech", target_lufs=-16, min_gain_db=-12, max_gain_db=18, peak_limit_db=-1.0) == 18.0


def test_gain_clamped_to_min():
    # measured 0 LUFS would need -16dB to reach -16 target, clamped to -12
    assert compute_gain(0.0, -20.0, kind="speech", target_lufs=-16, min_gain_db=-12, max_gain_db=18, peak_limit_db=-1.0) == -12.0


def test_gain_limited_by_peak():
    # target would give +10dB, but peak at -5dBFS limits gain to +4dB (peak_limit -1)
    assert compute_gain(-26.0, -5.0, kind="speech", target_lufs=-16, min_gain_db=-12, max_gain_db=18, peak_limit_db=-1.0) == 4.0


def test_disabled_gain_is_zero():
    assert compute_gain(-30.0, -20.0, kind="speech", target_lufs=-16, min_gain_db=-12, max_gain_db=18, peak_limit_db=-1.0, enabled=False) == 0.0
