"""Per-segment loudness normalization (see docs/design/01 §6)."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from backend.config import Config
from backend.pipeline import ffmpeg_utils

logger = logging.getLogger(__name__)


def compute_gain(
    measured_lufs: float | None,
    measured_peak: float | None,
    *,
    kind: str,
    target_lufs: float,
    min_gain_db: float,
    max_gain_db: float,
    peak_limit_db: float,
    silence_lufs: float = -60.0,
    enabled: bool = True,
    apply_to_non_speech: bool = False,
) -> float:
    """Compute the linear gain (dB) to apply for loudness normalization.

    - silenced segments (measured_lufs <= silence_lufs) skip gain (0.0)
    - non_speech segments default to 0.0 unless apply_to_non_speech
    - gain clamped to [min_gain_db, max_gain_db]
    - if measured_peak is known, gain is capped so measured_peak + gain <= peak_limit_db
    """
    if not enabled:
        return 0.0
    if kind == "non_speech" and not apply_to_non_speech:
        return 0.0
    if measured_lufs is None or (isinstance(measured_lufs, float) and math.isinf(measured_lufs)):
        return 0.0
    if measured_lufs <= silence_lufs:
        return 0.0
    gain = target_lufs - measured_lufs
    gain = max(min_gain_db, min(max_gain_db, gain))
    if measured_peak is not None and not (isinstance(measured_peak, float) and math.isinf(measured_peak)):
        max_peak_gain = peak_limit_db - measured_peak
        if gain > max_peak_gain:
            gain = max_peak_gain
    gain = max(min_gain_db, gain)
    return round(float(gain), 3)


def normalize_segment_wav(
    cfg: Config,
    src_wav: Path,
    dst_wav: Path,
    *,
    kind: str,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Measure loudness of a segment WAV and write gain-applied WAV; returns stats."""
    loud_cfg = cfg.loudness
    if enabled is None:
        enabled = bool(loud_cfg.get("enabled", True))
    target = float(loud_cfg.get("target_lufs", -16.0))
    min_gain = float(loud_cfg.get("min_gain_db", -12.0))
    max_gain = float(loud_cfg.get("max_gain_db", 18.0))
    peak_limit = float(loud_cfg.get("peak_limit_db", -1.0))
    silence = float(loud_cfg.get("silence_lufs", -60.0))
    apply_non_speech = bool(loud_cfg.get("apply_to_non_speech", False))

    measured = None
    peak = None
    if enabled and (kind != "non_speech" or apply_non_speech):
        measured, peak = ffmpeg_utils.measure_loudness(cfg, src_wav)
    gain_db = compute_gain(
        measured,
        peak,
        kind=kind,
        target_lufs=target,
        min_gain_db=min_gain,
        max_gain_db=max_gain,
        peak_limit_db=peak_limit,
        silence_lufs=silence,
        enabled=enabled,
        apply_to_non_speech=apply_non_speech,
    )
    if abs(gain_db) < 1e-6:
        # still re-encode to a clean PCM s16le mono 48k for consistent encoding
        ffmpeg_utils.apply_gain_limiter(cfg, src_wav, dst_wav, gain_db=0.0, limit_linear=1.0)
    else:
        limit_linear = min(1.0, 10.0 ** (peak_limit / 20.0))
        ffmpeg_utils.apply_gain_limiter(cfg, src_wav, dst_wav, gain_db=gain_db, limit_linear=limit_linear)
    return {"gain_db": gain_db, "measured_lufs": measured, "measured_peak_db": peak}
