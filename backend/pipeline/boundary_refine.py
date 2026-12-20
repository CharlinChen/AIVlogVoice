"""Acoustic boundary refinement for contiguous segments.

FunASR sentence endpoints are token boundaries: adjacent sentences often share
an exact boundary with no gap, and that boundary lands in the middle of a
syllable/tail. This module nudges shared boundaries toward the nearest local
energy valley (silence dip) inside a bounded window, so trailing sounds stay
with the sentence they belong to.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

FRAME_MS = 10
DEFAULT_MAX_SHIFT_MS = 350
DEFAULT_MIN_DEPTH_DB = 6.0
DEFAULT_MIN_SEGMENT_MS = 120
DEFAULT_SMOOTH_FRAMES = 3


def compute_energy_db(wav_path: Any, *, frame_ms: float = FRAME_MS) -> np.ndarray:
    """Compute per-frame RMS energy in dBFS from a mono WAV (10 ms frames by default)."""
    import soundfile as sf

    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    hop = max(1, int(round(sr * frame_ms / 1000.0)))
    n = len(data) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = data[: n * hop].reshape(n, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    return (20.0 * np.log10(rms)).astype(np.float32)


def _smooth(db: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or db.size < k:
        return db
    return np.convolve(db, np.ones(k, dtype=np.float32) / k, mode="same")


def refine_boundaries(
    segments: list[dict[str, Any]],
    energy_db: np.ndarray,
    *,
    frame_ms: float = FRAME_MS,
    max_shift_ms: int = DEFAULT_MAX_SHIFT_MS,
    min_depth_db: float = DEFAULT_MIN_DEPTH_DB,
    min_segment_ms: int = DEFAULT_MIN_SEGMENT_MS,
    smooth_frames: int = DEFAULT_SMOOTH_FRAMES,
    high_energy_db: float = -35.0,
) -> list[str]:
    """Snap shared segment boundaries to nearby energy valleys (in place).

    Only boundaries that currently sit in energetic audio (frame level above
    ``high_energy_db``) are considered — a boundary already in a silence dip is
    left alone. Within ``±max_shift_ms`` (bounded so neither neighbor shrinks
    below ``min_segment_ms``) the lowest-energy frame is chosen when it is at
    least ``min_depth_db`` below the current frame. Returns timeline notes for
    moved boundaries.
    """
    notes: list[str] = []
    if len(segments) < 2 or energy_db.size == 0:
        return notes
    db = _smooth(np.asarray(energy_db, dtype=np.float32), smooth_frames)
    n = db.size
    for i in range(len(segments) - 1):
        a, b = segments[i], segments[i + 1]
        t = int(a["end_ms"])
        if t != int(b["start_ms"]):
            continue
        cur = int(round(t / frame_ms))
        if cur <= 0 or cur >= n - 1:
            continue
        cur_e = float(db[cur])
        if cur_e <= high_energy_db:
            continue
        # do not let either segment drop below min_segment_ms
        lo_ms = max(a["start_ms"] + min_segment_ms, t - max_shift_ms)
        hi_ms = min(b["end_ms"] - min_segment_ms, t + max_shift_ms)
        lo = max(0, int(round(lo_ms / frame_ms)))
        hi = min(n - 1, int(round(hi_ms / frame_ms)))
        if hi <= lo:
            continue
        j = lo + int(np.argmin(db[lo : hi + 1]))
        if float(db[j]) > cur_e - min_depth_db:
            continue
        new_t = int(round(j * frame_ms))
        if new_t == t:
            continue
        depth = cur_e - float(db[j])
        # keep segment ids/order stable, just move the shared boundary
        a["end_ms"] = new_t
        b["start_ms"] = new_t
        notes.append(
            f"boundary {a.get('segment_id', i)}|{b.get('segment_id', i + 1)} "
            f"snapped {t} -> {new_t} (-{depth:.1f}dB)"
        )
    return notes
