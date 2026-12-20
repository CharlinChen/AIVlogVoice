"""Chunked-inference offset utilities (see docs/design/01 §3).

All chunk offset arithmetic for long-audio inference lives here; business
layers must not add chunk offsets by hand.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ChunkWindow:
    index: int
    start_ms: int
    end_ms: int  # exclusive
    offset_ms: int  # chunk start on the original timeline


def iter_chunks(duration_ms: int, chunk_ms: int, overlap_ms: int) -> list[ChunkWindow]:
    """Split [0, duration_ms) into overlapping chunks.

    Chunk k covers [k*(chunk_ms-overlap_ms), min(k*(chunk_ms-overlap_ms)+chunk_ms, duration_ms)).
    """
    if duration_ms <= 0:
        return []
    chunk_ms = max(1, int(chunk_ms))
    overlap_ms = max(0, min(int(overlap_ms), chunk_ms - 1))
    stride = chunk_ms - overlap_ms
    windows: list[ChunkWindow] = []
    start = 0
    idx = 0
    while start < duration_ms:
        end = min(start + chunk_ms, duration_ms)
        windows.append(ChunkWindow(index=idx, start_ms=start, end_ms=end, offset_ms=start))
        if end >= duration_ms:
            break
        start += stride
        idx += 1
    return windows


def apply_offset(start_ms: float, end_ms: float, offset_ms: float) -> tuple[int, int]:
    """Map chunk-local timestamps back to the original timeline."""
    return int(round(start_ms + offset_ms)), int(round(end_ms + offset_ms))


def apply_audio_start_ms(start_ms: int, end_ms: int, audio_start_ms: int) -> tuple[int, int]:
    """Add the container audio start offset (ffprobe start_time) to timestamps."""
    return start_ms + audio_start_ms, end_ms + audio_start_ms


def merge_audio_chunks(
    chunks: Sequence[np.ndarray],
    windows: Sequence[ChunkWindow],
    *,
    sr: int,
    chunk_ms: int,
    overlap_ms: int,
) -> np.ndarray:
    """Merge per-sample chunk outputs with linear cross-fades across overlap regions.

    Output length is the timeline length implied by the last window; the caller
    compares it against the original total length and calls align_audio_length.
    """
    if not windows:
        return np.zeros(0, dtype=np.float32)
    total_ms = windows[-1].end_ms
    total_samples = int(round(total_ms * sr / 1000.0))
    out = np.zeros(total_samples, dtype=np.float64)
    weight = np.zeros(total_samples, dtype=np.float64)
    overlap_samples = int(round(overlap_ms * sr / 1000.0))
    for chunk, win in zip(chunks, windows):
        arr = np.asarray(chunk, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            continue
        s0 = int(round(win.start_ms * sr / 1000.0))
        s1 = min(s0 + arr.size, total_samples)
        if s1 <= s0:
            continue
        seg = arr[: s1 - s0]
        n = s1 - s0
        w = np.ones(n, dtype=np.float64)
        if overlap_samples > 0:
            # fade-in over the first overlap region of any non-first chunk
            if win.index > 0:
                fade_in = min(overlap_samples, n)
                w[:fade_in] = np.linspace(0.0, 1.0, fade_in, endpoint=False)
            # fade-out over the last overlap region of any chunk with a successor
            if win.index < len(windows) - 1:
                fade_out = min(overlap_samples, n)
                w[n - fade_out:] *= np.linspace(1.0, 0.0, fade_out, endpoint=False)
        out[s0:s1] += seg * w
        weight[s0:s1] += w
    nonzero = weight > 1e-9
    out[nonzero] /= weight[nonzero]
    return out.astype(np.float32)


def align_audio_length(
    audio: np.ndarray, expected_samples: int, *, stage: str = ""
) -> tuple[np.ndarray, bool]:
    """Force output length to equal the input length; report mismatch (never pad silently)."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == expected_samples:
        return arr, False
    logger.error(
        "length_mismatch stage=%s produced=%d expected=%d", stage, arr.size, expected_samples
    )
    if arr.size > expected_samples:
        return arr[:expected_samples], True
    padded = np.zeros(expected_samples, dtype=np.float32)
    padded[: arr.size] = arr
    return padded, True


def dedupe_chunk_segments(
    chunk_idx: int,
    segments: Sequence[dict[str, Any]],
    windows: Sequence[ChunkWindow],
    *,
    dedupe_window_ms: float = 500.0,
) -> list[dict[str, Any]]:
    """Map chunk-local sentence segments to the original timeline and drop overlap duplicates.

    For chunk k > 0, any segment whose start falls before the midpoint of the
    overlap region shared with chunk k-1 is considered a duplicate and dropped.
    """
    win = windows[chunk_idx] if chunk_idx < len(windows) else None
    offset = win.offset_ms if win is not None else 0
    out: list[dict[str, Any]] = []
    if chunk_idx > 0 and win is not None:
        prev_end = windows[chunk_idx - 1].end_ms
        overlap_start = win.start_ms
        cutoff = overlap_start + max(0.0, (prev_end - overlap_start) / 2.0)
    else:
        cutoff = None
    for seg in segments:
        start_local = seg.get("start_ms", seg.get("start", 0))
        end_local = seg.get("end_ms", seg.get("end", 0))
        if cutoff is not None and float(start_local) < (cutoff - offset):
            continue
        mapped = dict(seg)
        mapped["start_ms"], mapped["end_ms"] = apply_offset(start_local, end_local, offset)
        out.append(mapped)
    # dedupe roughly identical segments wholly inside the overlap zone
    if out:
        deduped: list[dict[str, Any]] = []
        for seg in out:
            dup = False
            for prev in deduped[-3:]:
                if (
                    abs(prev["start_ms"] - seg["start_ms"]) <= dedupe_window_ms
                    and abs(prev["end_ms"] - seg["end_ms"]) <= dedupe_window_ms
                    and (prev.get("text") or "") == (seg.get("text") or "")
                ):
                    dup = True
                    break
            if not dup:
                deduped.append(seg)
        return deduped
    return out
