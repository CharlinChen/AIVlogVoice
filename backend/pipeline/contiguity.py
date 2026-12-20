"""Stage 5+6: timeline normalization and contiguity (see docs/design/01 §8)."""
from __future__ import annotations

from typing import Any


def _overlaps(a_start: int, a_end: int, region: tuple[int, int]) -> bool:
    return a_start < region[1] and a_end > region[0]


def _overlaps_any(start: int, end: int, vad_regions: list[tuple[int, int]]) -> bool:
    return any(_overlaps(start, end, r) for r in vad_regions)


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _classify_kind(item: dict[str, Any], vad_regions: list[tuple[int, int]], threshold: float) -> str:
    text = (item.get("text") or "").strip()
    start, end = item["start_ms"], item["end_ms"]
    if text:
        conf = item.get("confidence")
        if conf is not None and conf < threshold:
            return "low_confidence"
        return "speech"
    # empty text: mark low_confidence when VAD says speech is present
    if _overlaps_any(start, end, vad_regions):
        return "low_confidence"
    return "non_speech"


def build_contiguous_segments(
    sentences: list[dict[str, Any]],
    *,
    audio_duration_ms: int,
    vad_regions: list[tuple[int, int]] | None = None,
    bridge_gap_ms: int = 300,
    min_non_speech_ms: int = 100,
    low_confidence_threshold: float = 0.5,
    max_segments: int = 5000,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Produce the contiguous segment list covering [0, audio_duration_ms].

    Returns (segments, timeline_notes). Segments have start_ms/end_ms/speaker_id/
    text/kind/confidence/raw_id but no segment_id/audio fields yet.
    """
    vad = sorted(vad_regions or [])
    notes: list[str] = []
    duration = int(audio_duration_ms)

    items: list[dict[str, Any]] = []
    for s in sentences or []:
        try:
            start, end = int(s["start_ms"]), int(s["end_ms"])
        except (KeyError, TypeError, ValueError):
            continue
        start = _clamp(start, 0, duration)
        end = _clamp(end, 0, duration)
        if end <= start:
            continue
        text = (s.get("text") or "").strip()
        if not text and start == 0 and end == 0:
            continue
        items.append(
            {
                "start_ms": start,
                "end_ms": end,
                "text": text,
                "speaker_id": s.get("speaker_id"),
                "confidence": s.get("confidence"),
                "raw_id": s.get("raw_id"),
            }
        )
    items.sort(key=lambda x: (x["start_ms"], x["end_ms"]))

    # resolve overlaps between speech items
    resolved: list[dict[str, Any]] = []
    for item in items:
        if not resolved:
            resolved.append(item)
            continue
        prev = resolved[-1]
        if item["start_ms"] >= prev["end_ms"]:
            resolved.append(item)
            continue
        # overlap: earlier item ends after this one starts
        if item["start_ms"] > prev["start_ms"]:
            # trim previous end down to this start
            prev["end_ms"] = item["start_ms"]
            if prev["end_ms"] > prev["start_ms"]:
                resolved.append(item)
            else:
                resolved.pop()
                resolved.append(item)
        else:
            # this item starts inside/before prev: trim its start to prev.end
            item["start_ms"] = prev["end_ms"]
            if item["end_ms"] > item["start_ms"]:
                resolved.append(item)
    # drop degenerate after trims
    resolved = [r for r in resolved if r["end_ms"] > r["start_ms"]]

    if not resolved:
        if duration <= 0:
            return [], notes
        kind = "low_confidence" if _overlaps_any(0, duration, vad) else "non_speech"
        return (
            [
                {
                    "start_ms": 0,
                    "end_ms": duration,
                    "speaker_id": None,
                    "text": "",
                    "kind": kind,
                    "confidence": None,
                }
            ],
            ["no speech recognized; single full-length segment generated"],
        )

    # close gaps between speech items
    for i in range(len(resolved) - 1):
        prev, cur = resolved[i], resolved[i + 1]
        gap = cur["start_ms"] - prev["end_ms"]
        if gap <= 0:
            continue
        if gap < bridge_gap_ms or gap < min_non_speech_ms:
            mid = prev["end_ms"] + gap // 2
            if mid <= prev["end_ms"]:
                mid = prev["end_ms"]
            if mid >= cur["start_ms"]:
                mid = cur["start_ms"]
            # guarantee non-empty segments
            if mid <= prev["start_ms"]:
                mid = prev["end_ms"]
            if mid >= cur["end_ms"]:
                mid = cur["start_ms"]
            if prev["end_ms"] < mid < cur["start_ms"]:
                prev["end_ms"] = mid
                cur["start_ms"] = mid
            elif gap > 0:
                # gap too small for two-sided split: give the whole gap to prev
                prev["end_ms"] = cur["start_ms"]
            notes.append(
                f"bridged gap [{prev['end_ms'] - (gap if gap >= 0 else 0)}, {cur['start_ms']}) "
                f"between '{prev['text'][:8]}' and '{cur['text'][:8]}'"
            )
            continue
        # real gap: insert non_speech / low_confidence filler
        kind = "low_confidence" if _overlaps_any(prev["end_ms"], cur["start_ms"], vad) else "non_speech"
        filler = {
            "start_ms": prev["end_ms"],
            "end_ms": cur["start_ms"],
            "speaker_id": None,
            "text": "",
            "kind": kind,
            "confidence": None,
        }
        prev["_filler_after"] = filler
        notes.append(
            f"inserted {kind} [{filler['start_ms']}, {filler['end_ms']}) in gap"
        )

    # flatten with fillers
    with_fillers: list[dict[str, Any]] = []
    for item in resolved:
        filler = item.pop("_filler_after", None)
        with_fillers.append(item)
        if filler:
            with_fillers.append(filler)

    # head/tail coverage
    first = with_fillers[0]
    if first["start_ms"] > 0:
        head_len = first["start_ms"]
        if head_len < min_non_speech_ms:
            first["start_ms"] = 0
            notes.append(f"extended first segment to 0 (head gap {head_len}ms)")
        else:
            kind = "low_confidence" if _overlaps_any(0, first["start_ms"], vad) else "non_speech"
            with_fillers.insert(
                0,
                {
                    "start_ms": 0,
                    "end_ms": first["start_ms"],
                    "speaker_id": None,
                    "text": "",
                    "kind": kind,
                    "confidence": None,
                },
            )
            notes.append(f"prepended {kind} [0, {first['start_ms']})")
    last = with_fillers[-1]
    if last["end_ms"] < duration:
        tail_len = duration - last["end_ms"]
        if tail_len < min_non_speech_ms:
            last["end_ms"] = duration
            notes.append(f"extended last segment to {duration} (tail gap {tail_len}ms)")
        else:
            kind = "low_confidence" if _overlaps_any(last["end_ms"], duration, vad) else "non_speech"
            with_fillers.append(
                {
                    "start_ms": last["end_ms"],
                    "end_ms": duration,
                    "speaker_id": None,
                    "text": "",
                    "kind": kind,
                    "confidence": None,
                }
            )
            notes.append(f"appended {kind} [{last['end_ms']}, {duration})")

    # clamp into [0, duration]
    for seg in with_fillers:
        seg["start_ms"] = _clamp(seg["start_ms"], 0, duration)
        seg["end_ms"] = _clamp(seg["end_ms"], 0, duration)

    # classify kinds for speech items (fillers already classified)
    for seg in with_fillers:
        if "kind" not in seg:
            seg["kind"] = _classify_kind(seg, vad, low_confidence_threshold)
        if seg["kind"] == "non_speech":
            seg["speaker_id"] = None
            seg["text"] = ""
        if seg["kind"] == "low_confidence" and not seg["text"]:
            seg["speaker_id"] = None

    # enforce max_segments by merging the shortest non_speech fillers into neighbors
    if max_segments > 0 and len(with_fillers) > max_segments:
        notes.append(
            f"segment count {len(with_fillers)} exceeds max_segments={max_segments}; merging non-speech fillers"
        )
        merged_pool = list(with_fillers)
        while len(merged_pool) > max_segments:
            candidates = [
                i for i, seg in enumerate(merged_pool) if seg["kind"] == "non_speech"
            ]
            if not candidates:
                break
            idx = min(candidates, key=lambda i: merged_pool[i]["end_ms"] - merged_pool[i]["start_ms"])
            if idx == 0:
                # merge into next
                merged_pool[1]["start_ms"] = merged_pool[0]["start_ms"]
                merged_pool.pop(0)
            elif idx == len(merged_pool) - 1:
                merged_pool[idx - 1]["end_ms"] = merged_pool[idx]["end_ms"]
                merged_pool.pop(idx)
            else:
                # merge whole gap into previous segment
                merged_pool[idx - 1]["end_ms"] = merged_pool[idx]["end_ms"]
                merged_pool.pop(idx)
        with_fillers = merged_pool

    # drop any zero-length segments & enforce continuity order
    final = [s for s in with_fillers if s["end_ms"] > s["start_ms"]]
    for i in range(1, len(final)):
        if final[i]["start_ms"] != final[i - 1]["end_ms"]:
            # repair tiny drift by snapping
            final[i]["start_ms"] = final[i - 1]["end_ms"]
            if final[i]["end_ms"] <= final[i]["start_ms"]:
                final[i]["end_ms"] = min(duration, final[i]["start_ms"] + 1)
    final = [s for s in final if s["end_ms"] > s["start_ms"]]
    if final:
        final[0]["start_ms"] = 0
        final[-1]["end_ms"] = duration
    return final, notes


def assign_segment_ids(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for idx, seg in enumerate(segments, start=1):
        seg["segment_id"] = f"seg_{idx:04d}"
    return segments
