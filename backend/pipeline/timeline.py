"""Timeline optimization and acoustic speaker reassignment."""
from __future__ import annotations

from collections import Counter
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.pipeline import ffmpeg_utils
from backend.services.workspace import Workspace, WorkspaceError

RECLUSTER = "speaker_recluster"
OPTIMIZE = "segment_optimize"
TIMELINE_KINDS = {RECLUSTER, OPTIMIZE}
DEFAULT_SHORT_GAP_MS = 500
MAX_SHORT_GAP_MS = 2000
MIN_SPEAKER_CLIP_MS = 100
RECLUSTER_AUDIO_SOURCE = "output"


def active_timeline_operation(operations: list[dict]) -> bool:
    return any(
        op.get("kind") in TIMELINE_KINDS and op.get("status") in {"queued", "running"}
        for op in operations
    )


def plan_optimized_segments(
    segments: list[dict], *, short_gap_ms: int = DEFAULT_SHORT_GAP_MS,
) -> tuple[list[dict], list[dict]]:
    """Return the new timeline and surviving segments whose bounds changed."""
    optimized: list[dict] = []
    for index, original in enumerate(segments):
        segment = dict(original)
        speaker = segment.get("speaker_id")
        previous = optimized[-1] if optimized else None
        previous_speaker = previous.get("speaker_id") if previous else None
        if previous and speaker and speaker == previous_speaker:
            previous["end_ms"] = segment["end_ms"]
        elif (
            previous and previous_speaker and index + 1 < len(segments)
            and segment.get("kind") == "non_speech" and not speaker
            and not (segment.get("text") or "").strip()
            and segment["end_ms"] - segment["start_ms"] < short_gap_ms
            and (following := segments[index + 1].get("speaker_id"))
        ):
            if following == previous_speaker:
                previous["end_ms"] = segment["end_ms"]
            else:
                # For odd lengths, the later speaker gets the extra millisecond.
                previous["end_ms"] = (segment["start_ms"] + segment["end_ms"]) // 2
        else:
            if previous:
                segment["start_ms"] = previous["end_ms"]
            optimized.append(segment)

    old_bounds = {s["segment_id"]: (s["start_ms"], s["end_ms"]) for s in segments}
    changed = [s for s in optimized if old_bounds[s["segment_id"]] != (s["start_ms"], s["end_ms"])]
    return optimized, changed


def _cluster_labels(embeddings: list[np.ndarray], max_speakers: int) -> np.ndarray:
    """Average-linkage agglomerative clustering with cosine distance."""
    from scipy.cluster.hierarchy import cut_tree, fcluster, linkage

    if len(embeddings) <= 1:
        return np.zeros(len(embeddings), dtype=int)
    tree = linkage(np.stack(embeddings), method="average", metric="cosine")
    labels = fcluster(tree, t=0.45, criterion="distance")
    if len(np.unique(labels)) > max_speakers:
        labels = cut_tree(tree, n_clusters=max_speakers).ravel()
    return labels


def _match_speaker_ids(labels: np.ndarray, segments: list[dict], speakers: list[dict]) -> dict[int, str]:
    """Keep existing names where they maximize agreement with the new clusters."""
    from scipy.optimize import linear_sum_assignment

    groups = [int(label) for label in dict.fromkeys(labels)]
    old_ids = sorted({s["speaker_id"] for s in segments if s.get("speaker_id")})
    counts = Counter((label, seg.get("speaker_id")) for label, seg in zip(labels, segments))
    overlap = np.array([[counts[label, sid] for sid in old_ids] for label in groups], dtype=int)
    rows, columns = linear_sum_assignment(overlap, maximize=True)
    mapping = {groups[r]: old_ids[c] for r, c in zip(rows, columns) if overlap[r, c]}
    used = {s["speaker_id"] for s in speakers} | set(old_ids)
    index = 0
    for label in groups:
        if label not in mapping:
            while f"speaker_{index}" in used:
                index += 1
            mapping[label] = f"speaker_{index}"
            used.add(mapping[label])
    return mapping


def _read_speaker_sample(path: Path, duration_ms: int) -> np.ndarray:
    from scipy.signal import resample_poly

    with sf.SoundFile(path) as audio:
        rate = audio.samplerate
        length = min(audio.frames, duration_ms * rate // 1000, 3 * rate)
        audio.seek((audio.frames - length) // 2)
        samples = audio.read(length, dtype="float32", always_2d=True).mean(axis=1)
    if rate != 16000 and samples.size:
        factor = gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // factor, rate // factor)
    return samples


def propose_speakers(cfg, models, ws: Workspace, result: dict, temp_root: Path, progress) -> dict:
    speech = [s for s in result["segments"] if s.get("kind") != "non_speech"]
    candidates = [s for s in speech if s["end_ms"] - s["start_ms"] >= MIN_SPEAKER_CLIP_MS]
    summary = {"changes": [], "analyzed": 0, "skipped": len(speech), "unavailable": 0,
               "audio_source": RECLUSTER_AUDIO_SOURCE}
    if not candidates:
        return summary

    profile = cfg.profile()
    encoder = None if cfg.fake_models else models.speaker_encoder(profile)
    embeddings, analyzed = [], []
    for index, segment in enumerate(candidates, 1):
        duration_ms = segment["end_ms"] - segment["start_ms"]
        try:
            source = ws.resolve_existing(segment.get("audio_file") or "")
            try:
                samples = _read_speaker_sample(source, duration_ms)
            except (RuntimeError, OSError):
                # Some libsndfile builds lack MP3 support. Decode the same output with FFmpeg.
                wav = temp_root / "speaker-sample.wav"
                ffmpeg_utils.to_wav_mono(cfg, source, wav, sample_rate=16000)
                samples = _read_speaker_sample(wav, duration_ms)
        except (WorkspaceError, RuntimeError, OSError):
            summary["unavailable"] += 1
        else:
            if samples.size >= MIN_SPEAKER_CLIP_MS * 16 and np.any(samples):
                if samples.size < 16000:
                    samples = np.resize(samples, 16000)
                if encoder is None:
                    embedding = np.abs(np.fft.rfft(samples, n=16000))[:4000]
                else:
                    response = encoder.generate(input=samples, disable_pbar=True)
                    embedding = response[0]["spk_embedding"].detach().cpu().numpy().reshape(-1)
                if np.all(np.isfinite(embedding)) and np.linalg.norm(embedding) > 0:
                    embeddings.append(embedding)
                    analyzed.append(segment)
        if index % 10 == 0 or index == len(candidates):
            progress("embed", 5 + 83 * index / len(candidates), f"从输出音频提取声纹 {index}/{len(candidates)}")
    progress("cluster", 90, "按声纹重新聚类")
    changes = []
    new_speaker_ids = []
    if analyzed:
        labels = _cluster_labels(embeddings, max(1, int(profile["asr"].get("max_num_spks", 8))))
        speakers = result.get("speakers") or []
        mapping = _match_speaker_ids(labels, analyzed, speakers)
        new_speaker_ids = sorted(set(mapping.values()) - {s["speaker_id"] for s in speakers})
        for label, segment in zip(labels, analyzed):
            proposed = mapping[int(label)]
            if proposed != segment.get("speaker_id"):
                changes.append({
                    "segment_id": segment["segment_id"], "start_ms": segment["start_ms"],
                    "end_ms": segment["end_ms"], "text": segment.get("text", ""),
                    "from_speaker_id": segment.get("speaker_id"), "to_speaker_id": proposed,
                    "file_rev": segment.get("file_rev", 0),
                })
    return {**summary, "changes": changes, "analyzed": len(analyzed),
            "skipped": len(speech) - len(analyzed), "new_speaker_ids": new_speaker_ids}
