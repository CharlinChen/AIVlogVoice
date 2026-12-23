"""MOSS-ASR stage: chunked transcription with cross-chunk speaker alignment (docs/design/06 §2).

Pipeline:
  cut 16k input -> split into <=5min chunks overlapping by 10s -> for chunk k>=1
  build a leading "reference prefix" (one full sentence per known speaker, 3s
  silence gaps, padded to a 5s multiple) and ask the model to keep speaker ids
  S01..S0N for those speakers -> send to vLLM (OpenAI-compatible transcription
  API, diarized_json) -> strip prefix time, map speaker ids, merge chunks at the
  overlap midpoint -> write work/asr_raw.json in the FunASR-normalized shape.
"""
from __future__ import annotations

import json
import logging
import math
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from backend.config import Config
from backend.pipeline import contiguity, enhance, ffmpeg_utils, offsets
from backend.pipeline.errors import PipelineError
from backend.pipeline.models import fake_moss_segments
from backend.services.progress import ProgressReporter
from backend.services.vllm_server import MossServerError, get_vllm_manager
from backend.services.workspace import Workspace, read_json, write_json_atomic

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DEFAULT_CHUNK_MS = 300_000
DEFAULT_OVERLAP_MS = 10_000
DEFAULT_GAP_MS = 3_000
DEFAULT_PAD_MULTIPLE_MS = 5_000
DEFAULT_MAX_SENTENCE_MS = 10_000
DEFAULT_EDGE_PAD_MS = 100
DEFAULT_BASE_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)


# ---------------------------------------------------------------- config access


def _moss_cfg(cfg: Config) -> dict[str, Any]:
    return cfg.moss if isinstance(cfg.moss, dict) else {}


def _ref_cfg(cfg: Config) -> dict[str, Any]:
    value = _moss_cfg(cfg).get("reference")
    return value if isinstance(value, dict) else {}


def _vllm_cfg(cfg: Config) -> dict[str, Any]:
    value = _moss_cfg(cfg).get("vllm")
    return value if isinstance(value, dict) else {}


def _ms_to_samples(ms: int) -> int:
    return int(round(ms * SAMPLE_RATE / 1000.0))


def _samples_to_ms(n: int) -> int:
    return int(round(n * 1000.0 / SAMPLE_RATE))


# ---------------------------------------------------------------- chunk planning


def plan_chunks(duration_ms: int, chunk_ms: int = DEFAULT_CHUNK_MS, overlap_ms: int = DEFAULT_OVERLAP_MS) -> list[dict[str, int]]:
    """Split [0, duration_ms] into chunks of <=chunk_ms overlapping by overlap_ms.

    Rule (06 §2.2): if the rest after a chunk's nominal end is <= overlap_ms,
    extend that chunk to the audio end and stop (absorbs short tails).
    """
    duration_ms = int(duration_ms)
    if duration_ms <= 0:
        return []
    chunk_ms = max(1, int(chunk_ms))
    overlap_ms = max(0, min(int(overlap_ms), chunk_ms - 1))
    chunks: list[dict[str, int]] = []
    start = 0
    index = 0
    while True:
        end = min(start + chunk_ms, duration_ms)
        if duration_ms - end <= overlap_ms:
            end = duration_ms
        chunks.append({"index": index, "start_ms": int(start), "end_ms": int(end)})
        if end >= duration_ms:
            break
        start = end - overlap_ms
        index += 1
    return chunks


# ---------------------------------------------------------------- reference prefix


def _read_wav_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    if sr != SAMPLE_RATE:
        raise PipelineError("asr", f"unexpected sample rate {sr} for {path.name}")
    return np.asarray(data, dtype=np.float32).reshape(-1)


def build_reference_prefix(
    refs: list[Path],
    *,
    gap_ms: int = DEFAULT_GAP_MS,
    pad_multiple_ms: int = DEFAULT_PAD_MULTIPLE_MS,
) -> tuple[np.ndarray, int]:
    """Concatenate reference sentences separated by silence, pad to a 5s multiple.

    Returns (samples, ref_total_ms). ``refs`` is ordered by global speaker id.
    """
    if not refs:
        return np.zeros(0, dtype=np.float32), 0
    gap = np.zeros(_ms_to_samples(gap_ms), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for ref in refs:
        pieces.append(_read_wav_16k(ref))
        pieces.append(gap)
    combined = np.concatenate(pieces).astype(np.float32)
    total_ms = _samples_to_ms(combined.size)
    multiple = max(1, int(pad_multiple_ms))
    padded_ms = int(math.ceil(total_ms / multiple) * multiple)
    pad_samples = _ms_to_samples(padded_ms) - combined.size
    if pad_samples > 0:
        combined = np.concatenate([combined, np.zeros(pad_samples, dtype=np.float32)])
    if combined.size:
        peak = float(np.abs(combined).max())
        if peak > 1.0:
            combined = combined / peak
    return combined, _samples_to_ms(combined.size)


def build_reference_prompt(cfg: Config, n_refs: int) -> str:
    """Prompt for chunks with a reference prefix: just the default transcription prompt.

    No extra instruction is needed (or wanted): measurements show the model still
    emits timestamped `[start][Sxx]text[end]` segments and labels the reference
    prefix in order (S01, S02...) before the body speech, so the prefix is simply
    dropped in post-processing by the recorded ``ref_total_ms``. Long instructions
    ("skip / keep ids / ...") can make the model drop timestamp formatting.
    """
    ref = _ref_cfg(cfg)
    return str(ref.get("base_prompt") or DEFAULT_BASE_PROMPT).strip()


# ---------------------------------------------------------------- speaker mapping


def _label_number(label: str) -> int | None:
    s = str(label or "").strip().upper()
    if not s.startswith("S"):
        return None
    digits = s[1:]
    if digits.isdigit():
        return int(digits)
    return None


def _label_from_number(num: int) -> str:
    return f"S{int(num):02d}"


class SpeakerMapper:
    """Maps per-chunk MOSS speaker labels (S01, S02...) to global speaker_N ids."""

    def __init__(self) -> None:
        self.next_index = 0
        self.ref_speakers: list[str] = []  # index i -> ref prefix speaker i (S0(i+1))

    def map_chunk(self, labels_in_order: list[str]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        n_refs = len(self.ref_speakers)
        for label in labels_in_order:
            num = _label_number(label)
            if num is not None and 1 <= num <= n_refs:
                mapping[label] = self.ref_speakers[num - 1]
                continue
            if label not in mapping:
                mapping[label] = f"speaker_{self.next_index}"
                self.next_index += 1
        return mapping

    def add_reference_speaker(self, speaker_id: str) -> None:
        if speaker_id not in self.ref_speakers:
            self.ref_speakers.append(speaker_id)


# ---------------------------------------------------------------- response parsing


def parse_moss_response(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a vLLM ``diarized_json`` response into raw segments on the sent audio."""
    if not isinstance(payload, dict):
        raise PipelineError("asr", "moss_parse_failed: response is not a JSON object")
    raw_segments = payload.get("segments")
    if raw_segments is None:
        if not (payload.get("text") or "").strip():
            return []
        raise PipelineError("asr", "moss_parse_failed: response has text but no segments")
    out: list[dict[str, Any]] = []
    for item in raw_segments:
        if not isinstance(item, dict):
            continue
        try:
            start_ms = int(round(float(item.get("start", 0.0)) * 1000.0))
            end_ms = int(round(float(item.get("end", 0.0)) * 1000.0))
        except (TypeError, ValueError):
            continue
        if end_ms <= start_ms:
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        speaker = str(item.get("speaker") or "S01").strip() or "S01"
        out.append({"text": text, "start_ms": start_ms, "end_ms": end_ms, "speaker": speaker})
    out.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
    return out


def convert_chunk_segments(
    raw_segments: list[dict[str, Any]],
    mapping: dict[str, str],
    *,
    chunk_start_ms: int,
    ref_total_ms: int,
) -> list[dict[str, Any]]:
    """Drop reference-prefix segments, clip boundary-crossers, map speakers, shift to global."""
    out: list[dict[str, Any]] = []
    for seg in raw_segments:
        local_start = int(seg["start_ms"])
        local_end = int(seg["end_ms"])
        if local_end <= ref_total_ms:
            continue  # entirely inside the reference prefix
        if local_start < ref_total_ms:
            # a sentence that starts in the prefix (reference tail) and spills into the chunk:
            # trim the prefix portion instead of dropping the real speech
            local_start = ref_total_ms
        start, end = offsets.apply_offset(local_start, local_end, chunk_start_ms - ref_total_ms)
        if end <= start:
            continue
        speaker = mapping.get(seg["speaker"])
        if speaker is None:
            speaker = mapping.get(seg["speaker"].upper(), seg["speaker"])
        out.append(
            {
                "text": seg["text"],
                "start_ms": int(start),
                "end_ms": int(end),
                "speaker_id": speaker,
                "confidence": None,
            }
        )
    out.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
    return out


# ---------------------------------------------------------------- cross-chunk merge


def merge_chunk_segments(
    chunks: list[dict[str, Any]],
    per_chunk: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Merge chunk results: midpoint ownership in overlap windows, repair, dedupe (06 §2.4)."""
    n = len(chunks)
    if n == 0:
        return []
    # midpoint of each overlap window between chunk k and k+1
    mids: list[int] = []
    for k in range(n - 1):
        mids.append(int((chunks[k + 1]["start_ms"] + chunks[k]["end_ms"]) // 2))

    kept: list[list[dict[str, Any]]] = []
    for k in range(n):
        segs = list(per_chunk[k])
        lo = mids[k - 1] if k > 0 else None
        hi = mids[k] if k < n - 1 else None
        filtered: list[dict[str, Any]] = []
        for seg in segs:
            if lo is not None and seg["start_ms"] < lo:
                continue
            if hi is not None and seg["start_ms"] >= hi:
                continue
            filtered.append(dict(seg))
        kept.append(filtered)

    # truncation repair: chunk k's trailing segment may be cut off at the chunk end;
    # if chunk k+1 has a same-start or more complete version, drop the cut one.
    for k in range(n - 1):
        if not kept[k]:
            continue
        last = kept[k][-1]
        chunk_end = int(chunks[k]["end_ms"])
        if last["end_ms"] < chunk_end:
            continue
        for other in kept[k + 1]:
            same_start = abs(other["start_ms"] - last["start_ms"]) <= 500
            more_complete = (
                other["text"].startswith(last["text"]) and len(other["text"]) > len(last["text"])
            )
            if (same_start or more_complete) and other["end_ms"] > last["end_ms"]:
                kept[k].pop()
                break

    merged: list[dict[str, Any]] = []
    for segs in kept:
        for seg in segs:
            dup = False
            for prev in merged[-3:]:
                if (
                    abs(prev["start_ms"] - seg["start_ms"]) <= 200
                    and prev["text"].strip() == seg["text"].strip()
                ):
                    dup = True
                    break
            if not dup:
                merged.append(seg)
    merged.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
    return merged


# ---------------------------------------------------------------- client


def _http_transcribe(
    cfg: Config,
    base_url: str,
    wav_path: Path,
    *,
    prompt: str | None,
) -> dict[str, Any]:
    import requests

    vllm = _vllm_cfg(cfg)
    url = base_url.rstrip("/") + "/v1/audio/transcriptions"
    data: dict[str, str] = {
        "model": str(vllm.get("served_model_name") or "moss-transcribe-diarize"),
        "response_format": "diarized_json",
        "temperature": "0",
        "max_completion_tokens": str(int(vllm.get("max_completion_tokens", 8192))),
    }
    if prompt:
        data["prompt"] = prompt
    timeout = float(vllm.get("request_timeout_s", 600))
    try:
        with open(wav_path, "rb") as fh:
            resp = requests.post(
                url,
                data=data,
                files={"file": (wav_path.name, fh, "audio/wav")},
                timeout=timeout,
            )
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("asr", f"moss_request_failed: {exc}") from exc
    if resp.status_code != 200:
        detail = (resp.text or "")[:300]
        raise PipelineError("asr", f"moss_request_failed: HTTP {resp.status_code} {detail}")
    try:
        payload = resp.json()
    except ValueError as exc:
        raise PipelineError("asr", f"moss_parse_failed: invalid JSON response: {exc}") from exc
    return payload


def transcribe_chunk(
    cfg: Config,
    base_url: str,
    chunk: dict[str, Any],
    wav_path: Path,
    *,
    prompt: str | None,
) -> dict[str, Any]:
    """Transcribe one synthesized chunk (real vLLM or deterministic fake in fake mode)."""
    if cfg.fake_models:
        return {
            "segments": fake_moss_segments(
                chunk_audio_ms=int(chunk["end_ms"]) - int(chunk["start_ms"]),
                chunk_start_ms=int(chunk["start_ms"]),
                ref_total_ms=int(chunk.get("ref_total_ms", 0)),
                ref_count=int(chunk.get("ref_count", 0)),
            ),
            "text": "",
        }
    return _http_transcribe(cfg, base_url, wav_path, prompt=prompt)


# ---------------------------------------------------------------- main stage


def _select_asr_source(ws: Workspace, cfg: Config, profile: dict[str, Any], state: dict[str, Any]) -> Path:
    """Pick the MOSS input audio: enhanced when the enhance stage ran, else original 16k."""
    if state.get("prepared_source"):
        return ws.resolve_existing(state["prepared_source"])
    source = str(profile["asr"].get("input_source") or "enhanced")
    candidates: list[str]
    if source == "original":
        candidates = [state.get("audio_original_16k"), state.get("audio_enhanced")]
    else:
        candidates = [state.get("audio_enhanced"), state.get("audio_original_16k")]
    for rel in candidates:
        if rel:
            try:
                path = ws.resolve(rel)
            except Exception:  # noqa: BLE001
                continue
            if path.is_file():
                return path
    raise PipelineError("asr", "moss input audio not found (preprocess/enhance output missing)")


def _choose_reference_sentence(
    segments: list[dict[str, Any]],
    speaker_id: str,
    *,
    max_sentence_ms: int,
) -> dict[str, Any] | None:
    candidates = [
        s
        for s in segments
        if s.get("speaker_id") == speaker_id and (s.get("text") or "").strip() and s["end_ms"] > s["start_ms"]
    ]
    if not candidates:
        return None
    within = [s for s in candidates if (s["end_ms"] - s["start_ms"]) <= max_sentence_ms]
    if within:
        return max(within, key=lambda s: (s["end_ms"] - s["start_ms"]))
    return min(candidates, key=lambda s: (s["end_ms"] - s["start_ms"]))


def _cut_reference(
    src_wav: Path,
    dst_wav: Path,
    *,
    start_ms: int,
    end_ms: int,
    duration_ms: int,
    edge_pad_ms: int,
) -> dict[str, int]:
    a = max(0, start_ms - max(0, edge_pad_ms))
    b = min(duration_ms, end_ms + max(0, edge_pad_ms))
    if b <= a:
        b = min(duration_ms, a + 1)
    with sf.SoundFile(str(src_wav), mode="r") as fh:
        s0 = _ms_to_samples(a)
        n = max(1, _ms_to_samples(b) - s0)
        fh.seek(min(s0, max(0, len(fh) - 1)))
        data = fh.read(frames=n, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), np.asarray(data, dtype=np.float32), SAMPLE_RATE, subtype="FLOAT")
    return {"start_ms": a, "end_ms": min(duration_ms, a + _samples_to_ms(len(data)))}


def _write_chunk_wav(
    dst_wav: Path,
    src_wav: Path,
    *,
    prefix: np.ndarray,
    start_ms: int,
    end_ms: int,
) -> None:
    s0 = _ms_to_samples(start_ms)
    n = max(1, _ms_to_samples(end_ms) - s0)
    with sf.SoundFile(str(src_wav), mode="r") as fh:
        fh.seek(min(s0, max(0, len(fh) - 1)))
        body = fh.read(frames=n, dtype="float32", always_2d=False)
    if body.ndim > 1:
        body = body[:, 0]
    arr = np.concatenate([prefix, np.asarray(body, dtype=np.float32)]) if prefix.size else np.asarray(body, dtype=np.float32)
    # keep the model input under full scale; only scale down if needed
    peak = float(np.abs(arr).max()) if arr.size else 0.0
    if peak > 0.999:
        arr = arr * (0.999 / peak)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), arr, SAMPLE_RATE, subtype="FLOAT")


@dataclass(frozen=True)
class RecoverySlot:
    index: int
    original_ms: int
    start_ms: int
    end_ms: int

    @property
    def duration(self):
        return self.end_ms - self.start_ms


def plan_recovery_batches(segments, indices, budget_ms=DEFAULT_CHUNK_MS):
    """Keep each gap intact. An oversized singleton uses normal MOSS chunking."""
    batch = []
    for i in indices:
        gap = segments[i]
        duration = gap["end_ms"] - gap["start_ms"]
        start = ((batch[-1].end_ms + 1999) // 1000) * 1000 if batch else 0
        if batch and start + duration > budget_ms:
            yield batch
            batch, start = [], 0
        batch.append(RecoverySlot(i, gap["start_ms"], start, start + duration))
    if batch:
        yield batch


def _filter_batch(raw, prefix_ms, slots, retry):
    """Clip padding before speaker mapping. Never learn a reference from a mixed sentence."""
    accepted = []
    for row in raw:
        start, end = row["start_ms"] - prefix_ms, row["end_ms"] - prefix_ms
        hits = [s for s in slots if start < s.end_ms and end > s.start_ms]
        if len(hits) > 1:
            retry.update(s.index for s in hits)
        elif hits:
            s = hits[0]
            accepted.append((s.index, dict(row, start_ms=max(start, s.start_ms) + prefix_ms,
                                           end_ms=min(end, s.end_ms) + prefix_ms)))
    return [row for i, row in accepted if i not in retry]


def _transcribe_audio(ws, cfg, moss_work, moss_input, duration_ms, base_url,
                      mapper, ref_paths, progress=None, *, recovery=False, cached=None,
                      slots=None, retry=None):
    """Transcribe one file on its local timeline, sharing references across files."""
    moss_cfg = _moss_cfg(cfg)
    chunk_ms = int(moss_cfg.get("chunk_ms", DEFAULT_CHUNK_MS))
    overlap_ms = int(moss_cfg.get("overlap_ms", DEFAULT_OVERLAP_MS))
    ref_cfg = _ref_cfg(cfg)
    gap_ms = int(ref_cfg.get("gap_ms", DEFAULT_GAP_MS))
    pad_multiple_ms = int(ref_cfg.get("pad_multiple_ms", DEFAULT_PAD_MULTIPLE_MS))
    max_sentence_ms = int(ref_cfg.get("max_sentence_ms", DEFAULT_MAX_SENTENCE_MS))
    edge_pad_ms = int(ref_cfg.get("edge_pad_ms", DEFAULT_EDGE_PAD_MS))

    chunks = plan_chunks(duration_ms, chunk_ms, overlap_ms)
    total = len(chunks)
    logger.info("moss asr: %d chunk(s) for %dms audio", total, duration_ms)

    refs_meta: list[dict[str, Any]] = []
    chunk_meta: list[dict[str, Any]] = []
    per_chunk_segments: list[list[dict[str, Any]]] = []

    for k, chunk in enumerate(chunks):
        if progress:
            progress.update(0.05 + 0.85 * k / total, f"MOSS 识别分块 {k + 1}/{total}")
        # --- reference prefix from known speakers
        ordered_refs: list[str] = [s for s in mapper.ref_speakers if s in ref_paths]
        if ordered_refs:
            prefix, ref_total_ms = build_reference_prefix(
                [ref_paths[s] for s in ordered_refs],
                gap_ms=gap_ms,
                pad_multiple_ms=pad_multiple_ms,
            )
            prompt = build_reference_prompt(cfg, len(ordered_refs))
        else:
            ordered_refs = []
            prefix = np.zeros(0, dtype=np.float32)
            ref_total_ms = 0
            prompt = None

        chunk_wav = moss_work / "chunks" / f"chunk_{k:04d}.wav"
        chunk_ctx = {
            **chunk,
            "ref_total_ms": ref_total_ms,
            "ref_count": len(ordered_refs),
            "ref_speakers": list(ordered_refs),
            "prompt": prompt,
        }
        if cached is not None:
            response = cached[k]
        else:
            _write_chunk_wav(chunk_wav, moss_input, prefix=prefix,
                             start_ms=chunk["start_ms"], end_ms=chunk["end_ms"])
            response = transcribe_chunk(cfg, base_url, chunk_ctx, chunk_wav, prompt=prompt)
            write_json_atomic(moss_work / "responses" / f"chunk_{k:04d}.json", response)
        if recovery and isinstance(response.get("segments"), list):
            response = {"segments": [r for r in response["segments"] if isinstance(r, dict)
                                     and str(r.get("speaker") or "").strip()]}
        raw_segments = parse_moss_response(response)

        if recovery:  # recovery clips must stay within the original gap
            raw_segments = [r for r in raw_segments
                            if ref_total_ms <= r["start_ms"] < ref_total_ms + chunk["end_ms"] - chunk["start_ms"]]
            if slots:
                raw_segments = _filter_batch(raw_segments, ref_total_ms, slots, retry)
        labels_in_order: list[str] = []
        for seg in raw_segments:
            # labels inside the reference prefix are dropped; skip them for mapping order
            if (int(seg["end_ms"]) <= ref_total_ms) or (int(seg["start_ms"]) < ref_total_ms):
                continue
            if seg["speaker"] not in labels_in_order:
                labels_in_order.append(seg["speaker"])
        mapping = mapper.map_chunk(labels_in_order)
        # speakers discovered in this chunk join the reference pool for later chunks
        for label in labels_in_order:
            gid = mapping[label]
            if gid not in mapper.ref_speakers:
                mapper.add_reference_speaker(gid)

        global_segments = convert_chunk_segments(
            raw_segments,
            mapping,
            chunk_start_ms=int(chunk["start_ms"]),
            ref_total_ms=ref_total_ms,
        )
        per_chunk_segments.append(global_segments)
        chunk_meta.append(chunk_ctx)

        # --- choose one reference sentence per newly seen speaker (immediately after the chunk)
        for gid in mapping.values():
            if gid in ref_paths:
                continue
            picked = _choose_reference_sentence(global_segments, gid, max_sentence_ms=max_sentence_ms)
            if picked is None:
                continue
            dst = moss_work / "refs" / f"{gid}.wav"
            if cached is not None and dst.is_file():
                ref_paths[gid] = dst
                continue
            span = _cut_reference(
                moss_input,
                dst,
                start_ms=int(picked["start_ms"]),
                end_ms=int(picked["end_ms"]),
                duration_ms=duration_ms,
                edge_pad_ms=edge_pad_ms,
            )
            ref_paths[gid] = dst
            refs_meta.append(
                {
                    "speaker_id": gid,
                    "path": ws.rel(dst),
                    "source_text": picked["text"],
                    "source_start_ms": int(picked["start_ms"]),
                    "source_end_ms": int(picked["end_ms"]),
                    "cut_start_ms": span["start_ms"],
                    "cut_end_ms": span["end_ms"],
                    "duration_ms": span["end_ms"] - span["start_ms"],
                    "from_chunk": k,
                }
            )
            write_json_atomic(moss_work / "refs" / "meta.json", refs_meta)

    merged = merge_chunk_segments(chunks, per_chunk_segments)
    if cached is not None:
        return merged
    write_json_atomic(
        moss_work / "chunk_meta.json",
        [{"index": c["index"], "start_ms": c["start_ms"], "end_ms": c["end_ms"],
          "ref_total_ms": c["ref_total_ms"], "ref_speakers": c["ref_speakers"]} for c in chunk_meta],
    )
    return merged


def run_moss_asr(ws: Workspace, progress: ProgressReporter, cfg: Config, state: dict[str, Any]) -> None:
    profile = state["profile"]
    duration_ms = int(state["audio_duration_ms"])
    moss_work = ws.work_dir / "moss"
    if moss_work.exists():
        shutil.rmtree(moss_work, ignore_errors=True)
    (moss_work / "chunks").mkdir(parents=True, exist_ok=True)
    (moss_work / "responses").mkdir(parents=True, exist_ok=True)
    (moss_work / "refs").mkdir(parents=True, exist_ok=True)

    src_wav = _select_asr_source(ws, cfg, profile, state)
    moss_input = moss_work / "audio_moss_16k.wav"
    if src_wav.resolve() != moss_input.resolve():
        ffmpeg_utils.to_wav_mono(cfg, src_wav, moss_input, sample_rate=SAMPLE_RATE)

    if not cfg.fake_models:
        progress.update(0.02, "启动/检查 vLLM 服务")
        try:
            base_url = get_vllm_manager(cfg).ensure_running()
        except MossServerError as exc:
            raise PipelineError("asr", f"moss_start_failed: {exc}") from exc
    else:
        base_url = "fake://moss"

    merged = _transcribe_audio(ws, cfg, moss_work, moss_input, duration_ms, base_url,
                               SpeakerMapper(), {}, progress)
    sentences: list[dict[str, Any]] = []
    for idx, seg in enumerate(merged):
        sentences.append(
            {
                "raw_id": idx,
                "text": seg["text"],
                "start_ms": int(seg["start_ms"]),
                "end_ms": int(seg["end_ms"]),
                "speaker_id": seg["speaker_id"],
                "confidence": None,
            }
        )
    state["asr_raw"] = {"sentences": sentences, "vad_regions": []}
    state["asr_input"] = ws.rel(moss_input)
    write_json_atomic(ws.work_dir / "asr_raw.json", state["asr_raw"])
    state["timings"]["asr"] = time.time()
    progress.update(1.0, f"MOSS ASR 完成 ({len(sentences)} 句)")


def _cached_gap(folder, wav, duration, refs):
    """Reuse only complete single-chunk responses with matching speaker context."""
    meta = read_json(folder / "chunk_meta.json")
    if not isinstance(meta, list) or len(meta) != 1 or not isinstance(meta[0], dict):
        return None
    chunk = meta[0]
    if (chunk.get("start_ms") != 0 or chunk.get("end_ms") != duration
            or chunk.get("ref_speakers") != list(refs)):
        return None
    try:
        info = sf.info(wav)
    except (OSError, RuntimeError):
        return None
    if info.samplerate != SAMPLE_RATE or info.frames != _ms_to_samples(duration) or info.subtype != "FLOAT":
        return None
    response = read_json(folder / "responses/chunk_0000.json")
    return [response] if isinstance(response, dict) else None


def _merge_recovery_audio(wav, slots, clips):
    samples = np.zeros(_ms_to_samples(slots[-1].end_ms), dtype=np.float32)
    for slot in slots:
        audio = _read_wav_16k(clips[slot.index])
        if len(audio) != _ms_to_samples(slot.duration):
            raise ValueError(f"invalid recovery clip length: {slot.index}")
        samples[_ms_to_samples(slot.start_ms):_ms_to_samples(slot.end_ms)] = audio
    sf.write(wav, samples, SAMPLE_RATE, subtype="FLOAT")


def recover_gaps(ws, progress, cfg, state, segments):
    """Enhance separately, transcribe packed batches and restore each original gap."""
    options = _moss_cfg(cfg).get("recovery", {})
    candidates = [i for i, seg in enumerate(segments) if seg.get("speaker_id") is None
                  and seg["end_ms"] - seg["start_ms"] >= options.get("min_ms", 500)]
    if not candidates:
        return segments
    root = ws.work_dir / "moss"
    refs = {r["speaker_id"]: ws.resolve(r["path"]) for r in read_json(root / "refs/meta.json", [])}
    known = set(refs) | {s["speaker_id"] for s in segments if s.get("speaker_id")}
    next_id = 1 + max((int(s[8:]) for s in known if s.startswith("speaker_") and s[8:].isdigit()), default=-1)
    refs = {key: path for key, path in refs.items() if path.is_file()}
    limit = int(cfg.pipeline.get("max_segments", 5000))
    count = len(segments)
    replacements = {}
    clips = {}
    resume = bool(state.get("resume_moss"))
    sr = enhance.enhance_sample_rate(state["profile"]["enhance"]["model"])
    clean_name = "clean.wav" if sr == SAMPLE_RATE else "clean_16k.wav"

    def failed(i, exc):
        logger.exception("MOSS recovery failed at %s", i)
        ws.append_task_event("normalize+contiguity", "moss_recovery_failed", f"{i}: {exc}")

    def recognize(folder, slots, *, legacy=None):
        nonlocal refs, next_id, count
        duration = slots[-1].end_ms
        packed = len(slots) > 1
        wav = folder / "merged.wav" if packed else clips[slots[0].index]
        manifest = folder / "layout.json"
        layout = {
            "slots": [asdict(s) for s in slots],
            "clips": [clips[s.index].stat().st_mtime_ns for s in slots],
            "references": [[key, ws.rel(path), path.stat().st_mtime_ns] for key, path in refs.items()],
            "next_id": next_id,
        }
        cached = legacy
        if resume and cached is None and read_json(manifest) == layout:
            cached = _cached_gap(folder, wav, duration, refs)
        url = None
        if cached is None:
            (folder / "responses").mkdir(parents=True, exist_ok=True)
            manifest.unlink(missing_ok=True)
            if packed:
                _merge_recovery_audio(wav, slots, clips)
            url = "fake://moss" if cfg.fake_models else get_vllm_manager(cfg).ensure_running()
        mapper = SpeakerMapper()
        mapper.ref_speakers = list(refs)
        mapper.next_index = next_id
        paths = refs.copy()
        retry = set()
        sentences = _transcribe_audio(ws, cfg, folder, wav, duration, url, mapper, paths,
                                      recovery=True, cached=cached, slots=slots if packed else None,
                                      retry=retry)
        accepted = {}
        for slot in slots:
            if slot.index in retry:
                continue
            local = [dict(row, start_ms=row["start_ms"] - slot.start_ms,
                          end_ms=min(row["end_ms"], slot.end_ms) - slot.start_ms)
                     for row in sentences if slot.start_ms <= row["start_ms"] < slot.end_ms]
            parts, _ = contiguity.build_contiguous_segments(
                local, audio_duration_ms=slot.duration, bridge_gap_ms=0, max_segments=0,
                min_non_speech_ms=int(cfg.pipeline.get("min_non_speech_ms", 100)))
            if not any(p.get("speaker_id") for p in parts):
                continue
            for part in parts:
                start, end = part["start_ms"], part["end_ms"]
                if part.get("speaker_id"):
                    part["_recovered_audio"] = (clips[slot.index], start, end)
                part["start_ms"], part["end_ms"] = offsets.apply_offset(start, end, slot.original_ms)
            accepted[slot.index] = parts
        added = sum(len(parts) - 1 for parts in accepted.values())
        if limit > 0 and count + added > limit:
            raise ValueError("recovery would exceed max_segments")
        if cached is None:
            write_json_atomic(manifest, layout)
        if accepted:
            count += added
            replacements.update(accepted)
            refs, next_id = paths, mapper.next_index
        return retry

    # Jobs started before batching have a contiguous prefix of per-gap checkpoints.
    done = 0
    if resume:
        for i in candidates:
            gap = segments[i]
            folder = root / "recovery" / str(i)
            duration = gap["end_ms"] - gap["start_ms"]
            cached = _cached_gap(folder, folder / clean_name, duration, refs)
            if cached is None:
                break
            clips[i] = folder / clean_name
            try:
                recognize(folder, [RecoverySlot(i, gap["start_ms"], 0, duration)], legacy=cached)
            except Exception:
                logger.exception("Invalid legacy MOSS checkpoint %s", i)
                break
            done += 1

    budget = min(DEFAULT_CHUNK_MS, int(_moss_cfg(cfg).get("chunk_ms", DEFAULT_CHUNK_MS)))
    batches = list(plan_recovery_batches(segments, candidates[done:], budget))
    for number, batch in enumerate(batches, 1):
        label = f"MOSS 第 {number}/{len(batches)} 批"
        folder = root / "recovery_batches" / str(batch[0].index)
        ready = []
        for slot in batch:
            i = slot.index
            progress.update(done / len(candidates), f"{label} 放大降噪 {done + 1}/{len(candidates)}")
            done += 1
            target = root / "recovery" / str(i)
            marker = target / "prepared.json"
            try:
                target.mkdir(parents=True, exist_ok=True)
                clean = target / clean_name
                stamp = [slot.original_ms, slot.duration]
                if not (resume and clean.is_file() and read_json(marker) == stamp + [clean.stat().st_mtime_ns]):
                    clean = enhance.enhance_speaker_interval(
                        ws, cfg, state["models"], state["profile"], slot.original_ms,
                        slot.original_ms + slot.duration, target)
                    write_json_atomic(marker, stamp + [clean.stat().st_mtime_ns])
                clips[i] = clean
                ready.append(i)
            except Exception as exc:
                failed(i, exc)
        if not ready:
            continue
        slots = next(plan_recovery_batches(segments, ready, budget))
        progress.update((done - 0.5) / len(candidates), f"{label} 补识别（{len(slots)} 段）")
        try:
            retry = recognize(folder, slots)
        except Exception as exc:
            failed(folder.name, exc)
            retry = set(ready) if len(ready) > 1 else set()
        for i in sorted(retry):
            gap = segments[i]
            single = RecoverySlot(i, gap["start_ms"], 0, gap["end_ms"] - gap["start_ms"])
            try:
                recognize(folder / f"retry_{i}", [single])
            except Exception as exc:
                failed(i, exc)
    return [part for i, gap in enumerate(segments) for part in replacements.get(i, [gap])]


# ---------------------------------------------------------------- reprocess support


_PUNCT_JOIN = set("，。？！、,.?!;；：: ")


def join_segment_texts(texts: list[str]) -> str:
    """Join per-segment texts: no separator for CJK/punctuation, a space between ASCII words."""
    out = ""
    for raw in texts:
        t = (raw or "").strip()
        if not t:
            continue
        if out and out[-1] not in _PUNCT_JOIN:
            both_ascii_word = (
                out[-1].isascii() and out[-1].isalnum() and t[0].isascii() and t[0].isalnum()
            )
            if both_ascii_word:
                out += " "
        out += t
    return out.strip()


def transcribe_clip_moss(cfg: Config, wav_16k: Path, *, duration_ms: int | None = None) -> dict[str, Any]:
    """Transcribe a clip without speaker references, chunking long merged clips."""
    if duration_ms is None:
        info = sf.info(str(wav_16k))
        duration_ms = int(round(info.frames / float(info.samplerate) * 1000.0))
    moss = _moss_cfg(cfg)
    budget = max(1, min(DEFAULT_CHUNK_MS, int(moss.get("chunk_ms", DEFAULT_CHUNK_MS))))
    overlap = max(0, min(int(moss.get("overlap_ms", DEFAULT_OVERLAP_MS)), budget // 4))
    # The planner can absorb a final tail of up to one overlap.
    chunks = plan_chunks(duration_ms, budget - overlap, overlap) if duration_ms > budget else [
        {"index": 0, "start_ms": 0, "end_ms": int(duration_ms)}
    ]
    for chunk in chunks:
        chunk.update(ref_total_ms=0, ref_count=0)
    if cfg.fake_models:
        base_url = "fake://moss"
    else:
        try:
            base_url = get_vllm_manager(cfg).ensure_running()
        except MossServerError as exc:
            raise PipelineError("reprocess", f"moss_start_failed: {exc}") from exc
    if len(chunks) == 1:
        response = transcribe_chunk(cfg, base_url, chunks[0], wav_16k, prompt=None)
        segments = parse_moss_response(response)
    else:
        per_chunk = []
        with tempfile.TemporaryDirectory(prefix="moss-clip-", dir=wav_16k.parent) as tmp:
            cut = Path(tmp) / "chunk.wav"
            for chunk in chunks:
                _write_chunk_wav(cut, wav_16k, prefix=np.empty(0, dtype=np.float32),
                                 start_ms=chunk["start_ms"], end_ms=chunk["end_ms"])
                response = transcribe_chunk(cfg, base_url, chunk, cut, prompt=None)
                per_chunk.append(convert_chunk_segments(parse_moss_response(response), {},
                                                        chunk_start_ms=chunk["start_ms"], ref_total_ms=0))
        segments = merge_chunk_segments(chunks, per_chunk)
    text = join_segment_texts([s["text"] for s in segments])
    return {
        "text": text,
        "confidence": None,
        "kind": "speech" if text else "non_speech",
    }
