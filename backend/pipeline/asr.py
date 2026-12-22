"""Stage 4: ASR (FunASR) + normalization + VAD regions (see docs/design/01 §7, §8.1)."""
from __future__ import annotations

import logging
import time
from typing import Any

from backend.config import Config
from backend.pipeline import ffmpeg_utils
from backend.pipeline.errors import PipelineError
from backend.pipeline.models import ModelCache, fake_vad_regions
from backend.services.progress import ProgressReporter
from backend.services.workspace import Workspace

logger = logging.getLogger(__name__)


# ------------------------------------------------------------- normalization


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def normalize_sentence_info(
    raw_items: list[dict[str, Any]],
    *,
    audio_duration_ms: int,
    audio_start_ms: int = 0,
    low_confidence_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Normalize FunASR sentence_info items onto the original timeline.

    Output items: {text, start_ms, end_ms, speaker_id, confidence, raw_id}.
    Kinds are assigned later by contiguity; here we only map speakers and clamp.
    """
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items or []):
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not text:
            text = item.get("sentence") or ""
        text = str(text).strip()
        start_raw = item.get("start", item.get("start_ms", 0))
        end_raw = item.get("end", item.get("end_ms", 0))
        try:
            start = int(round(float(start_raw)))
            end = int(round(float(end_raw)))
        except (TypeError, ValueError):
            continue
        start, end = _swap_if_reversed(start, end)
        start = _clamp(start + audio_start_ms, 0, audio_duration_ms)
        end = _clamp(end + audio_start_ms, 0, audio_duration_ms)
        if end <= start:
            continue
        if start == 0 and end == 0 and not text:
            continue
        spk_raw = item.get("spk")
        speaker_id: str | None = None
        try:
            if spk_raw is not None:
                spk_int = int(spk_raw)
                if spk_int >= 0:
                    speaker_id = f"speaker_{spk_int}"
        except (TypeError, ValueError):
            speaker_id = None
        conf = None
        for key in ("confidence", "score"):
            if key in item and item[key] is not None:
                try:
                    conf = float(item[key])
                except (TypeError, ValueError):
                    conf = None
                if conf is not None:
                    conf = max(0.0, min(1.0, conf))
                    break
        out.append(
            {
                "raw_id": idx,
                "text": text,
                "start_ms": start,
                "end_ms": end,
                "speaker_id": speaker_id,
                "confidence": conf,
            }
        )
    out.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
    # drop near-duplicates (identical span & identical text)
    deduped: list[dict[str, Any]] = []
    for item in out:
        dup = False
        for prev in deduped[-5:]:
            if (
                abs(prev["start_ms"] - item["start_ms"]) <= 2
                and abs(prev["end_ms"] - item["end_ms"]) <= 2
                and prev["text"] == item["text"]
            ):
                dup = True
                break
        if not dup:
            deduped.append(item)
    return deduped


def _swap_if_reversed(start: int, end: int) -> tuple[int, int]:
    if end < start:
        return end, start
    return start, end


_PUNCT = set("，。？！、,.?!;；：:") | set("“”‘’\"'()（）《》【】[]—…· ")


def parse_alignment_units(text: str) -> list[str]:
    """Split FunASR text into token alignment units matching the per-token timestamps.

    FunASR emits one timestamp per output token: CJK characters individually and
    ASCII/other words as a single token; punctuation attaches to the preceding unit.
    """
    units: list[str] = []
    buf = ""
    for ch in text:
        if ch.isspace():
            if buf:
                units.append(buf)
                buf = ""
            continue
        if "一" <= ch <= "鿿":
            if buf:
                units.append(buf)
                buf = ""
            units.append(ch)
        elif ch in _PUNCT:
            if buf:
                units.append(buf)
                buf = ""
            if units:
                units[-1] += ch
            else:
                units.append(ch)
        else:
            buf += ch
    if buf:
        units.append(buf)
    return units


def split_sentences_on_silence(
    raw_items: list[dict[str, Any]],
    *,
    min_gap_ms: int = 1000,
    vad_regions: list[tuple[int, int]] | None = None,
    audio_duration_ms: int | None = None,
    audio_start_ms: int = 0,
) -> list[dict[str, Any]]:
    """Split FunASR sentences at large internal token pauses (silence gaps).

    ``punc_segment`` can merge two VAD speech regions into a single sentence when
    no punctuation falls between them; the resulting sentence then spans several
    seconds of silence. Using the per-token timestamps we split such sentences
    at internal pauses >= ``min_gap_ms`` and recompute sub-sentence spans.

    When ``vad_regions`` is given, only pauses that cross a gap between two VAD
    speech regions (i.e. real silence, not a short natural pause inside one
    speech region) trigger a split; otherwise the plain ``min_gap_ms`` applies.

    Items without usable token timestamps are returned unchanged.
    """
    vad_gaps: list[tuple[int, int]] = []
    if vad_regions:
        ordered = sorted(vad_regions)
        for (_, e1), (s2, _) in zip(ordered, ordered[1:]):
            if s2 > e1:
                vad_gaps.append((e1, s2))

    def _crosses_vad_gap(a: int, b: int) -> bool:
        for g0, g1 in vad_gaps:
            if a < g1 and b > g0:
                return True
        return False

    out: list[dict[str, Any]] = []
    for item in raw_items or []:
        if not isinstance(item, dict):
            continue
        ts = item.get("timestamp")
        text = str(item.get("text") or item.get("sentence") or "").strip()
        if not isinstance(ts, list) or len(ts) < 2 or not text:
            out.append(item)
            continue
        units = parse_alignment_units(text)
        if len(units) != len(ts):
            out.append(item)
            continue
        # normalize token pairs
        bounds: list[tuple[int, int]] = []
        valid = True
        for t in ts:
            try:
                a, b = int(round(float(t[0]))), int(round(float(t[1])))
            except (TypeError, ValueError, IndexError):
                valid = False
                break
            if b < a:
                a, b = b, a
            bounds.append((a, b))
        if not valid:
            out.append(item)
            continue
        start_idx = 0
        for i in range(1, len(bounds)):
            gap = bounds[i][0] - bounds[i - 1][1]
            if gap < min_gap_ms:
                continue
            if vad_gaps and not _crosses_vad_gap(bounds[i - 1][1], bounds[i][0]):
                continue
            out.append(_sub_sentence(item, units, bounds, start_idx, i))
            start_idx = i
        out.append(_sub_sentence(item, units, bounds, start_idx, len(bounds)))
    return out


def _join_units(units: list[str]) -> str:
    """Re-join alignment units into text, keeping spaces around ASCII words."""
    out = ""
    for u in units:
        if not u:
            continue
        if out and ("a" <= u[0] <= "z" or "A" <= u[0] <= "Z" or out[-1].isascii() and out[-1].isalnum()):
            out += " "
        out += u
    return out


def _sub_sentence(
    item: dict[str, Any],
    units: list[str],
    bounds: list[tuple[int, int]],
    lo: int,
    hi: int,
) -> dict[str, Any]:
    text = _join_units(units[lo:hi]).strip()
    sub = dict(item)
    sub.pop("timestamp", None)
    sub["text"] = text
    sub["start"] = bounds[lo][0]
    sub["end"] = bounds[hi - 1][1]
    return sub


# ------------------------------------------------------------- VAD regions


def run_vad(cfg: Config, models: ModelCache, profile: dict[str, Any], wav_path: Any) -> list[tuple[int, int]]:
    """Return VAD speech regions (start_ms, end_ms) on the original timeline."""
    if cfg.fake_models:
        return fake_vad_regions(wav_path)
    vad = models.vad_model(profile)
    try:
        res = vad.generate(input=str(wav_path))
    except Exception as exc:  # noqa: BLE001
        logger.warning("VAD failed: %s", exc)
        return []
    regions: list[tuple[int, int]] = []
    for item in res or []:
        for pair in item.get("value") or []:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                try:
                    s, e = int(pair[0]), int(pair[1])
                except (TypeError, ValueError):
                    continue
                if e > s:
                    regions.append((s, e))
    regions.sort()
    return regions


# ------------------------------------------------------------- ASR stage


def select_asr_input(ws: Workspace, cfg: Config, profile: dict[str, Any], state: dict[str, Any]):
    """Pick the ASR input WAV and resample to 16k mono as required.

    ASR always runs on 16 kHz audio (Super-Resolution to 48 kHz happens later,
    per segment, in the output/split stage).
    """
    asr = profile["asr"]
    source = str(asr.get("input_source") or "enhanced")
    if source == "original":
        src_rel = state["audio_original_16k"]
    else:
        src_rel = state.get("audio_enhanced") or state["audio_original_16k"]
    src_path = ws.resolve_existing(state.get("prepared_source") or src_rel)
    import soundfile as sf

    info = sf.info(str(src_path))
    if info.samplerate == 16000 and info.channels == 1:
        return src_path
    dst = ws.work_dir / "audio_asr_16k.wav"
    ffmpeg_utils.to_wav_mono(cfg, src_path, dst, sample_rate=16000)
    return dst


def run_asr(ws: Workspace, progress: ProgressReporter, cfg: Config, state: dict[str, Any]) -> None:
    profile = state["profile"]
    asr_cfg = profile["asr"]
    models: ModelCache = state["models"]
    asr_input = select_asr_input(ws, cfg, profile, state)
    state["asr_input"] = ws.rel(asr_input)
    progress.update(0.1, "加载 FunASR 模型")
    try:
        model = models.funasr(profile, with_spk=True)
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("asr", str(exc)) from exc

    def _progress_cb(current: Any = None, total: Any = None) -> None:
        try:
            if total:
                progress.update(min(0.9, 0.1 + 0.8 * float(current) / float(total)), "FunASR 识别中")
        except Exception:  # noqa: BLE001
            pass

    generate_kwargs: dict[str, Any] = {
        "batch_size_s": int(asr_cfg.get("batch_size_s", 300)),
        "sentence_timestamp": True,
        "return_spk_res": True,
    }
    if asr_cfg.get("preset_spk_num") is not None:
        generate_kwargs["preset_spk_num"] = int(asr_cfg["preset_spk_num"])
    try:
        results = model.generate(input=str(asr_input), **generate_kwargs)
    except Exception as exc:  # noqa: BLE001
        if not cfg.fake_models:
            logger.warning("ASR failed (%s); retrying once", exc)
            try:
                results = model.generate(input=str(asr_input), **generate_kwargs)
            except Exception as exc2:  # noqa: BLE001
                raise PipelineError("asr", f"FunASR failed: {exc2}") from exc2
        else:
            raise PipelineError("asr", f"FunASR fake failed: {exc}") from exc

    raw_items: list[dict[str, Any]] = []
    for item in results or []:
        if not isinstance(item, dict):
            continue
        if item.get("sentence_info"):
            raw_items.extend(item["sentence_info"])

    progress.update(0.92, "读取 VAD 语音区域")
    vad_regions = run_vad(cfg, models, profile, asr_input)

    # Split sentences that span long internal token pauses (silence gaps) so a
    # sentence never swallows seconds of silence into a single segment. When VAD
    # regions are available, only pauses crossing a VAD silence gap are split.
    split_gap_ms = int(cfg.pipeline.get("sentence_split_gap_ms", 1000))
    if split_gap_ms > 0:
        before = len(raw_items)
        raw_items = split_sentences_on_silence(
            raw_items, min_gap_ms=split_gap_ms, vad_regions=vad_regions or None
        )
        if len(raw_items) != before:
            logger.info("split %d sentence(s) at internal silence gaps", len(raw_items) - before)

    duration_ms = int(state["audio_duration_ms"])
    normalized = normalize_sentence_info(
        raw_items,
        audio_duration_ms=duration_ms,
        audio_start_ms=int(state.get("audio_start_ms", 0)),
        low_confidence_threshold=float(asr_cfg.get("low_confidence_threshold", 0.5)),
    )
    # map VAD regions back to original timeline as well
    audio_start = int(state.get("audio_start_ms", 0))
    vad_mapped = [
        (_clamp(s + audio_start, 0, duration_ms), _clamp(e + audio_start, 0, duration_ms))
        for s, e in vad_regions
    ]
    vad_mapped = [(s, e) for s, e in vad_mapped if e > s]
    state["asr_raw"] = {"sentences": normalized, "vad_regions": vad_mapped}
    from backend.services.workspace import write_json_atomic

    write_json_atomic(ws.work_dir / "asr_raw.json", state["asr_raw"])
    state["timings"]["asr"] = time.time()
    progress.update(1.0, f"ASR 完成 ({len(normalized)} 句)")
