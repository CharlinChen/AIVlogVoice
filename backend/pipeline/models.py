"""Model adapters & process-wide cache (ClearerVoice / FunASR).

Real mode uses the installed `clearvoice` and `funasr` packages. When
AIVLOG_FAKE_MODELS=1, deterministic fakes replace them so the full pipeline and
API can run without GPU or model downloads (see docs/design/02 §10).
"""
from __future__ import annotations

import gc
import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from backend.config import Config

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be loaded (configuration/GPU/network)."""


def read_clearvoice_mono(src_wav: Path, sample_rate: int, *, normalize: bool) -> tuple[np.ndarray, float]:
    """Decode WAV samples using their declared format, preserving float headroom."""
    wave, source_rate = sf.read(src_wav, dtype="float32")
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        raise ValueError("expected finite mono audio")
    gain = 1.0
    if normalize and np.ptp(np.abs(wave)) > 0:
        from clearvoice.dataloader.dataloader import audio_norm

        wave, gain = audio_norm(wave.astype(np.float64))
    if source_rate != sample_rate:
        import librosa

        wave = librosa.resample(wave, orig_sr=source_rate, target_sr=sample_rate)
    return wave.astype(np.float32, copy=False), gain


def restore_sr_tail(samples: np.ndarray, source: np.ndarray, hop_size: int) -> np.ndarray:
    """Keep the source tail when SR stops at its last complete analysis frame."""
    missing = len(source) - len(samples)
    if not 0 <= missing < hop_size:
        raise ValueError("unexpected SR output length")
    if not missing:
        return samples
    end = len(samples)
    overlap = min(end, hop_size)
    fade = np.linspace(0, 1, overlap, dtype=np.float32)
    seam = samples[end - overlap:] * (1 - fade) + source[end - overlap:end] * fade
    return np.concatenate((samples[:end - overlap], seam, source[end:]))


def process_clearvoice_file(
    cv: Any, src_wav: Path, dst_wav: Path, *, fake: bool, normalize: bool = False, sr: bool = False,
) -> None:
    """Use the pinned ClearVoice single-clip decoder with float samples and WAV output."""
    if fake:
        cv.write(cv(input_path=str(src_wav), online_write=False), output_path=str(dst_wav))
        return

    import torch
    from clearvoice.utils.decode import decode_one_audio

    network = cv.models[0]
    rate = network.args.sampling_rate
    wave, gain = read_clearvoice_mono(src_wav, rate, normalize=normalize)
    model_input = wave
    if getattr(network.args, "network", None) == "MossFormerGAN_SE_16K":
        if not np.any(wave):
            # GAN normalizes by waveform energy, which is zero on silent input.
            sf.write(dst_wav, wave, rate, subtype="FLOAT")
            return
        if wave.size < rate:
            model_input = np.pad(wave, (0, rate - wave.size))
    with torch.no_grad():
        enhanced = decode_one_audio(network.model, network.device, model_input[None, :], network.args)
    samples = np.asarray(enhanced, dtype=np.float32)[:len(wave)] * gain
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("invalid ClearVoice output")
    if sr and len(samples) != len(wave):
        samples = restore_sr_tail(samples, wave, network.args.hop_size)
    sf.write(dst_wav, samples, rate, subtype="FLOAT")


# ---------------------------------------------------------------- fakes


class FakeClearVoice:
    """Stand-in for clearvoice.ClearVoice with the same call surface."""

    def __init__(self, task: str, model_names: list[str], sample_rate: int):
        self.task = task
        self.model_names = list(model_names)
        self.sample_rate = sample_rate

    def __call__(self, input_path: str, online_write: bool = False, output_path: str | None = None) -> dict[str, Any]:
        return {"input_path": str(input_path), "output_path": output_path, "task": self.task}

    def write(self, results: Any, output_path: str) -> None:
        src = Path(results["input_path"]) if isinstance(results, dict) else Path(str(results))
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        audio, sr = sf.read(src, dtype="float32")
        if self.task == "speech_super_resolution":
            if audio.ndim > 1:
                audio = audio[:, 0]
            ratio = self.sample_rate / float(sr)
            if abs(ratio - 1.0) > 1e-6 and audio.size:
                new_len = max(1, int(round(audio.size * ratio)))
                x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
                x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
                audio = np.interp(x_new, x_old, audio).astype(np.float32)
            sr = self.sample_rate
        sf.write(dst, audio, sr, subtype="FLOAT")


def _fake_sentence_plan(duration_ms: int, *, with_spk: bool) -> list[dict[str, Any]]:
    """Deterministic sentence layout for fake models.

    Repeats an 8 second cycle:
      [200, 2200)  -> speaker_0 "今天我们来测试这款设备。"
      [3200, 5400) -> speaker_1 "看起来声音效果不错。"
    Gaps (0..200, 2200..3200, 5400..8000) exercise non_speech/low_confidence.
    """
    items: list[dict[str, Any]] = []
    cycle = 8000
    texts = ["今天我们来测试这款设备。", "看起来声音效果不错。"]
    bounds = [(200, 2200), (3200, 5400)]
    base = 0
    while base < duration_ms:
        for idx, (s, e) in enumerate(bounds):
            start = min(base + s, duration_ms)
            end = min(base + e, duration_ms)
            if end - start < 150:
                continue
            item: dict[str, Any] = {
                "start": start,
                "end": end,
                "text": texts[idx % len(texts)],
                "confidence": 0.93 if idx == 0 else 0.88,
            }
            if with_spk:
                item["spk"] = idx % 2
            items.append(item)
        base += cycle
    return items


class FakeFunASR:
    """Stand-in for funasr.AutoModel.generate used in fake mode."""

    def __init__(self, *, with_spk: bool):
        self.with_spk = with_spk

    def generate(self, input: Any, **kwargs: Any) -> list[dict[str, Any]]:
        import soundfile as sf

        path = input if isinstance(input, (str, os.PathLike)) else None
        duration_ms = 0
        if path is not None and Path(path).is_file():
            info = sf.info(str(path))
            duration_ms = int(round(info.frames / float(info.samplerate) * 1000.0))
        elif isinstance(input, np.ndarray):
            duration_ms = int(round(len(input) / 16000.0 * 1000.0))
        if duration_ms <= 0:
            return [{"key": "fake", "text": "", "sentence_info": []}]
        if self.with_spk:
            items = _fake_sentence_plan(duration_ms, with_spk=True)
        else:
            first = _fake_sentence_plan(duration_ms, with_spk=False)
            if first:
                items = [
                    {
                        "start": first[0]["start"],
                        "end": first[-1]["end"],
                        "text": "".join(i["text"] for i in first),
                        "confidence": 0.9,
                    }
                ]
            else:
                items = []
        return [{"key": "fake", "text": "".join(i.get("text", "") for i in items), "sentence_info": items}]


def fake_vad_regions(wav_path: Path) -> list[tuple[int, int]]:
    import soundfile as sf

    info = sf.info(str(wav_path))
    duration_ms = int(round(info.frames / float(info.samplerate) * 1000.0))
    items = _fake_sentence_plan(duration_ms, with_spk=True)
    return [(i["start"], i["end"]) for i in items]


def fake_moss_segments(
    *,
    chunk_audio_ms: int,
    chunk_start_ms: int,
    ref_total_ms: int = 0,
    ref_count: int = 0,
) -> list[dict[str, Any]]:
    """Deterministic MOSS-like response for one chunk (times relative to the sent audio).

    Repeats an 8 s cycle with S01/S02; when a reference prefix is present the
    labels still use S01/S02 (the caller maps them to the reference speakers).
    """
    out: list[dict[str, Any]] = []
    cycle = 8000
    texts = ["今天我们来测试这款设备。", "看起来声音效果不错。"]
    bounds = [(200, 2200), (3200, 5400)]
    local = 0
    idx = 0
    while local < chunk_audio_ms:
        for j, (s, e) in enumerate(bounds):
            start = local + s
            end = min(local + e, chunk_audio_ms)
            if end - start < 150:
                continue
            out.append(
                {
                    "start": round((start + ref_total_ms) / 1000.0, 3),
                    "end": round((end + ref_total_ms) / 1000.0, 3),
                    "text": texts[(idx + j) % len(texts)],
                    "speaker": "S01" if j == 0 else "S02",
                }
            )
        local += cycle
        idx += 1
    return out


# ---------------------------------------------------------------- real adapters


class ModelCache:
    """Thread-safe model cache with LRU eviction and CUDA cache release."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._lock = threading.RLock()
        self._clearvoice: dict[tuple[str, str, int], Any] = {}
        self._clearvoice_order: list[tuple[str, str, int]] = []
        self._funasr: dict[tuple[Any, ...], Any] = {}
        self._vad: dict[tuple[str, str], Any] = {}
        self._speaker: tuple[tuple[str, str], Any] | None = None
        self.max_clearvoice = 2
        self.max_funasr = 2

    # -- ClearerVoice ------------------------------------------------
    def clearvoice(self, task: str, model_name: str, sample_rate: int) -> Any:
        if self.cfg.fake_models:
            return FakeClearVoice(task, [model_name], sample_rate)
        from backend.config import setup_model_env

        setup_model_env(self.cfg)
        key = (task, model_name, int(sample_rate))
        with self._lock:
            cached = self._clearvoice.get(key)
            if cached is not None:
                self._touch_cv(key)
                return cached
            self._evict_if_needed(self.max_clearvoice - 1, self._clearvoice_order)
            try:
                ckpt_root = self.cfg.model_cache_dir / "clearvoice"
                ckpt_target = self.cfg.model_cache_dir / "clearvoice" / "checkpoints" / model_name
                prev_cwd = os.getcwd()
                os.makedirs(str(ckpt_root), exist_ok=True)
                os.chdir(str(ckpt_root))
                try:
                    from clearvoice import ClearVoice

                    if not ckpt_target.exists():
                        from huggingface_hub import snapshot_download

                        snapshot_download(repo_id=f"alibabasglab/{model_name}", local_dir=str(ckpt_target))
                    cv = ClearVoice(task=task, model_names=[model_name])
                finally:
                    os.chdir(prev_cwd)
            except Exception as exc:  # noqa: BLE001 - model load can fail many ways
                raise ModelLoadError(f"failed to load ClearerVoice model {model_name}: {exc}") from exc
            self._clearvoice[key] = cv
            self._clearvoice_order.append(key)
            return cv

    def _touch_cv(self, key: tuple[str, str, int]) -> None:
        try:
            self._clearvoice_order.remove(key)
        except ValueError:
            pass
        self._clearvoice_order.append(key)

    def _evict_if_needed(self, limit: int, order: list[Any]) -> None:
        while len(order) > limit:
            old = order.pop(0)
            self._clearvoice.pop(old, None)
            _release_gpu()

    # -- FunASR --------------------------------------------------------
    def funasr(self, profile: dict[str, Any], *, with_spk: bool) -> Any:
        asr = profile.get("asr", {})
        device = str(asr.get("device") or "cuda:0")
        # In fake mode or when no GPU is available, fall back gracefully in fake only.
        if self.cfg.fake_models:
            return FakeFunASR(with_spk=with_spk)
        from backend.config import setup_model_env

        setup_model_env(self.cfg)
        kwargs: dict[str, Any] = {
            "model": asr.get("model", "paraformer-zh"),
            "vad_model": asr.get("vad_model"),
            "punc_model": asr.get("punc_model"),
            "device": device,
            "disable_update": True,
        }
        if with_spk:
            kwargs["spk_model"] = asr.get("spk_model", "cam++")
            kwargs["spk_mode"] = asr.get("spk_mode", "punc_segment")
            kwargs["max_num_spks"] = int(asr.get("max_num_spks", 8))
        # drop None values so AutoModel does not try to load a None model
        kwargs = {k: v for k, v in kwargs.items() if v is not None or k in {"disable_update"}}
        key = (with_spk, tuple(sorted((k, str(v)) for k, v in kwargs.items())))
        with self._lock:
            cached = self._funasr.get(key)
            if cached is not None:
                return cached
            while len(self._funasr) >= self.max_funasr:
                self._funasr.pop(next(iter(self._funasr)))
                _release_gpu()
            try:
                from funasr import AutoModel

                model = AutoModel(**kwargs)
                if with_spk:
                    # Replace FunASR's ClusterBackend (whose UMAP+HDBSCAN branch collapses
                    # long-audio embeddings) with chunked spectral clustering.
                    from backend.pipeline.speaker_cluster import build_chunked_cluster

                    model.cb_model = build_chunked_cluster(asr)
            except Exception as exc:  # noqa: BLE001
                raise ModelLoadError(f"failed to load FunASR model: {exc}") from exc
            self._funasr[key] = model
            return model

    def speaker_encoder(self, profile: dict[str, Any]) -> Any:
        from backend.config import setup_model_env

        asr = profile["asr"]
        key = (str(asr.get("spk_model") or "cam++"), str(asr.get("device") or "cuda:0"))
        with self._lock:
            if self._speaker is None or self._speaker[0] != key:
                setup_model_env(self.cfg)
                from funasr import AutoModel

                self._speaker = (key, AutoModel(model=key[0], device=key[1], disable_update=True))
            return self._speaker[1]

    def vad_model(self, profile: dict[str, Any]) -> Any:
        asr = profile.get("asr", {})
        vad_name = str(asr.get("vad_model") or "fsmn-vad")
        if self.cfg.fake_models:
            return {"fake_vad": True, "model": vad_name}
        from backend.config import setup_model_env

        setup_model_env(self.cfg)
        key = (vad_name, "cpu")
        with self._lock:
            cached = self._vad.get(key)
            if cached is not None:
                return cached
            try:
                from funasr import AutoModel

                model = AutoModel(model=vad_name, device="cpu", disable_update=True)
            except Exception as exc:  # noqa: BLE001
                raise ModelLoadError(f"failed to load VAD model {vad_name}: {exc}") from exc
            self._vad[key] = model
            return model

    def release_all(self) -> None:
        with self._lock:
            self._clearvoice.clear()
            self._clearvoice_order.clear()
            self._funasr.clear()
            self._vad.clear()
            self._speaker = None
        _release_gpu()


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
