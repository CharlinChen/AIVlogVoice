"""Bounded ClearVoice inference for mono post-processing clips."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def capacity(duration_ms: int, sr: bool) -> int:
    if duration_ms <= 3000:
        return 4 if sr else 8
    if duration_ms <= 10000:
        return 2 if sr else 4
    return 2 if not sr and duration_ms <= 30000 else 1


def input_bucket(ms: int, sr: bool) -> int:
    """Match the individual model's input shape instead of extending its context."""
    if sr:
        return ms * 48 // 256  # 48 kHz, 256 samples per mel frame
    # ClearVoice's 1 s FRCRN window and 75% stride give two fixed padding
    # lengths. Beyond them the amount of padding depends on the exact input.
    return 1000 if ms < 1000 else 1750 if ms <= 1750 else ms


def groups(lengths, *, sr):
    """Lengths are sorted from shortest to longest."""
    start = 0
    while start < len(lengths):
        stop = start + 1
        while stop < len(lengths) and stop - start < capacity(lengths[stop], sr):
            if input_bucket(lengths[stop], sr) != input_bucket(lengths[start], sr):
                break
            stop += 1
        yield start, stop
        start = stop


def _superresolve(network, waves):
    """Keep padding out of each clip's bandwidth detector and mel analysis."""
    import torch
    from clearvoice.utils.decode_batch import get_mel, bandwidth_sub

    mels = [get_mel(torch.as_tensor(w, dtype=torch.float32)[None], network.args) for w in waves]
    batch = torch.cat(mels)
    encoder, generator = network.model
    predictions = generator(encoder(batch.to(network.device))).squeeze(1).cpu().numpy()
    result = []
    for audio, mel, prediction in zip(waves, mels, predictions, strict=True):
        # Use the same complete frames as file inference. Keep the original sub-hop tail.
        size = mel.shape[-1] * network.args.hop_size
        signal = bandwidth_sub(audio.astype(np.float32), prediction[:size])
        if not 0 <= len(audio) - len(signal) < network.args.hop_size:
            raise ValueError("unexpected SR output length")
        result.append(np.concatenate((signal, audio[len(signal):])))
    return result


def infer(models, pairs: list[tuple[Path, Path]], *, sr: bool):
    """Mirror ClearVoice 0.1.2 DataReader normalization and sample-rate conversion."""
    import torch
    from clearvoice.dataloader.dataloader import audio_norm

    rate = 48000 if sr else 16000
    name = "MossFormer2_SR_48K" if sr else "FRCRN_SE_16K"
    cv = models.clearvoice("speech_super_resolution" if sr else "speech_enhancement", name, rate)
    waves, gains = [], []
    for src, _ in pairs:
        wave, source_rate = sf.read(src, dtype="float64")
        if wave.ndim != 1:
            raise ValueError("expected mono audio")
        gain = 1
        if not sr and np.ptp(wave) > 0:
            wave, gain = audio_norm(wave)
        if source_rate != rate:
            import librosa
            wave = librosa.resample(wave, orig_sr=source_rate, target_sr=rate)
        waves.append(wave)
        gains.append(gain)
    with torch.no_grad():
        if sr:
            output = _superresolve(cv.models[0], waves)
        else:
            padded = np.zeros((len(waves), max(map(len, waves))), dtype=np.float32)
            for i, wave in enumerate(waves):
                padded[i, :len(wave)] = wave
            output = cv(input_path=padded)
    if len(output) != len(waves):
        raise ValueError(f"invalid {name} batch size")
    for i, (_, dst) in enumerate(pairs):
        length = len(waves[i])
        samples = output[i][:length] * gains[i]
        if samples.shape != (length,) or not np.isfinite(samples).all():
            raise ValueError(f"invalid {name} output")
        pcm = np.clip(samples * 32768, -32768, 32767).astype(np.int16)
        sf.write(dst, pcm, rate, subtype="PCM_16")


def run(models, pairs, *, sr, single):
    """Only the caller thread touches shared models. Release failed frames before retry."""
    if len(pairs) == 1:
        single(*pairs[0])
        return
    try:
        infer(models, pairs, sr=sr)
        return
    except Exception as exc:
        logger.warning("ClearVoice %s batch of %d failed, halving: %s",
                       "SR" if sr else "enhancement", len(pairs), exc)
        oom = "out of memory" in str(exc).lower() or isinstance(exc, MemoryError)
    if oom:
        from backend.pipeline.models import _release_gpu
        _release_gpu()
    mid = len(pairs) // 2
    run(models, pairs[:mid], sr=sr, single=single)
    run(models, pairs[mid:], sr=sr, single=single)
