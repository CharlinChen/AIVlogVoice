"""ffmpeg/ffprobe subprocess helpers, always invoked with argument arrays (no shell)."""
from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

from backend.config import Config

logger = logging.getLogger(__name__)


def float_wav_format(frames: int) -> str:
    """Select an RF64 container when a mono float WAV could outgrow RIFF."""
    return "RF64" if frames * 4 + 4096 >= 2**32 else "WAV"


class FfmpegError(RuntimeError):
    def __init__(self, message: str, *, returncode: int = 1, stderr: str = ""):
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


def _binaries(cfg: Config) -> tuple[str, str]:
    ff = cfg.ffmpeg.get("bin") or "ffmpeg"
    fp = cfg.ffmpeg.get("ffprobe_bin") or "ffprobe"
    return ff, fp


def run_checked(cmd: Sequence[str], *, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise FfmpegError(f"executable not found: {cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise FfmpegError(f"command timed out: {cmd[0]}") from exc
    if proc.returncode != 0:
        raise FfmpegError(
            f"command failed ({proc.returncode}): {' '.join(map(str, cmd[:6]))}",
            returncode=proc.returncode,
            stderr=proc.stderr or "",
        )
    return proc


def run_ffmpeg(cfg: Config, args: Sequence[str], *, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    ff, _ = _binaries(cfg)
    return run_checked([ff, "-hide_banner", "-nostdin", "-loglevel", "error", *args], timeout=timeout)


def probe_audio(cfg: Config, path: Path) -> dict[str, Any]:
    """Read duration, audio start time, first audio stream sample rate/channels."""
    _, fp = _binaries(cfg)
    proc = run_checked(
        [
            fp,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "format=duration,start_time:stream=codec_type,sample_rate,channels,start_time",
            "-of",
            "json",
            str(path),
        ],
        timeout=120,
    )
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise FfmpegError(f"ffprobe returned invalid JSON for {path.name}") from exc
    streams = data.get("streams") or []
    audio_streams = [s for s in streams if s.get("codec_type") == "audio" or s.get("sample_rate")]
    if not audio_streams:
        raise FfmpegError(f"no audio stream found in {path.name}")
    stream = audio_streams[0]
    fmt = data.get("format") or {}
    duration_raw = fmt.get("duration")
    if duration_raw is None:
        raise FfmpegError(f"could not determine duration for {path.name}")
    duration_sec = float(duration_raw)
    if duration_sec <= 0:
        raise FfmpegError(f"audio duration must be > 0 for {path.name}")
    start_raw = fmt.get("start_time") or stream.get("start_time") or "0"
    try:
        start_sec = float(start_raw)
    except (TypeError, ValueError):
        start_sec = 0.0
    if start_sec < 0:
        start_sec = 0.0
    return {
        "duration_ms": int(round(duration_sec * 1000)),
        "audio_start_ms": int(round(start_sec * 1000)),
        "source_sample_rate": int(float(stream.get("sample_rate") or 0)) or None,
        "source_channels": int(stream.get("channels") or 0) or None,
    }


def to_wav_mono(cfg: Config, src: Path, dst: Path, *, sample_rate: int, channels: int = 1) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    run_ffmpeg(
        cfg,
        [
            "-y",
            "-i",
            str(src),
            "-vn",
            "-map",
            "0:a:0",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_f32le",
            "-rf64",
            "auto",
            str(tmp),
        ],
        timeout=3600,
    )
    tmp.replace(dst)


def cut_wav(
    cfg: Config,
    src: Path,
    dst: Path,
    *,
    start_ms: int,
    end_ms: int,
    sample_rate: int | None = None,
    channels: int | None = 1,
) -> None:
    """Cut [start_ms, end_ms) into a float WAV, sample-accurate via atrim."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    # Seek within WAV inputs before trimming so batch cuts near the end do not
    # repeatedly decode the full recording. WAV starts at timestamp zero.
    seek_ms = max(0, start_ms - 1000) if src.suffix.lower() == ".wav" else 0
    start_s = (start_ms - seek_ms) / 1000.0
    end_s = (end_ms - seek_ms) / 1000.0
    filters = [f"atrim=start={start_s:.6f}:end={end_s:.6f}", "asetpts=PTS-STARTPTS"]
    args = ["-y"]
    if seek_ms:
        args += ["-ss", f"{seek_ms / 1000.0:.3f}"]
    args += ["-i", str(src), "-vn", "-map", "0:a:0"]
    if sample_rate:
        args += ["-ar", str(sample_rate)]
    if channels is not None:
        args += ["-ac", str(channels)]
    args += ["-af", ",".join(filters), "-c:a", "pcm_f32le", "-rf64", "auto", str(tmp)]
    run_ffmpeg(cfg, args, timeout=600)
    if not tmp.is_file() or tmp.stat().st_size == 0:
        raise FfmpegError(f"failed to cut segment [{start_ms}, {end_ms}) from {src.name}")
    tmp.replace(dst)


def encode_mp3(cfg: Config, wav: Path, dst: Path, *, sample_rate: int | None = None) -> None:
    """Encode WAV to MP3 (DVD quality VBR) via libmp3lame.

    ``sample_rate`` defaults to ``encode.sample_rate`` (48 kHz); pass the WAV's
    own rate to preserve it (e.g. non-speaker 16 kHz segments are not upsampled).
    """
    codec = cfg.encode.get("codec", "libmp3lame")
    lame_q = int(cfg.encode.get("lame_q", 4))
    sr = int(sample_rate or cfg.encode.get("sample_rate", 48000))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.mp3")
    run_ffmpeg(
        cfg,
        [
            "-y",
            "-i",
            str(wav),
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-af",
            f"aformat=channel_layouts=mono,aresample={sr},alimiter=limit=1:level=false:latency=true",
            "-c:a",
            codec,
            "-q:a",
            str(lame_q),
            str(tmp),
        ],
        timeout=600,
    )
    tmp.replace(dst)


def measure_loudness(cfg: Config, wav: Path) -> tuple[float | None, float | None]:
    """Return (integrated_lufs, true_peak_dbfs) measured by ebur128; None if unparsable."""
    ff, _ = _binaries(cfg)
    try:
        proc = subprocess.run(
            [ff, "-hide_banner", "-nostats", "-i", str(wav), "-af", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None, None
    stderr = proc.stderr or ""
    summary = stderr.rsplit("Summary:", 1)[-1]
    m_i = re.search(r"I:\s*(-?[0-9.]+|-[a-zA-Z]+|inf)\s*LUFS", summary)
    m_p = re.search(r"Peak:\s*(-?[0-9.]+|-[a-zA-Z]+|inf)\s*dBFS", summary)
    integrated = _parse_float(m_i.group(1)) if m_i else None
    peak = _parse_float(m_p.group(1)) if m_p else None
    if integrated is None and peak is None:
        logger.warning("could not parse ebur128 output for %s", wav.name)
    return integrated, peak


def _parse_float(token: str) -> float | None:
    token = token.strip().lower()
    if token in {"-inf", "inf"}:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def apply_gain_limiter(cfg: Config, src_wav: Path, dst_wav: Path, *, gain_db: float, limit_linear: float) -> None:
    """Apply gain and a limiter, retaining float WAV precision."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_wav.with_name(dst_wav.stem + ".tmp" + dst_wav.suffix)
    aff = f"volume={gain_db:.3f}dB,alimiter=limit={limit_linear:.4f}:level=false:latency=true"
    run_ffmpeg(
        cfg,
        ["-y", "-i", str(src_wav), "-vn", "-af", aff, "-c:a", "pcm_f32le", "-rf64", "auto", str(tmp)],
        timeout=300,
    )
    tmp.replace(dst_wav)
