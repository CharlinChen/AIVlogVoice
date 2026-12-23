"""Post-processing regression tests without CUDA or model downloads."""
import shutil
import threading

import soundfile as sf
import pytest

from backend.pipeline import splitter, voice_batch
from backend.services.workspace import Workspace
from backend.services.vllm_server import VllmServerManager


def test_dynamic_batches():
    assert [voice_batch.capacity(ms, False) for ms in (3000, 3001, 10001, 30001)] == [8, 4, 2, 1]
    assert [voice_batch.capacity(ms, True) for ms in (3000, 3001, 10001)] == [4, 2, 1]
    lengths = [1000] * 5 + [1030, 1030, 12000, 12000]
    assert list(voice_batch.groups(lengths, sr=True)) == [(0, 4), (4, 5), (5, 7), (7, 8), (8, 9)]
    lengths = [510, 970, 1000, 1750, 2000, 2070, 2080, 2080]
    assert list(voice_batch.groups(lengths, sr=False)) == [(0, 2), (2, 4), (4, 5), (5, 6), (6, 8)]


def test_batch_oom_halves_and_falls_back(monkeypatch):
    seen, saved = [], []

    def infer(models, pairs, *, sr):
        seen.append(len(pairs))
        if len(pairs) > 2 or pairs[0][0] == 0:
            raise RuntimeError("CUDA out of memory")
        saved.extend(pairs)

    monkeypatch.setattr(voice_batch, "infer", infer)
    monkeypatch.setattr("backend.pipeline.models._release_gpu", lambda: None)
    pairs = [(i, str(i)) for i in range(4)]
    voice_batch.run(None, pairs, sr=False, single=lambda a, b: saved.append((a, b)))
    assert seen == [4, 2, 2]
    assert saved == pairs


def test_stop_owned_respects_external_and_other_jobs(monkeypatch):
    mgr = object.__new__(VllmServerManager)
    mgr._lock = threading.RLock()
    mgr._busy = {"main": 1}
    mgr._last_pid = mgr._proc = None
    stopped = []
    monkeypatch.setattr(mgr, "stop", lambda: stopped.append(True))
    monkeypatch.setattr(mgr, "_health_ok", lambda timeout: True)
    mgr.stop_owned()
    mgr._last_pid = 1234
    mgr.mark_busy("reprocess")
    mgr.stop_owned()
    assert not stopped
    mgr.mark_idle("reprocess")
    mgr.stop_owned()
    assert stopped == [True]


def test_split_batch_and_resume(_fake_env, tmp_path, sample_wav, monkeypatch):
    cfg = _fake_env
    ws = Workspace(tmp_path, "split")
    ws.work_dir.mkdir()
    shutil.copyfile(sample_wav, ws.work_dir / "source.wav")
    opts = {stage + "_" + key: stage == "post" for stage in ("pre", "post")
            for key in ("enhance", "sr", "loudness")}
    segments = [dict(segment_id=f"seg_{i:04}", start_ms=i * 1000, end_ms=(i+1) * 1000,
                     kind="speech", speaker_id="speaker_0") for i in range(8)]
    profile = cfg.profile()
    profile["enhance"]["model"] = "FRCRN_SE_16K"
    state = dict(segments=segments, options=opts, profile=profile, models=object(),
                 audio_original_16k="work/source.wav", timings={}, resume_split=True,
                 split_fingerprint="test")
    monkeypatch.setattr(type(cfg), "fake_models", property(lambda self: False))
    monkeypatch.setattr("backend.pipeline.models._release_gpu", lambda: None)
    calls = []

    def infer(models, pairs, *, sr):
        calls.append((sr, len(pairs)))
        for src, dst in pairs:
            wave, rate = sf.read(src)
            assert len(wave) == rate == 16000
            sf.write(dst, wave.repeat(3) if sr else wave, 48000 if sr else rate)

    monkeypatch.setattr(voice_batch, "infer", infer)
    progress = type("Progress", (), {"update": lambda *args: None})()
    splitter.run_split(ws, progress, cfg, state)
    assert calls == [(False, 8), (True, 4), (True, 4)]
    calls.clear()
    paths = sorted(ws.output_dir.rglob("*.mp3"))
    assert len(paths) == 8
    assert all(sf.info(p).duration == pytest.approx(1, abs=.05) for p in paths)
    original = [p.stat().st_mtime_ns for p in paths]
    splitter.run_split(ws, progress, cfg, state)
    assert not calls
    assert [p.stat().st_mtime_ns for p in paths] == original
    paths[0].unlink()
    paths[1].write_bytes(b"bad")
    splitter.run_split(ws, progress, cfg, state)
    assert calls == [(False, 2), (True, 2)]
    assert [p.stat().st_mtime_ns for p in paths[2:]] == original[2:]
    assert all(sf.info(p).samplerate == 48000 for p in paths)
