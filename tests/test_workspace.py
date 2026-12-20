import pytest

from backend.services import workspace as ws_mod
from backend.services.workspace import (
    Workspace,
    WorkspaceError,
    WorkspaceManager,
    read_json,
    validate_export_filename,
    validate_speaker_id,
    validate_task_id,
    write_json_atomic,
)


def test_atomic_json_roundtrip(tmp_path):
    p = tmp_path / "a" / "b.json"
    write_json_atomic(p, {"k": 1, "cn": "中文"})
    assert read_json(p) == {"k": 1, "cn": "中文"}
    # no temp leftovers
    assert [x.name for x in p.parent.iterdir()] == ["b.json"]


def test_workspace_resolve_rejects_traversal(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    ws = Workspace(root, "t1")
    assert ws.resolve("original/x.wav") == (root / "original" / "x.wav").resolve()
    for bad in ("../escape.txt", "original/../../escape", "..\\escape", "/etc/passwd", "C:/Windows/win.ini", ""):
        with pytest.raises(WorkspaceError):
            ws.resolve(bad)


def test_validators():
    validate_task_id("20261220_101500_ab12cd")
    with pytest.raises(WorkspaceError):
        validate_task_id("../etc")
    with pytest.raises(WorkspaceError):
        validate_task_id("a/b")
    assert validate_speaker_id("speaker_0") == "speaker_0"
    assert validate_speaker_id(None) is None
    with pytest.raises(WorkspaceError):
        validate_speaker_id("bad speaker")
    with pytest.raises(WorkspaceError):
        validate_speaker_id("x" * 33)
    validate_export_filename("export_20261220_101500.json")
    with pytest.raises(WorkspaceError):
        validate_export_filename("evil.json")
    with pytest.raises(WorkspaceError):
        validate_export_filename("export_20261220_101500.json/../x")


def test_manager_create_get_delete(tmp_path):
    mgr = WorkspaceManager(tmp_path / "workspaces")
    tid = mgr.new_task_id()
    ws = mgr.create(tid)
    assert ws.root.is_dir() and ws.original_dir.is_dir()
    assert mgr.get(tid).task_id == tid
    with pytest.raises(WorkspaceError) as exc:
        mgr.get("nonexistent_id")
    assert exc.value.status_code == 404
    mgr.delete(tid)
    assert not ws.root.exists()
    with pytest.raises(WorkspaceError):
        mgr.get(tid)
    # deleting a traversal-ish id rejected
    with pytest.raises(WorkspaceError):
        mgr.delete("../x")


def test_validate_result_invariants(tmp_path):
    root = tmp_path / "ws"
    (root / "output" / "speakers" / "speaker_0").mkdir(parents=True)
    (root / "output" / "non_speech").mkdir(parents=True)
    (root / "output" / "speakers" / "speaker_0" / "seg_0001.mp3").write_bytes(b"x")
    (root / "output" / "non_speech" / "seg_0002.mp3").write_bytes(b"x")
    ws = Workspace(root, "t1")
    result = {
        "audio_duration_ms": 3000,
        "speakers": [{"speaker_id": "speaker_0", "display_name": "Speaker 1", "folder": "output/speakers/speaker_0", "segment_count": 1}],
        "segments": [
            {"segment_id": "seg_0001", "start_ms": 0, "end_ms": 2000, "speaker_id": "speaker_0", "audio_file": "output/speakers/speaker_0/seg_0001.mp3"},
            {"segment_id": "seg_0002", "start_ms": 2000, "end_ms": 3000, "speaker_id": None, "audio_file": "output/non_speech/seg_0002.mp3"},
        ],
    }
    assert ws_mod.validate_result(result, ws) == []
    # break gap
    bad = {**result, "segments": [dict(result["segments"][0], end_ms=1500), result["segments"][1]]}
    issues = ws_mod.validate_result(bad, ws)
    assert any("gap/overlap" in i for i in issues)
    # missing audio
    bad2 = {**result, "segments": [result["segments"][0], dict(result["segments"][1], audio_file="output/non_speech/missing.mp3")]}
    issues2 = ws_mod.validate_result(bad2, ws)
    assert any("audio_file missing" in i for i in issues2)
