"""Pydantic request/response and internal data models (see docs/design/04)."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Review = Literal["pending", "needs_review", "passed", "asr_error", "poor_quality", "truncated", "multiple_speakers", "excluded"]
SegmentKind = Literal["speech", "low_confidence", "non_speech"]
TaskStatus = Literal["queued", "running", "done", "failed", "interrupted", "cancelled"]
OperationStatus = Literal["queued", "running", "done", "failed"]
SCHEMA_VERSION = 1


class Segment(BaseModel):
    segment_id: str
    start_ms: int
    end_ms: int
    speaker_id: Optional[str] = None
    text: str = ""
    review: Review = "pending"
    kind: SegmentKind = "speech"
    confidence: Optional[float] = None
    gain_db: float = 0.0
    measured_lufs: Optional[float] = None
    audio_file: str = ""
    file_rev: int = 0
    edited: bool = False
    reprocessed: bool = False
    updated_at: float = 0.0
    edited_at: Optional[float] = None
    reprocessed_at: Optional[float] = None
    reprocess_options: Optional[dict[str, Any]] = None
    # API-only field, never persisted to result.json
    audio_url: Optional[str] = None


class Speaker(BaseModel):
    speaker_id: str
    display_name: str
    folder: str
    segment_count: int = 0


class EnhanceConfigSnapshot(BaseModel):
    enabled: bool
    model: Optional[str] = None


class SrConfigSnapshot(BaseModel):
    enabled: bool
    model: Optional[str] = None
    output_sr: Optional[int] = None


class AsrConfigSnapshot(BaseModel):
    engine: str = "funasr"
    model: str
    device: str = "cuda:0"
    input_source: str
    spk_mode: str


class LoudnessConfigSnapshot(BaseModel):
    enabled: bool
    target_lufs: float
    max_gain_db: float
    peak_limit_db: float


class EncodeConfigSnapshot(BaseModel):
    codec: str
    lame_q: int
    sample_rate: int


class PipelineConfigSnapshot(BaseModel):
    enhance: EnhanceConfigSnapshot
    processing: Optional[dict[str, bool]] = None
    speaker_output: Optional[EnhanceConfigSnapshot] = None
    sr: SrConfigSnapshot
    asr: AsrConfigSnapshot
    loudness: LoudnessConfigSnapshot
    encode: EncodeConfigSnapshot


class Result(BaseModel):
    schema_version: int = SCHEMA_VERSION
    task_id: str
    source_file: str
    audio_duration_ms: int
    source_sample_rate: Optional[int] = None
    source_channels: Optional[int] = None
    pipeline_config: PipelineConfigSnapshot
    speakers: list[Speaker] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    timeline_notes: list[str] = Field(default_factory=list)
    generated_at: float = 0.0
    updated_at: float = 0.0


class TaskEvent(BaseModel):
    time: float
    stage: str
    event: str
    detail: str = ""


class TaskMeta(BaseModel):
    task_id: str
    filename: str
    source_path: str
    status: TaskStatus = "queued"
    duration_ms: Optional[int] = None
    options: dict[str, Any] = Field(default_factory=dict)
    created_at: float
    updated_at: float
    events: list[TaskEvent] = Field(default_factory=list)


class ProgressState(BaseModel):
    status: TaskStatus = "queued"
    stage: Optional[str] = None
    stage_index: int = 0
    stage_count: int = 0
    stage_progress: float = 0.0
    overall_percent: float = 0.0
    message: str = ""
    error: Optional[dict[str, Any]] = None
    updated_at: float = 0.0


class Operation(BaseModel):
    op_id: str
    task_id: str
    segment_id: str
    kind: str = "segment_reprocess"
    status: OperationStatus = "queued"
    stage: Optional[str] = None
    progress: float = 0.0
    start_ms: int = 0
    end_ms: int = 0
    error: Optional[dict[str, Any]] = None
    result: Optional[dict[str, Any]] = None
    created_at: float = 0.0
    updated_at: float = 0.0
