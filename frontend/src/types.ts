// API types matching docs/design/04 (snake_case JSON contract)

export type SegmentKind = 'speech' | 'low_confidence' | 'non_speech'
export type TaskStatus = 'queued' | 'running' | 'done' | 'failed' | 'interrupted' | 'cancelled'
export type OperationStatus = 'queued' | 'running' | 'done' | 'failed'
export type TimelineKind = 'speaker_recluster' | 'segment_optimize' | 'speaker_postprocess'

export const reviewLabels = {
  pending: '未校验',
  needs_review: '待重校验',
  passed: '通过',
  asr_error: 'ASR错误',
  poor_quality: '音频质量差',
  truncated: '音频截断',
  multiple_speakers: '多说话人',
  excluded: '不导出',
} as const
export type Review = keyof typeof reviewLabels

export interface Segment {
  review?: Review
  segment_id: string
  start_ms: number
  end_ms: number
  speaker_id: string | null
  text: string
  kind: SegmentKind
  confidence: number | null
  gain_db: number
  measured_lufs: number | null
  audio_file: string
  audio_url?: string
  file_rev: number
  edited: boolean
  reprocessed: boolean
  updated_at: number
  edited_at?: number | null
  reprocessed_at?: number | null
  reprocess_options?: SegmentReprocessOptions
  speakers?: Speaker[]
}

export interface Speaker {
  speaker_id: string
  display_name: string
  folder: string
  segment_count: number
}

export interface PipelineConfigSnapshot {
  enhance: { enabled: boolean; model: string | null }
  processing?: TaskOptions | null
  speaker_output?: { enabled: boolean; model: string | null } | null
  sr: { enabled: boolean; model: string | null; output_sr: number | null }
  asr: { engine?: string; model: string; device: string; input_source: string; spk_mode: string }
  loudness: { enabled: boolean; target_lufs: number; max_gain_db: number; peak_limit_db: number }
  encode: { codec: string; lame_q: number; sample_rate: number }
}

export interface ResultData {
  schema_version: number
  task_id: string
  source_file: string
  audio_duration_ms: number
  source_sample_rate: number | null
  source_channels: number | null
  pipeline_config: PipelineConfigSnapshot
  speakers: Speaker[]
  segments: Segment[]
  timeline_notes: string[]
  generated_at: number
  updated_at: number
}

export interface OperationRef {
  op_id: string
  segment_id: string | null
  kind?: 'segment_reprocess' | TimelineKind
  status: OperationStatus
  stage: string | null
  progress?: number
  error?: ApiErrorBody | null
}

export interface TaskSummary {
  task_id: string
  filename: string
  duration_ms: number | null
  status: TaskStatus
  stage: string | null
  overall_percent: number
  message?: string
  error?: ApiErrorBody | null
  options?: TaskOptions
  created_at: number
  updated_at: number
}

export interface TaskOptions {
  enhance?: boolean
  enhance_model?: string
  pre_enhance?: boolean
  pre_sr?: boolean
  pre_loudness?: boolean
  post_enhance?: boolean
  post_sr?: boolean
  post_loudness?: boolean
  asr_engine?: AsrEngine
}

export interface SegmentEnhancement {
  model: string
  chunk_ms: number
  overlap_ms: number
  max_gain_db: number
  peak_dbfs: number
}

export interface SegmentReprocessOptions extends Omit<TaskOptions, 'asr_engine'> {
  asr_engine?: AsrEngine | 'skip'
  enhancement?: SegmentEnhancement
}

export type AsrEngine = 'funasr' | 'moss'

export type MossState = 'stopped' | 'starting' | 'running' | 'stopping'

export interface MossStatus {
  state: MossState
  base_url: string
  pid: number | null
  model: string
  error: { code?: string; message?: string } | null
  available?: boolean
  unavailable_reason?: string | null
  busy?: boolean
  fake_models?: boolean
}

export interface TaskDetail extends TaskSummary {
  operations: OperationRef[]
}

interface ClipOperationResult {
  text?: string
  kind?: SegmentKind
  confidence?: number | null
  gain_db?: number
  start_ms?: number
  end_ms?: number
}

export interface SpeakerChange {
  segment_id: string
  start_ms: number
  end_ms: number
  text: string
  from_speaker_id: string | null
  to_speaker_id: string
  file_rev: number
}

export interface SpeakerReview {
  changes: SpeakerChange[]
  analyzed: number
  skipped: number
  unavailable: number
  audio_source?: 'output'
  review_version?: number
  accepted_ids?: string[]
}

export interface OptimizationSummary {
  changed_segments: number
  removed_segments: number
}

export interface PostprocessSummary {
  processed_segments: number
}

export interface Operation<Result = ClipOperationResult> {
  op_id: string
  task_id: string
  segment_id: string | null
  status: OperationStatus
  stage: string | null
  progress: number
  message?: string | null
  start_ms?: number
  end_ms?: number
  error?: ApiErrorBody | null
  result?: Result | null
  created_at: number
  updated_at: number
}

export interface ApiErrorBody {
  code: string
  message: string
  detail?: unknown
  /** stage name when reported by pipeline progress (progress.json error shape) */
  stage?: string | null
  time?: number
}

export interface ExportMeta {
  filename: string
  download_url: string
  segment_count: number
  exported_at: string
}

export interface PublicConfig {
  processing_options?: boolean
  segment_reprocess_options?: boolean
  segment_enhancement?: { models: string[]; defaults: SegmentEnhancement }
  model_profile: string
  profiles: string[]
  profile: {
    enhance: { enabled: boolean; model: string | null }
    sr: { enabled: boolean; model: string | null; output_sr: number | null }
    asr: { device: string; model: string; vad_model?: string; punc_model?: string; spk_model?: string; spk_mode?: string; input_source: string; low_confidence_threshold: number }
  }
  moss?: {
    available: boolean
    unavailable_reason: string | null
    chunk_ms: number
    overlap_ms: number
  }
  pipeline: Record<string, unknown>
  loudness: Record<string, unknown>
  encode: Record<string, unknown>
  reprocess: Record<string, unknown>
  limits: { max_upload_mb: number }
}
