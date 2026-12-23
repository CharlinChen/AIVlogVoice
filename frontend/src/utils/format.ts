// Formatting and presentation helpers.

export function formatTimeMs(ms: number): string {
  const total = Math.max(0, Math.round(ms / 100) / 10)
  const m = Math.floor(total / 60)
  const s = total - m * 60
  const sStr = s.toFixed(1).padStart(4, '0')
  return `${String(m).padStart(2, '0')}:${sStr}`
}

export function formatDurationMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return '--:--'
  const totalSec = Math.max(0, Math.round(ms / 1000))
  const h = Math.floor(totalSec / 3600)
  const m = Math.floor((totalSec % 3600) / 60)
  const s = totalSec % 60
  if (h > 0) return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

export function formatRange(startMs: number, endMs: number): string {
  return `${formatTimeMs(startMs)} – ${formatTimeMs(endMs)}`
}

export function formatDateTime(ts: number | null | undefined): string {
  if (!ts) return '—'
  const d = new Date(ts * 1000)
  const pad = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`
}

export const STATUS_LABEL: Record<string, string> = {
  queued: '排队中',
  running: '处理中',
  done: '已完成',
  failed: '失败',
  interrupted: '已中断',
  cancelled: '已结束',
}

export const STAGE_LABEL: Record<string, string> = {
  preprocess: '预处理',
  enhance: '降噪增强',
  pre_loudness: '整轨响度归一',
  super_resolution: '频谱超分',
  asr: 'ASR 识别',
  'normalize+contiguity': '时间轴连续化',
  split: '片段切分与编码',
  finalize: '写入结果',
}

export function stageLabel(stage: string | null | undefined): string {
  if (!stage) return ''
  return STAGE_LABEL[stage] || stage
}

const SPEAKER_PALETTE = ['#2563eb', '#db2777', '#16a34a', '#d97706', '#7c3aed', '#0891b2', '#be123c', '#4d7c0f']

export function speakerColor(speakerId: string | null | undefined): string {
  if (!speakerId) return '#6b7280'
  let hash = 0
  for (let i = 0; i < speakerId.length; i++) {
    hash = (hash * 31 + speakerId.charCodeAt(i)) >>> 0
  }
  return SPEAKER_PALETTE[hash % SPEAKER_PALETTE.length]
}

export function speakerDisplay(speakerId: string | null | undefined, speakers?: { speaker_id: string; display_name: string }[]): string {
  if (!speakerId) return '无语音'
  const spk = speakers?.find((s) => s.speaker_id === speakerId)
  return spk?.display_name || speakerId
}

export const SPEAKER_ID_RE = /^[A-Za-z0-9_-]{1,32}$/
