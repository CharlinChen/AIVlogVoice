import { apiFetch } from './client'
import type {
  ExportMeta,
  Operation,
  PublicConfig,
  ResultData,
  Segment,
  SegmentReprocessOptions,
  Speaker,
  SpeakerReview,
  TimelineKind,
  TaskDetail,
  TaskSummary,
  TaskOptions,
} from '../types'

export function listTasks(): Promise<TaskSummary[]> {
  return apiFetch('/api/tasks')
}

export function getTask(taskId: string): Promise<TaskDetail> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}`)
}

export function deleteTask(taskId: string): Promise<void> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}`, { method: 'DELETE' })
}

export function retryTask(taskId: string): Promise<{ task_id: string; status: string }> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/retry`, { method: 'POST' })
}

export function cancelTask(taskId: string): Promise<{ task_id: string; status: 'cancelled' }> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/cancel`, { method: 'POST' })
}

export function getResult(taskId: string): Promise<ResultData> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/result`)
}

export function exportTask(taskId: string): Promise<ExportMeta> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/export`, { method: 'POST' })
}

export function exportReview(taskId: string, speaker: string, ids: string[]): Promise<ExportMeta> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/export-review`, {
    method: 'POST',
    body: JSON.stringify({ speaker, segment_ids: ids }),
  })
}

export function getPublicConfig(): Promise<PublicConfig> {
  return apiFetch('/api/config')
}

export function uploadTask(
  file: File,
  onProgress?: (percent: number) => void,
  signal?: AbortSignal,
  options?: TaskOptions,
): Promise<{ task_id: string; status: string; filename: string }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/tasks')
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100))
      }
    }
    xhr.onload = () => {
      let data: any = null
      try {
        data = JSON.parse(xhr.responseText)
      } catch {
        data = null
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data)
      } else {
        const err = data?.error || { code: 'http_error', message: `HTTP ${xhr.status}` }
        reject(Object.assign(new Error(err.message || '上传失败'), { status: xhr.status, code: err.code }))
      }
    }
    xhr.onerror = () => reject(Object.assign(new Error('网络连接失败'), { status: 0, code: 'network_error' }))
    xhr.onabort = () => reject(Object.assign(new Error('上传已取消'), { status: 0, code: 'aborted' }))
    const form = new FormData()
    form.append('file', file)
    for (const [name, value] of Object.entries(options ?? {})) {
      if (value !== undefined) form.append(name, String(value))
    }
    xhr.send(form)
  })
}

export function listSpeakers(taskId: string): Promise<Speaker[]> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/speakers`)
}

export function createSpeaker(taskId: string, speakerId: string, displayName?: string): Promise<Speaker> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/speakers`, {
    method: 'POST',
    body: JSON.stringify({ speaker_id: speakerId, display_name: displayName }),
  })
}

export function getSegment(taskId: string, segmentId: string): Promise<Segment> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/segments/${encodeURIComponent(segmentId)}`)
}

export function patchSegment(taskId: string, segmentId: string, body: { review?: Segment['review']; text?: string; speaker_id?: string | null }): Promise<Segment> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/segments/${encodeURIComponent(segmentId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  })
}

export type TimelineBlock = Pick<Segment, 'start_ms' | 'end_ms' | 'speaker_id' | 'text' | 'review'> & { review_override?: boolean }

export function repartition(taskId: string, segmentId: string, before: Segment[], blocks: TimelineBlock[]) {
  return apiFetch<{ segments: Segment[] }>(`/api/tasks/${encodeURIComponent(taskId)}/segments/${encodeURIComponent(segmentId)}/repartition`, {
    method: 'POST',
    body: JSON.stringify({ before, blocks }),
  })
}

export function reprocessSegment(taskId: string, segmentId: string, body: {
  start_ms?: number
  end_ms?: number
  tail_extension_ms?: number
  options?: SegmentReprocessOptions
}): Promise<{ op_id: string; status: string }> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/segments/${encodeURIComponent(segmentId)}/reprocess`, {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export function getOperation<Result = NonNullable<Operation['result']>>(opId: string): Promise<Operation<Result>> {
  return apiFetch(`/api/operations/${encodeURIComponent(opId)}`)
}

export function startTimelineJob(
  taskId: string, kind: TimelineKind,
  body?: { options: SegmentReprocessOptions; short_gap_ms: number }
    | { options: SegmentReprocessOptions; speaker_id: string | null },
): Promise<{ op_id: string }> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/timeline/${kind}`, {
    method: 'POST', body: body ? JSON.stringify(body) : undefined,
  })
}

export function applySpeakerChanges(taskId: string, opId: string, segmentIds: string[], all: boolean):
Promise<{ accepted: number; result: SpeakerReview }> {
  return apiFetch(`/api/tasks/${encodeURIComponent(taskId)}/timeline/speaker_recluster/${encodeURIComponent(opId)}/apply`, {
    method: 'POST', body: JSON.stringify({ segment_ids: segmentIds, accept_all: all }),
  })
}
