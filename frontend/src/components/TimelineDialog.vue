<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'
import { errorMessage } from '../api/client'
import { applySpeakerChanges, getOperation, getPublicConfig, startTimelineJob } from '../api/tasks'
import { useAudioPlayer } from '../composables/useAudioPlayer'
import type {
  Operation, OptimizationSummary, PostprocessSummary, PublicConfig, SegmentReprocessOptions, Speaker,
  SpeakerChange, SpeakerReview, TaskDetail, TimelineKind,
} from '../types'
import { formatRange } from '../utils/format'
import { reprocessFormOptions, reprocessPayload } from '../utils/reprocessOptions'
import AudioPlayerButton from './AudioPlayerButton.vue'
import ProgressBar from './ProgressBar.vue'
import ReprocessOptionsFields from './ReprocessOptionsFields.vue'
import SpeakerTag from './SpeakerTag.vue'

type TimelineResult = SpeakerReview | OptimizationSummary | PostprocessSummary

const props = defineProps<{ taskId: string; task: TaskDetail; speakers: Speaker[] }>()
const emit = defineEmits<{ started: []; changed: [] }>()
const dialog = ref<HTMLDialogElement | null>(null)
const kind = ref<TimelineKind>('speaker_recluster')
const operation = ref<Operation<TimelineResult> | null>(null)
const postprocessSpeaker = ref('')
const config = ref<PublicConfig | null>(null)
const options = ref<SegmentReprocessOptions>({})
const shortGapMs = ref(500)
const maxShortGapMs = 2000
const selected = ref(new Set<string>())
const working = ref(false)
const polling = ref(false)
const error = ref('')
const saved = ref('')
const page = ref(0)
const pageSize = 40
let timer: number | undefined
let generation = 0

const { pause, playError, playingSegmentId } = useAudioPlayer()
const isReview = computed(() => kind.value === 'speaker_recluster')
const isPostprocess = computed(() => kind.value === 'speaker_postprocess')
const availableSpeakers = computed(() => props.speakers.filter(speaker => speaker.segment_count > 0))
const review = computed(() => {
  const result = isReview.value ? operation.value?.result as SpeakerReview | undefined : undefined
  return result?.audio_source === 'output' && result.review_version === 2 ? result : undefined
})
const summary = computed(() => kind.value === 'segment_optimize' ? operation.value?.result as OptimizationSummary | undefined : undefined)
const postprocessSummary = computed(() => isPostprocess.value ? operation.value?.result as PostprocessSummary | undefined : undefined)
const pending = computed(() => {
  const accepted = new Set(review.value?.accepted_ids)
  return review.value?.changes.filter(change => !accepted.has(change.segment_id)) ?? []
})
const visibleChanges = computed(() => pending.value.slice(page.value * pageSize, (page.value + 1) * pageSize))
const pageCount = computed(() => Math.ceil(pending.value.length / pageSize))
const titles: Record<TimelineKind, string> = {
  speaker_recluster: '说话人重聚类', segment_optimize: '分段优化', speaker_postprocess: '重新后处理',
}
const title = computed(() => titles[kind.value])
const speakerNames = computed(() => new Map(props.speakers.map(speaker => [speaker.speaker_id, speaker.display_name])))

function speakerName(id: string | null): string {
  if (!id) return '未分配'
  const number = /^speaker_(\d+)$/.exec(id)?.[1]
  return speakerNames.value.get(id) || (number === undefined ? id : `Speaker ${Number(number) + 1}`)
}

function stopPolling() {
  generation += 1
  window.clearTimeout(timer)
  polling.value = false
}

function pausePreview() {
  if (playingSegmentId.value?.startsWith('speaker-review:')) pause()
}

function close() {
  stopPolling()
  pausePreview()
}

function open(mode: TimelineKind, speakerId?: string | null) {
  if (!dialog.value || dialog.value.open) return
  pause()
  kind.value = mode
  postprocessSpeaker.value = availableSpeakers.value.find(speaker => speaker.speaker_id === speakerId)?.speaker_id ?? ''
  operation.value = null
  selected.value = new Set()
  page.value = 0
  error.value = ''
  saved.value = ''
  dialog.value.showModal()
  const recent = [...props.task.operations].reverse().find(op => op.kind === mode)
  if (recent && (recent.status === 'queued' || recent.status === 'running'
    || (isReview.value && recent.status === 'done') || (isPostprocess.value && recent.status === 'failed'))) {
    track(recent.op_id, true)
  } else if (isReview.value) {
    void start()
  } else {
    void configure()
  }
}

async function configure() {
  operation.value = null
  error.value = ''
  config.value = null
  working.value = true
  try {
    config.value = await getPublicConfig()
    options.value = reprocessFormOptions(config.value, props.task.options)
    if (isPostprocess.value) {
      const saved = props.task.options
      options.value = {
        enhancement: options.value.enhancement,
        post_enhance: saved?.post_enhance ?? ((saved?.enhance ?? true) && config.value.profile.enhance.enabled),
        post_sr: saved?.post_sr ?? config.value.profile.sr.enabled,
        post_loudness: saved?.post_loudness ?? (config.value.loudness.enabled !== false),
      }
    }
  } catch (err) {
    error.value = errorMessage(err)
  } finally {
    working.value = false
  }
}

async function start() {
  pausePreview()
  error.value = ''
  saved.value = ''
  working.value = true
  try {
    const response = await startTimelineJob(
      props.taskId, kind.value,
      isPostprocess.value ? { options: options.value, speaker_id: postprocessSpeaker.value || null }
        : isReview.value ? undefined : { options: reprocessPayload(options.value), short_gap_ms: shortGapMs.value },
    )
    operation.value = null
    selected.value = new Set()
    page.value = 0
    emit('started')
    track(response.op_id)
  } catch (err) {
    error.value = errorMessage(err)
  } finally {
    working.value = false
  }
}

function track(opId: string, replaceLegacy = false) {
  stopPolling()
  const current = generation
  polling.value = true
  const tick = async () => {
    try {
      const op = await getOperation<TimelineResult>(opId)
      if (generation !== current) return
      error.value = ''
      operation.value = op
      if (op.status === 'done' || op.status === 'failed') {
        polling.value = false
        if (op.status === 'done') {
          if (!isReview.value) emit('changed')
          else if (!review.value) {
            if (replaceLegacy) void start()
            else error.value = '当前结果来自旧版聚类，请重启服务后重试。'
          }
        }
        return
      }
    } catch (err) {
      if (generation !== current) return
      error.value = `无法读取进度，正在重试。 ${errorMessage(err)}`
    }
    timer = window.setTimeout(tick, 800)
  }
  void tick()
}

async function accept(all: boolean) {
  if (!operation.value) return
  pausePreview()
  working.value = true
  error.value = ''
  saved.value = ''
  try {
    const response = await applySpeakerChanges(props.taskId, operation.value.op_id, all ? [] : [...selected.value], all)
    operation.value.result = response.result
    selected.value = new Set()
    page.value = Math.min(page.value, Math.max(0, pageCount.value - 1))
    saved.value = `已接受 ${response.accepted} 处变更`
    emit('changed')
  } catch (err) {
    error.value = errorMessage(err)
  } finally {
    working.value = false
  }
}

function previewUrl(change: SpeakerChange): string {
  return `/api/tasks/${encodeURIComponent(props.taskId)}/segments/${encodeURIComponent(change.segment_id)}/audio?v=${change.file_rev}`
}

onBeforeUnmount(close)
defineExpose({ open })
</script>

<template>
  <dialog ref="dialog" class="timeline-dialog" aria-labelledby="timeline-title"
          @close="close" @cancel="working && $event.preventDefault()">
    <header class="row dialog-header">
      <h2 id="timeline-title">{{ title }}</h2>
      <button type="button" :disabled="working" autofocus @click="dialog?.close()">关闭</button>
    </header>

    <div v-if="error" class="notice error" role="alert">{{ error }}</div>
    <div v-if="polling" class="dialog-body" role="status">
      <ProgressBar :percent="operation?.progress ?? 0"
                   :label="`${Math.round(operation?.progress ?? 0)}% · ${operation?.message || '等待处理'}`" />
    </div>
    <div v-else-if="operation?.status === 'failed'" class="dialog-body">
      <div class="notice error" role="alert">{{ operation.error?.message || '处理失败' }}</div>
      <button type="button" :disabled="working" @click="isReview ? start() : configure()">重试</button>
    </div>
    <section v-else-if="review" class="dialog-body review-body">
      <p role="status">
        已用输出音频分析 {{ review.analyzed }} 段语音<span v-if="review.skipped">，跳过 {{ review.skipped }} 段<span
          v-if="review.unavailable">（{{ review.unavailable }} 段输出音频缺失或无法读取）</span></span>。
        {{ review.changes.length ? `剩余 ${pending.length} 处待确认` : '没有建议的说话人变更' }}。
      </p>
      <p v-if="playError" class="notice error" role="alert">{{ playError }}</p>
      <ul v-if="visibleChanges.length" class="changes">
        <li v-for="change in visibleChanges" :key="change.segment_id">
          <input v-model="selected" type="checkbox" :value="change.segment_id"
                 :aria-label="`选择片段 ${change.segment_id} 的变更`" :disabled="working" />
          <AudioPlayerButton :segment-id="`speaker-review:${change.segment_id}`"
                             :audio-url="previewUrl(change)" size="sm" />
          <div class="change-content">
            <div class="row wrap">
              <span class="muted time">{{ formatRange(change.start_ms, change.end_ms) }}</span>
              <SpeakerTag v-if="change.from_speaker_id" :speaker-id="change.from_speaker_id"
                          :display-name="speakerName(change.from_speaker_id)" />
              <span v-else class="muted">未分配</span>
              <span aria-label="变更为">→</span>
              <SpeakerTag :speaker-id="change.to_speaker_id" :display-name="speakerName(change.to_speaker_id)" />
            </div>
            <span v-if="change.text">{{ change.text }}</span>
          </div>
        </li>
      </ul>
      <div v-if="pageCount > 1" class="row">
        <button :disabled="working || page === 0" @click="page--">上一页</button>
        <span class="muted">{{ page + 1 }} / {{ pageCount }} 页</span>
        <button :disabled="working || page + 1 >= pageCount" @click="page++">下一页</button>
      </div>
      <footer class="row wrap">
        <button v-if="pending.length" :disabled="working || !selected.size" @click="accept(false)">
          接受所选（{{ selected.size }}）
        </button>
        <button v-if="pending.length" class="primary" :disabled="working" @click="accept(true)">全部接受</button>
        <button :disabled="working" @click="start">重新计算</button>
        <span v-if="saved" class="muted" role="status">{{ saved }}</span>
      </footer>
    </section>
    <section v-else-if="summary" class="dialog-body" role="status">
      <p v-if="summary.changed_segments">
        已从原始录音重新处理 {{ summary.changed_segments }} 个片段，片段总数减少 {{ summary.removed_segments }} 段。
      </p>
      <p v-else>没有符合规则的片段。</p>
    </section>
    <section v-else-if="postprocessSummary" class="dialog-body" role="status">
      <p>已从原始录音重新生成 {{ postprocessSummary.processed_segments }} 段音频。</p>
    </section>
    <form v-else-if="isPostprocess && config" class="dialog-body" @submit.prevent="start">
      <div class="row wrap">
        <label for="postprocess-speaker">说话人</label>
        <select id="postprocess-speaker" v-model="postprocessSpeaker" :disabled="working">
          <option value="">全部已分配的说话人</option>
          <option v-for="speaker in availableSpeakers" :key="speaker.speaker_id" :value="speaker.speaker_id">
            {{ speaker.display_name }}（{{ speaker.segment_count }} 段）
          </option>
        </select>
      </div>
      <p class="muted">从原始录音重新生成所选片段的 MP3，保留现有文本和时间轴，跳过语音识别。</p>
      <ReprocessOptionsFields v-model="options" :config="config" :disabled="working" post-only />
      <div class="row">
        <button class="primary" type="submit" :disabled="working || !availableSpeakers.length">开始后处理</button>
      </div>
    </form>
    <form v-else-if="!isReview && config" class="dialog-body" @submit.prevent="start">
      <p>合并相邻的同说话人片段。两段语音之间短于阈值的空白随同一说话人合并，或由前后两位说话人各分一半。</p>
      <div class="row wrap">
        <label for="short-gap-ms">短空白阈值（ms）</label>
        <input id="short-gap-ms" v-model.number="shortGapMs" class="gap-input" type="number"
               min="0" :max="maxShortGapMs" step="1" required :disabled="working" aria-describedby="short-gap-hint" />
        <span id="short-gap-hint" class="muted">0–{{ maxShortGapMs }} ms，设为 0 时跳过空白处理。</span>
      </div>
      <p class="muted">边界变化的片段将使用原始录音，按以下参数重新识别并生成音频。</p>
      <ReprocessOptionsFields v-model="options" :config="config" :disabled="working" />
      <div class="row">
        <button class="primary" type="submit"
                :disabled="working || (options.asr_engine === 'moss' && config.moss?.available === false)">
          开始优化
        </button>
      </div>
    </form>
    <div v-else class="dialog-body">
      <span v-if="working" role="status">{{ isReview ? '正在提交…' : '正在加载参数…' }}</span>
      <button v-else type="button" @click="isReview ? start() : configure()">重试</button>
    </div>
  </dialog>
</template>

<style scoped>
.timeline-dialog {
  width: min(760px, calc(100vw - 32px));
  max-height: min(88vh, 850px);
  padding: 20px;
  border-radius: 12px;
  border: 1px solid var(--border);
  background: var(--panel, white);
  color: inherit;
}
.timeline-dialog::backdrop { background: rgb(15 23 42 / 45%); }
.timeline-dialog[open] { display: flex; flex-direction: column; }
.dialog-header { flex-shrink: 0; justify-content: space-between; }
.dialog-header h2 { margin: 0; font-size: 18px; }
.dialog-body { display: grid; gap: 12px; margin-top: 16px; }
.dialog-body p { margin: 0; }
.gap-input { width: 100px; }
.review-body { display: flex; flex-direction: column; min-height: 0; overflow: auto; }
.review-body > :not(.changes) { flex-shrink: 0; }
.wrap { flex-wrap: wrap; }
.notice.error { margin-top: 10px; color: var(--danger); }
.changes {
  list-style: none;
  margin: 0;
  padding: 0;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: auto;
  overscroll-behavior: contain;
  min-height: 60px;
  max-height: 47vh;
}
.changes li { display: flex; gap: 10px; align-items: center; padding: 10px 12px; }
.changes li + li { border-top: 1px solid var(--border); }
.change-content { min-width: 0; overflow-wrap: anywhere; }
.change-content .time { font-variant-numeric: tabular-nums; }
</style>
