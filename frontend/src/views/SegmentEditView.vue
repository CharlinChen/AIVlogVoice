<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { getOperation, getPublicConfig, getSegment, getTask, listSpeakers, patchSegment, reprocessSegment } from '../api/tasks'
import type {
  AsrEngine, Operation, PublicConfig, Segment, SegmentEnhancement, SegmentReprocessOptions, Speaker, TaskDetail,
} from '../types'
import { ApiError, errorMessage } from '../api/client'
import { formatDurationMs, SPEAKER_ID_RE, speakerDisplay, STATUS_LABEL } from '../utils/format'
import { useAudioPlayer } from '../composables/useAudioPlayer'
import ProgressBar from '../components/ProgressBar.vue'

const route = useRoute()
const router = useRouter()
const taskId = computed(() => String(route.params.taskId || ''))
const segmentId = computed(() => String(route.params.segmentId || ''))

const task = ref<TaskDetail | null>(null)
const segment = ref<Segment | null>(null)
const speakers = ref<Speaker[]>([])
const config = ref<PublicConfig | null>(null)
const loadError = ref<string | null>(null)
const toast = ref<{ text: string; error?: boolean } | null>(null)

const maxSegmentMs = computed(() => Number(config.value?.reprocess?.max_segment_ms ?? 60000))
const maxExpandMs = computed(() => Number(config.value?.reprocess?.max_expand_ms ?? 5000))

const text = ref('')
const speakerChoice = ref<string>('__NONE__')
const customSpeaker = ref('')

const startMs = ref<number>(0)
const endMs = ref<number>(0)
const tailExtension = ref(0)
const effects = [
  { key: 'enhance', name: '降噪 + 人声增强' },
  { key: 'sr', name: '超分辨率' },
  { key: 'loudness', name: '响度归一化' },
] as const
const pre = reactive({ enhance: true, sr: false, loudness: false })
const post = reactive({ enhance: true, sr: false, loudness: true })
const asrEngine = ref<AsrEngine>('funasr')
const enhancement = ref<SegmentEnhancement | null>(null)

const saving = ref(false)
const op = ref<Operation | null>(null)
const reprocessing = ref(false)
const opError = ref<string | null>(null)
let pollTimer: number | null = null

const { playingSegmentId, playError, play, pause, currentTime } = useAudioPlayer()

const processedAudioUrl = computed(() => {
  if (!segment.value) return ''
  return `/api/tasks/${taskId.value}/segments/${segment.value.segment_id}/audio?v=${segment.value.file_rev}`
})
const originalAudioUrl = computed(() => {
  if (!segment.value) return ''
  const { segment_id, start_ms, end_ms } = segment.value
  return `/api/tasks/${taskId.value}/segments/${segment_id}/original-audio?v=${start_ms}-${end_ms}`
})
const originalPlaybackId = computed(() => `original:${taskId.value}:${segmentId.value}`)
const playingOriginal = computed(() => playingSegmentId.value === originalPlaybackId.value)
const playingProcessed = computed(() => playingSegmentId.value === segment.value?.segment_id)

const totalDuration = computed(() => task.value?.duration_ms || 0)
const dirty = computed(() => {
  if (!segment.value) return false
  return text.value !== (segment.value.text || '') || speakerChoice.value !== currentSpeakerValue()
})

const busy = computed(() => saving.value || reprocessing.value)

function currentSpeakerValue(): string {
  if (!segment.value) return '__NONE__'
  return segment.value.speaker_id === null ? '__NONE__' : segment.value.speaker_id
}

function showToast(msg: string, error = false) {
  toast.value = { text: msg, error }
  window.setTimeout(() => {
    if (toast.value?.text === msg) toast.value = null
  }, 3200)
}

function fillForm(seg: Segment, resetBounds = true) {
  text.value = seg.text || ''
  speakerChoice.value = seg.speaker_id === null ? '__NONE__' : seg.speaker_id
  customSpeaker.value = ''
  if (resetBounds) {
    startMs.value = seg.start_ms
    endMs.value = seg.end_ms
  }
}

function discardTailExtension() {
  tailExtension.value = 0
  endMs.value = segment.value?.end_ms ?? endMs.value
  void router.replace({ query: {} })
}

function fillProcessingForm(seg: Segment, cfg: PublicConfig) {
  const options = seg.reprocess_options
  enhancement.value = cfg.segment_enhancement
    ? { ...cfg.segment_enhancement.defaults, ...seg.reprocess_options?.enhancement }
    : null
  pre.enhance = options?.pre_enhance ?? true
  pre.sr = options?.pre_sr ?? false
  pre.loudness = options?.pre_loudness ?? false
  post.enhance = options?.post_enhance ?? true
  post.sr = options?.post_sr ?? false
  post.loudness = options?.post_loudness ?? true
  asrEngine.value = options?.asr_engine ?? 'funasr'
}

async function loadAll() {
  try {
    const [detail, seg, spks, cfg] = await Promise.all([
      getTask(taskId.value),
      getSegment(taskId.value, segmentId.value),
      listSpeakers(taskId.value),
      getPublicConfig(),
    ])
    task.value = detail
    segment.value = seg
    speakers.value = spks
    config.value = cfg
    fillForm(seg)
    fillProcessingForm(seg, cfg)
    loadError.value = null
    const extension = Number(route.query.extend)
    if (Number.isSafeInteger(extension) && extension > 0 && extension % 100 === 0) {
      if (Number(route.query.start) === seg.start_ms && Number(route.query.end) === seg.end_ms) {
        tailExtension.value = extension
        endMs.value += extension
      } else {
        discardTailExtension()
        showToast('片段边界已变化，请重新选择尾部扩展。', true)
      }
    }
    // resume polling if an operation for this segment is active
    const active = (detail.operations || []).find(
      (o) => o.segment_id === segmentId.value && (o.status === 'queued' || o.status === 'running'),
    )
    if (active && !reprocessing.value) {
      reprocessing.value = true
      pollOperation(active.op_id, true)
    }
  } catch (err) {
    loadError.value = errorMessage(err)
  }
}

async function refreshSegment() {
  const [seg, spks] = await Promise.all([
    getSegment(taskId.value, segmentId.value),
    listSpeakers(taskId.value),
  ])
  segment.value = seg
  speakers.value = spks
}

async function onSave() {
  if (!segment.value || busy.value) return
  let speakerId: string | null
  if (speakerChoice.value === '__NEW__') {
    const candidate = customSpeaker.value.trim()
    if (!SPEAKER_ID_RE.test(candidate)) {
      showToast('新说话人 ID 需匹配字母/数字/下划线/连字符，长度 1~32', true)
      return
    }
    speakerId = candidate
  } else if (speakerChoice.value === '__NONE__') {
    speakerId = null
  } else {
    speakerId = speakerChoice.value
  }
  saving.value = true
  try {
    const body: { text?: string; speaker_id?: string | null } = {}
    if (text.value !== (segment.value.text || '')) body.text = text.value
    if (speakerId !== segment.value.speaker_id) body.speaker_id = speakerId
    if (!("text" in body) && !("speaker_id" in body)) {
      showToast('没有需要保存的修改')
      return
    }
    const updated = await patchSegment(taskId.value, segmentId.value, body)
    segment.value = updated
    speakers.value = updated.speakers || speakers.value
    fillForm(updated, false)
    showToast('已保存修改')
  } catch (err) {
    if (err instanceof ApiError && err.status === 409) showToast('该片段正在重新处理，请稍后再试', true)
    else showToast(`保存失败：${errorMessage(err)}`, true)
  } finally {
    saving.value = false
  }
}

function validateBounds(): string | null {
  if (!segment.value) return '片段未加载'
  if (!Number.isInteger(startMs.value) || !Number.isInteger(endMs.value)) return '起止时间必须为整数毫秒'
  if (startMs.value < 0 || endMs.value > totalDuration.value) return `时间范围需在 0 ~ ${totalDuration.value}ms 内`
  if (startMs.value >= endMs.value) return '结束时间必须大于开始时间'
  const maxLen = maxSegmentMs.value
  if (maxLen > 0 && endMs.value - startMs.value > maxLen) return `片段长度不能超过 ${maxLen / 1000} 秒`
  if (startMs.value < segment.value.start_ms - maxExpandMs.value
    || endMs.value > segment.value.end_ms + maxExpandMs.value) return `片段外扩不能超过 ${maxExpandMs.value} ms`
  return null
}

async function onReprocess() {
  if (!segment.value || busy.value || !config.value?.segment_reprocess_options) return
  const boundsErr = validateBounds()
  if (boundsErr) {
    opError.value = boundsErr
    return
  }
  if (dirty.value && !window.confirm('有未保存的文本/说话人修改，重新处理不会保存这些修改，是否继续？')) return
  pause()
  opError.value = null
  reprocessing.value = true
  try {
    const options: SegmentReprocessOptions = { asr_engine: asrEngine.value }
    for (const { key } of effects) {
      options[`pre_${key}`] = pre[key]
      options[`post_${key}`] = pre[key] || post[key]
    }
    if (enhancement.value && (pre.enhance || post.enhance)) {
      options.enhancement = { ...enhancement.value }
    }
    const res = await reprocessSegment(taskId.value, segmentId.value, {
      start_ms: startMs.value,
      end_ms: endMs.value,
      tail_extension_ms: tailExtension.value || undefined,
      options,
    })
    pollOperation(res.op_id)
  } catch (err) {
    reprocessing.value = false
    if (err instanceof ApiError && err.code === 'segment_locked') opError.value = '该片段正在重新处理，请稍后再试'
    else opError.value = `提交重处理失败：${errorMessage(err)}`
  }
}

function pollOperation(opId: string, resumed = false) {
  if (pollTimer !== null) window.clearTimeout(pollTimer)
  const tick = async () => {
    try {
      const current = await getOperation(opId)
      op.value = current
      if (current.status === 'done') {
        await refreshSegment()
        reprocessing.value = false
        pollTimer = null
        opError.value = null
        if (tailExtension.value) discardTailExtension()
        if (segment.value) {
          fillForm(segment.value)
          if (resumed && config.value) fillProcessingForm(segment.value, config.value)
        }
        showToast('该片段已重新处理完成')
        return
      }
      if (current.status === 'failed') {
        reprocessing.value = false
        pollTimer = null
        opError.value = current.error?.message || '重新处理失败，原片段保持不变'
        return
      }
      pollTimer = window.setTimeout(tick, 700)
    } catch (err) {
      opError.value = `查询处理状态失败：${errorMessage(err)}`
      pollTimer = window.setTimeout(tick, 1500)
    }
  }
  void tick()
}

async function togglePlay(original: boolean) {
  if (!segment.value) return
  const id = original ? originalPlaybackId.value : segment.value.segment_id
  if (playingSegmentId.value === id) {
    pause()
  } else {
    const startAt = playingOriginal.value || playingProcessed.value ? currentTime() : 0
    await play(id, original ? originalAudioUrl.value : processedAudioUrl.value, startAt)
  }
}

function onBeforeUnload(ev: BeforeUnloadEvent) {
  if (dirty.value) {
    ev.preventDefault()
    ev.returnValue = ''
  }
}

onMounted(async () => {
  await loadAll()
  window.addEventListener('beforeunload', onBeforeUnload)
})

onBeforeUnmount(() => {
  pause()
  if (pollTimer !== null) window.clearTimeout(pollTimer)
  window.removeEventListener('beforeunload', onBeforeUnload)
})
</script>

<template>
  <div class="page narrow">
    <header class="edit-header">
      <button @click="router.push(`/tasks/${taskId}`)">← 返回片段列表</button>
      <template v-if="segment">
        <h1>片段 {{ segment.segment_id }}</h1>
        <span class="muted">{{ formatDurationMs(segment.start_ms) }} – {{ formatDurationMs(segment.end_ms) }}</span>
      </template>
    </header>

    <div v-if="loadError" class="card error-banner">
      加载失败：{{ loadError }} <button @click="loadAll()">重试</button>
    </div>

    <template v-if="segment">
      <section class="card">
        <div class="row wrap" role="group" aria-label="处理前后对比试听">
          <button type="button" :class="{ primary: playingOriginal }" :aria-pressed="playingOriginal"
                  @click="togglePlay(true)">
            {{ playingOriginal ? '⏸ 停止原音' : '▶ 处理前 · 原音' }}
          </button>
          <button type="button" :class="{ primary: playingProcessed }" :aria-pressed="playingProcessed"
                  @click="togglePlay(false)">
            {{ playingProcessed ? '⏸ 停止处理后音频' : '▶ 处理后 · 当前音频' }}
          </button>
          <span v-if="playError" class="error-text">⚠ {{ playError }}</span>
          <span v-else class="muted small">按已保存的片段边界试听，播放中切换会从同一位置继续。</span>
        </div>
        <div v-if="opError" class="error-banner inline-error">{{ opError }}</div>

        <form class="form" @submit.prevent="onSave">
          <div class="form-item">
            <label class="field" for="speaker">说话人 ID</label>
            <div class="row wrap">
              <select id="speaker" v-model="speakerChoice" :disabled="busy">
                <option value="__NONE__">（无 / 无语音）</option>
                <option v-for="spk in speakers" :key="spk.speaker_id" :value="spk.speaker_id">
                  {{ spk.display_name }}（{{ spk.speaker_id }}）
                </option>
                <option value="__NEW__">＋ 新建说话人…</option>
              </select>
              <input
                v-if="speakerChoice === '__NEW__'"
                v-model="customSpeaker"
                type="text"
                placeholder="新说话人 ID，如 speaker_2 或 guest"
                maxlength="32"
                :disabled="busy"
              />
            </div>
          </div>

          <div class="form-item">
            <label class="field" for="asr-text">ASR 文本</label>
            <textarea id="asr-text" v-model="text" rows="5" :disabled="busy" placeholder="片段 ASR 文本（可留空）" />
          </div>

          <div class="row">
            <button type="submit" class="primary" :disabled="busy || !dirty">
              {{ saving ? '保存中…' : '保存修改' }}
            </button>
            <span v-if="dirty" class="muted">有未保存的修改</span>
          </div>
        </form>
      </section>

      <section class="card reprocess-card">
        <h2>从原始录音重新处理此片段</h2>
        <p v-if="!config?.segment_reprocess_options" class="error-text">
          当前后端版本无法应用片段处理选项。请重启 AIVlogVoice 服务后刷新此页。
        </p>
        <p class="muted small">
          按本页选项重新识别并生成音频。处理成功后保存片段边界、音频和文本。
        </p>
        <div v-if="tailExtension" class="row wrap">
          <span>尾部 +{{ tailExtension }} ms · 待重新处理后保存</span>
          <button type="button" :disabled="busy" @click="discardTailExtension">撤销扩展</button>
        </div>
        <div class="bounds-row">
          <div>
            <label class="field" for="start-ms">开始 (ms)</label>
            <input id="start-ms" v-model.number="startMs" type="number" min="0" :max="totalDuration" step="1" :disabled="busy || !!tailExtension" />
          </div>
          <div>
            <label class="field" for="end-ms">结束 (ms)</label>
            <input id="end-ms" v-model.number="endMs" type="number" min="0" :max="totalDuration" step="1" :disabled="busy || !!tailExtension" />
          </div>
          <div class="muted small bounds-hint">
            原始音频总长 {{ totalDuration }} ms；单片段最长 {{ maxSegmentMs }} ms，微调外扩上限 ±{{ maxExpandMs }} ms
          </div>
        </div>
        <fieldset :disabled="busy">
          <legend>预处理（识别前）</legend>
          <div class="row wrap">
            <label v-for="{ key, name } in effects" :key="key">
              <input v-model="pre[key]" type="checkbox" /> {{ name }}
            </label>
          </div>
        </fieldset>
        <fieldset :disabled="busy">
          <legend>后处理（生成音频）</legend>
          <div class="row wrap">
            <label v-for="{ key, name } in effects" :key="key" :title="pre[key] ? '已在预处理完成' : undefined">
              <input type="checkbox" :checked="pre[key] || post[key]" :disabled="pre[key]"
                     @change="post[key] = ($event.target as HTMLInputElement).checked" /> {{ name }}
            </label>
          </div>
        </fieldset>
        <details v-if="enhancement && config?.segment_enhancement && (pre.enhance || post.enhance)"
                 class="enhancement-details" open>
          <summary>降噪设置</summary>
          <fieldset :disabled="busy" aria-label="降噪设置">
            <div class="enhancement-grid">
              <div>
                <label for="enhancement-model">降噪模型</label>
                <select id="enhancement-model" v-model="enhancement.model">
                  <option v-for="model in config.segment_enhancement.models" :key="model" :value="model">
                    {{ model }}
                  </option>
                </select>
              </div>
              <div>
                <label for="enhancement-chunk-ms">分块长度（ms）</label>
                <input id="enhancement-chunk-ms" v-model.number="enhancement.chunk_ms" type="number"
                       min="1000" max="60000" step="1" />
              </div>
              <div>
                <label for="enhancement-overlap-ms">相邻块重叠（ms）</label>
                <input id="enhancement-overlap-ms" v-model.number="enhancement.overlap_ms" type="number"
                       min="0" :max="Math.floor(enhancement.chunk_ms / 2)" step="1" />
              </div>
              <div>
                <label for="enhancement-gain">降噪前最大增益（dB）</label>
                <input id="enhancement-gain" v-model.number="enhancement.max_gain_db" type="number"
                       min="0" max="24" step="0.1" />
              </div>
              <div>
                <label for="enhancement-peak">放大目标峰值（dBFS）</label>
                <input id="enhancement-peak" v-model.number="enhancement.peak_dbfs" type="number"
                       min="-60" max="0" step="0.1" :disabled="!enhancement.max_gain_db" />
              </div>
            </div>
            <p class="muted small enhancement-hint">设置仅用于当前片段。最大增益为 0 时跳过降噪前放大。</p>
          </fieldset>
        </details>
        <div class="row wrap">
          <label for="asr-engine">ASR 方案</label>
          <select id="asr-engine" v-model="asrEngine" :disabled="busy">
            <option value="funasr">VAD+ASR（FunASR）</option>
            <option value="moss" :disabled="config?.moss?.available === false">MOSS（MOSS-Transcribe-Diarize）</option>
          </select>
          <span v-if="config?.moss?.available === false" class="muted small">{{ config.moss.unavailable_reason }}</span>
        </div>
        <div class="row">
          <button class="primary"
                  :disabled="busy || !config?.segment_reprocess_options || (asrEngine === 'moss' && config?.moss?.available === false)"
                  @click="onReprocess">
            {{ reprocessing ? '重新处理中…' : '从原始录音重新处理' }}
          </button>
          <span v-if="reprocessing && op" class="muted">
            阶段：{{ op.stage || 'queued' }}（{{ Math.round(op.progress || 0) }}%）
          </span>
        </div>
        <ProgressBar v-if="reprocessing && op" :percent="op.progress || 0" :label="`重新处理中 · ${op.stage || '排队'}`" />
        <div v-if="op && op.status === 'failed'" class="error-text">重处理失败：{{ op.error?.message }}</div>
        <div v-if="op && op.status === 'done' && op.result" class="muted small">
          最近一次重处理结果：文本「{{ op.result.text || '（空）' }}」，类型 {{ op.result.kind }}，增益 {{ op.result.gain_db?.toFixed(1) }} dB
        </div>
      </section>

      <section class="card meta-card">
        <h2>元信息</h2>
        <div class="meta-grid">
          <div><span class="muted">类型</span> <span class="badge" :class="segment.kind">{{ segment.kind }}</span></div>
          <div><span class="muted">置信度</span> {{ segment.confidence === null ? '—' : segment.confidence.toFixed(2) }}</div>
          <div><span class="muted">响度增益</span> {{ segment.gain_db >= 0 ? '+' : '' }}{{ segment.gain_db.toFixed(1) }} dB</div>
          <div><span class="muted">响度</span> {{ segment.measured_lufs === null ? '—' : segment.measured_lufs.toFixed(1) + ' LUFS' }}</div>
          <div><span class="muted">时间范围</span> {{ segment.start_ms }} – {{ segment.end_ms }} ms</div>
          <div><span class="muted">说话人</span> {{ speakerDisplay(segment.speaker_id, speakers) }}</div>
          <div><span class="muted">状态</span> {{ segment.edited ? '已人工修改' : '未修改' }}{{ segment.reprocessed ? ' · 已重处理' : '' }}</div>
          <div><span class="muted">任务状态</span> {{ task ? STATUS_LABEL[task.status] || task.status : '—' }}</div>
        </div>
      </section>
    </template>

    <div v-if="toast" class="toast" :class="{ error: toast.error }">{{ toast.text }}</div>
  </div>
</template>

<style scoped>
.narrow {
  max-width: 820px;
}
.edit-header {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 16px;
  flex-wrap: wrap;
}
.edit-header h1 {
  margin: 0;
  font-size: 20px;
}
section.card {
  margin-bottom: 16px;
}
h2 {
  margin: 0 0 8px;
  font-size: 16px;
}
.form {
  margin-top: 14px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.form-item {
  max-width: 560px;
}
textarea {
  width: 100%;
  resize: vertical;
}
.wrap {
  flex-wrap: wrap;
}
.small {
  font-size: 12px;
}
.bounds-row {
  display: flex;
  align-items: flex-end;
  gap: 14px;
  flex-wrap: wrap;
  margin: 10px 0 14px;
}
.bounds-row input {
  width: 140px;
}
.bounds-hint {
  padding-bottom: 6px;
}
.reprocess-card {
  border-color: #bfdbfe;
}
.reprocess-card fieldset {
  border: 1px solid var(--border);
  border-radius: 6px;
  margin: 0;
  padding: 8px 12px;
}
.reprocess-card fieldset label {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.enhancement-details summary {
  cursor: pointer;
}
.enhancement-details fieldset {
  margin-top: 8px;
  min-width: 0;
}
.enhancement-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(185px, 100%), 1fr));
  gap: 12px;
}
.enhancement-grid input,
.enhancement-grid select {
  display: block;
  margin-top: 4px;
  min-width: 0;
  width: 100%;
}
.enhancement-hint {
  margin: 8px 0 0;
}
.meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 8px 16px;
  font-size: 13px;
}
.error-banner {
  color: #b91c1c;
  background: #fee2e2;
  padding: 10px 12px;
  border-radius: 8px;
}
.inline-error {
  margin-top: 10px;
}
.error-text {
  color: var(--danger);
}
</style>
