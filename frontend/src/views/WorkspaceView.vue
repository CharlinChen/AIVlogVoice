<script setup lang="ts">
import Icon from '../components/Icon.vue'
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { exportTask, getResult, getTask } from '../api/tasks'
import type { ResultData, TaskDetail, TimelineKind } from '../types'
import { errorMessage } from '../api/client'
import { formatDurationMs, stageLabel, STATUS_LABEL } from '../utils/format'
import ReviewActions from '../components/ReviewActions.vue'
import { reviewLabels } from '../types'
import SegmentRow from '../components/SegmentRow.vue'
import SpeakerFilter from '../components/SpeakerFilter.vue'
import ProgressBar from '../components/ProgressBar.vue'
import CancelTaskButton from '../components/CancelTaskButton.vue'
import TimelineDialog from '../components/TimelineDialog.vue'
import { useAudioPlayer } from '../composables/useAudioPlayer'
import { usePolling } from '../composables/usePolling'

const route = useRoute()
const router = useRouter()
const taskId = computed(() => String(route.params.taskId || ''))

const task = ref<TaskDetail | null>(null)
const result = ref<ResultData | null>(null)
const loadError = ref<string | null>(null)
const resultError = ref<string | null>(null)
const toast = ref<{ text: string; error?: boolean } | null>(null)
const exporting = ref(false)
let taskRequest = 0
const filterSpeaker = ref<string | null | undefined>(undefined)
const timelineDialog = ref<InstanceType<typeof TimelineDialog> | null>(null)
const activeOps = computed(() => (task.value?.operations || []).filter(
  (op) => op.status === 'queued' || op.status === 'running',
))
const hasActiveOps = computed(() => activeOps.value.length > 0)

function timelineDisabled(kind: TimelineKind) {
  return !result.value || (hasActiveOps.value && !activeOps.value.some(op => op.kind === kind))
}

const { playingSegmentId, playError, pause } = useAudioPlayer()

const speakerFilter = computed({
  get: () => filterSpeaker.value,
  set: (v) => {
    filterSpeaker.value = v
    const query = { ...route.query }
    if (v === undefined) delete query.speaker
    else if (v === null) query.speaker = 'UNKNOWN'
    else query.speaker = v
    void router.replace({ query })
  },
})

function syncFilterFromQuery() {
  const q = route.query.speaker
  if (typeof q !== 'string' || !q) filterSpeaker.value = undefined
  else if (q === 'UNKNOWN') filterSpeaker.value = null
  else filterSpeaker.value = q
}

function showToast(text: string, error = false) {
  toast.value = { text, error }
  window.setTimeout(() => {
    if (toast.value?.text === text) toast.value = null
  }, 3200)
}

async function loadTask(): Promise<boolean> {
  const request = ++taskRequest
  const wasProcessing = hasActiveOps.value
  const previous = task.value
  try {
    const latest = await getTask(taskId.value)
    if (request !== taskRequest) return false
    task.value = latest
    loadError.value = null
  } catch (err) {
    if (request !== taskRequest) return false
    loadError.value = errorMessage(err)
    throw err
  }
  const newAudio = task.value.operations.some(op =>
    (op.kind === 'segment_optimize' || op.kind === 'speaker_postprocess') && op.status === 'done'
      && !previous?.operations.some(old => old.op_id === op.op_id && old.status === 'done'),
  )
  if (task.value.status === 'done' && (!result.value || (wasProcessing && !hasActiveOps.value) || newAudio)) {
    await loadResult()
  }
  if (task.value.status === 'failed') {
    stopPolling()
    return false
  }
  // keep polling while task is not terminal or any operation is active
  const keepPolling = task.value.status === 'queued' || task.value.status === 'running' || hasActiveOps.value
  if (!keepPolling) stopPolling()
  return keepPolling
}

async function loadResult() {
  try {
    result.value = await getResult(taskId.value)
    resultError.value = null
  } catch (err) {
    resultError.value = errorMessage(err)
  }
}

const polling = usePolling(loadTask, 1000)
function stopPolling() {
  polling.stop()
}

async function onCancelled() {
  showToast('任务已强行结束')
  await loadTask().catch(() => {})
}

const reviewing = computed(() => route.name === 'review')
function queryFilter(key: string) {
  return computed({
    get: () => String(route.query[key] ?? ''),
    set: (value: string | number) => {
      void router.replace({ query: { ...route.query, [key]: String(value) || undefined } })
    },
  })
}
const category = queryFilter('category')
const hideSilent = queryFilter('hideSilent')
const more = ref<HTMLDetailsElement>()
const summary = computed(() => {
  let passed = 0, retry = 0, issues = 0, excluded = 0
  for (const s of scopedSegments.value) {
    if (s.review === 'passed') passed++
    else if (s.review === 'needs_review') retry++
    else if (s.review === 'excluded') excluded++
    else if (s.review && s.review !== 'pending') issues++
  }
  return { passed, retry, issues, checked: passed + issues + excluded }
})
const minSeconds = queryFilter('min')
const maxSeconds = queryFilter('max')
const minMs = computed(() => Number(minSeconds.value) * 1000)
const maxMs = computed(() => maxSeconds.value ? Number(maxSeconds.value) * 1000 : Infinity)
const invalidRange = computed(() => !(minMs.value >= 0 && maxMs.value >= minMs.value))
const scopedSegments = computed(() => {
  if (!result.value) return []
  const segs = result.value.segments.filter(s => {
    if (hideSilent.value === '1' && s.kind === 'non_speech') return false
    const duration = s.end_ms - s.start_ms
    return !reviewing.value || (!invalidRange.value && duration >= minMs.value && duration <= maxMs.value)
  })
  const f = filterSpeaker.value
  if (f === undefined) return segs
  if (f === null) return segs.filter((s) => s.speaker_id === null)
  if (f === 'LOW_CONF') return segs.filter((s) => s.kind === 'low_confidence')
  return segs.filter((s) => s.speaker_id === f)
})

const filteredSegments = computed(() => scopedSegments.value.filter(
  s => !category.value || (s.review ?? 'pending') === category.value,
))

async function onExport() {
  exporting.value = true
  try {
    const meta = await exportTask(taskId.value)
    const a = document.createElement('a')
    a.href = meta.download_url
    a.download = meta.filename
    document.body.appendChild(a)
    a.click()
    a.remove()
    showToast(`已导出 ${meta.segment_count} 条片段`)
  } catch (err) {
    showToast(`导出失败：${errorMessage(err)}`, true)
  } finally {
    exporting.value = false
  }
}

function onSelectSpeaker(speakerId: string | null) {
  speakerFilter.value = speakerId
}

function onEdit(segmentId: string) {
  pause()
  void router.push({
    name: 'segment-edit', params: { taskId: taskId.value, segmentId },
    query: { ...route.query, fromReview: reviewing.value ? '1' : undefined },
  })
}

onMounted(async () => {
  syncFilterFromQuery()
  try {
    await loadTask()
    if (task.value && (task.value.status === 'queued' || task.value.status === 'running' || (task.value.operations || []).some((o) => o.status === 'queued' || o.status === 'running'))) {
      polling.start()
    }
  } catch {
    // error shown
  }
})

watch(
  () => route.query.speaker,
  () => syncFilterFromQuery(),
)

watch(
  () => task.value?.status,
  (s) => {
    if (s === 'done' && !result.value) void loadResult()
  },
)

// when polling completes, reload result one more time
watch(
  () => polling.paused.value,
  (paused) => {
    if (!paused) void loadTask()
  },
)

onBeforeUnmount(() => {
  pause()
  stopPolling()
})
</script>

<template>
  <div class="page workspace">
    <header class="ws-header">
      <div class="row heading">
        <button v-if="reviewing" @click="pause(); router.push({ name: 'workspace', query: { speaker: route.query.speaker, hideSilent: route.query.hideSilent } })"><Icon name="back" />返回片段列表</button>
        <strong v-if="reviewing">导出校验</strong>
        <button v-else @click="router.push('/')"><Icon name="back" />返回</button>
        <template v-if="task">
          <h1 class="title">{{ task.filename }}</h1>
          <span class="muted">{{ formatDurationMs(task.duration_ms) }}</span>
          <span class="badge" :class="`status-${task.status}`">{{ STATUS_LABEL[task.status] || task.status }}</span>
        </template>
      </div>
      <div v-if="result" class="summary card">
        <div><span>范围内片段</span><strong>{{ scopedSegments.length }}</strong></div>
        <div><span>已通过</span><strong class="pass">{{ summary.passed }}</strong></div>
        <div><span>待重校验</span><strong class="retry">{{ summary.retry }}</strong></div>
        <div><span>存在问题</span><strong class="issues">{{ summary.issues }}</strong></div>
        <div class="completion" title="已校验包含通过、存在问题和不导出，待重校验不计入进度">
          <div class="spread"><span>校验进度</span><b>{{ summary.checked }} / {{ scopedSegments.length }}</b></div>
          <div class="progress-track"><div class="progress-fill" :style="{width: summary.checked / (scopedSegments.length || 1) * 100 + '%'}"></div></div>
        </div>
      </div>
      <ReviewActions v-if="reviewing && result" :task-id="taskId" :segments="filteredSegments"
                     :scope="scopedSegments" :speakers="result.speakers" :busy="hasActiveOps"
                     @start="pause" @done="showToast" />
    </header>

    <div v-if="loadError" class="card error-banner">
      加载任务失败：{{ loadError }} <button @click="loadTask()">重试</button>
    </div>

    <template v-if="task">
      <section v-if="task.status === 'queued' || task.status === 'running'" class="card running-card">
        <div class="row">
          <strong>处理中</strong>
          <span class="muted">{{ stageLabel(task.stage) }}</span>
          <CancelTaskButton :key="task.task_id" :task-id="task.task_id"
            @cancelled="onCancelled" @error="showToast($event, true)" />
        </div>
        <ProgressBar :percent="task.overall_percent" :status="task.status" :label="`${task.overall_percent.toFixed(0)}% ${task.message || ''}`" />
        <div v-if="polling.paused.value" class="muted">
          连接中断，<button class="link" @click="polling.start()">重试</button>
        </div>
      </section>

      <section v-else-if="task.status === 'failed' || task.status === 'interrupted' || task.status === 'cancelled'" class="card error-banner">
        <template v-if="task.status === 'interrupted'">任务因服务重启而中断。</template>
        <template v-else-if="task.status === 'cancelled'">任务已强行结束。</template>
        <template v-else>处理失败（{{ stageLabel(task.error?.stage) }}）：{{ task.error?.message }}</template>
        <button class="primary" @click="router.push('/')">返回列表重试</button>
      </section>

      <section v-else-if="task.status === 'done'" class="card list-card">
        <div v-if="resultError" class="error-banner">
          加载结果失败：{{ resultError }} <button @click="loadResult()">重试</button>
        </div>
        <div v-else-if="!result" class="muted">加载片段列表中…</div>
        <template v-else>
          <div class="sticky">
            <div class="row toolbar">
              <SpeakerFilter v-if="result" v-model="speakerFilter" :speakers="result.speakers" />
              <select v-model="category" aria-label="问题分类">
                <option value="">全部问题分类</option>
                <option v-for="(label, key) in reviewLabels" :key="key" :value="key">{{ label }}</option>
              </select>
              <label class="hide"><input v-model="hideSilent" type="checkbox" true-value="1" false-value="" />隐藏无语音</label>
              <template v-if="reviewing">
                <label>最短 <input v-model="minSeconds" type="number" min="0" step="any" placeholder="0" /> 秒</label>
                <label>最长 <input v-model="maxSeconds" type="number" min="0" step="any" placeholder="不限" /> 秒</label>
                <span v-if="invalidRange" class="error-banner">请输入有效的时长范围</span>
              </template>
              <template v-else>
                <button class="primary review-link" :disabled="!result || hasActiveOps"
                        @click="pause(); router.push({ name: 'review', query: route.query })"><Icon name="headphones" />导出校验</button>
                <details ref="more" class="more" @keydown.esc="more!.open = false"
                        @focusout="!more?.contains($event.relatedTarget as Node) && more?.removeAttribute('open')">
                  <summary><Icon name="more" /> 更多操作</summary>
                  <div @click="more!.open = false">
                    <button :disabled="exporting" @click="onExport">{{ exporting ? '导出中…' : '导出 JSON' }}</button>
                    <button :disabled="timelineDisabled('speaker_recluster')" @click="timelineDialog?.open('speaker_recluster')">
                      说话人重聚类
                    </button>
                    <button :disabled="timelineDisabled('segment_optimize')" @click="timelineDialog?.open('segment_optimize')">
                      分段优化
                    </button>
                    <button :disabled="timelineDisabled('speaker_postprocess') || !result?.speakers.some(s => s.segment_count > 0)"
                            @click="timelineDialog?.open('speaker_postprocess', speakerFilter)">
                      重新后处理
                    </button>
                  </div>
                </details>
              </template>
            </div>
            <div class="segment-columns list-meta">
              <span>播放</span><span>时间范围</span><span>时长</span><span>说话人</span>
              <span>ASR 文本 · {{ filteredSegments.length }} / {{ result.segments.length }} 条</span>
              <span>问题分类</span><span>操作</span>
            </div>
          </div>
          <div v-if="playError" class="play-error">⚠ {{ playError }}</div>
          <div class="segment-list">
            <SegmentRow
              v-for="seg in filteredSegments"
              :key="seg.segment_id"
              :task-id="taskId"
              :segment="seg"
              :speakers="result.speakers"
              :playing="playingSegmentId === seg.segment_id"
              @select-speaker="onSelectSpeaker"
              @edit="onEdit(seg.segment_id)"
            />
            <div v-if="!filteredSegments.length" class="muted empty">该筛选条件下没有片段</div>
          </div>
        </template>
      </section>
    </template>

    <TimelineDialog v-if="task?.status === 'done' && result" ref="timelineDialog" :key="taskId"
                    :task-id="taskId" :task="task" :speakers="result.speakers"
                    @started="polling.start()" @changed="loadResult()" />
    <div v-if="toast" class="toast" :class="{ error: toast.error }">{{ toast.text }}</div>
  </div>
</template>

<style scoped>
.toolbar input[type=number] { width: 90px; }
.ws-header {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin-bottom: 16px;
}
.title {
  margin: 0;
  font-size: 20px;
  max-width: 520px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.toolbar {
  flex-wrap: wrap;
}
.running-card {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.list-card {
  padding: 0;
}
.list-meta { background: #f7f8fc; color: #596984; font-size: 12px; }
.list-meta span:last-child { text-align: center; }
.heading { flex-wrap:wrap; }
.sticky { position: sticky; top: 0; z-index: 3; background: white; border-radius: 12px 12px 0 0; box-shadow: 0 1px var(--border); }
.toolbar { padding: 14px 18px; }
.toolbar select { max-width:100%; }
.hide { display:inline-flex; align-items:center; gap:5px; cursor:pointer; }
.review-link { margin-left:auto; }
.more { position:relative; }
.more summary { list-style:none; cursor:pointer; padding:7px 12px; border:1px solid var(--border); border-radius:8px; }
.more > div { position:absolute; right:0; top:calc(100% + 5px); padding:6px; display:grid; width:174px; background:white; border:1px solid var(--border); border-radius:10px; box-shadow:0 8px 32px #1726571c; }
.more button { border:none; text-align:left; }
.more button:hover { background:#f2f3ff; }
.summary { display:grid; grid-template-columns:repeat(4,1fr) 1.6fr; color:var(--muted); padding:18px 8px; font-size:13px; }
.summary > div { padding:0 clamp(12px,2vw,36px); border-right:1px solid var(--border); }
.summary strong { display:block; color:var(--text); font-size:23px; margin-top:4px; }
.summary .pass { color:#087353; }
.summary .retry { color:#285dc8; }
.summary .issues { color:#ba5712; }
.summary .completion { border:0; align-self:center; }
.completion b { color:var(--text); }
.progress-track { margin-top:10px; }
@media(max-width:900px) {
  .list-meta { display:none; }
  .summary { grid-template-columns:repeat(4,1fr); }
  .completion { grid-column:1 / -1; margin-top:14px; }
  .toolbar { padding:12px; }
}
@media(max-width:600px) {
  .summary { grid-template-columns:repeat(2,1fr); gap:10px; }
  .summary strong { font-size:19px; }
  .review-link { margin-left:0; }
  .sticky { position:relative; }
  .more > div { right:auto; left:0; }
}
.play-error {
  padding: 8px 14px;
  color: #b45309;
  background: #fef3c7;
  font-size: 13px;
}
.segment-list {
  display: flex;
  flex-direction: column;
}
.empty {
  padding: 20px;
  text-align: center;
}
.error-banner {
  color: #b91c1c;
  background: #fee2e2;
  padding: 12px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
button.link {
  border: none;
  background: transparent;
  color: var(--primary);
  padding: 0 2px;
}
</style>
