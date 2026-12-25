<script setup lang="ts">
import Icon from '../components/Icon.vue'
import { computed, nextTick, reactive, onBeforeUnmount, onMounted, ref } from 'vue'
import { onBeforeRouteLeave, useRoute, useRouter } from 'vue-router'
import { getTask, getPublicConfig, getOperation, getSegment, reprocessSegment, getResult, repartition, type TimelineBlock } from '../api/tasks'
import { errorMessage } from '../api/client'
import { reviewLabels, type Review, type Segment, type Speaker, type PublicConfig, type Operation, type SegmentReprocessOptions } from '../types'
import { SPEAKER_ID_RE, speakerDisplay } from '../utils/format'
import { reprocessFormOptions, reprocessPayload } from '../utils/reprocessOptions'
import ReprocessOptionsFields from '../components/ReprocessOptionsFields.vue'
import ProgressBar from '../components/ProgressBar.vue'
import AudioRangePicker from '../components/AudioRangePicker.vue'

const route = useRoute()
const router = useRouter()
const taskId = String(route.params.taskId)
const segmentId = ref(String(route.params.segmentId))
const { fromReview, ...query } = route.query
const back = { name: fromReview ? 'review' : 'workspace', params: { taskId }, query }
const before = ref<Segment[]>([])
const speakers = ref<Speaker[]>([])
type Draft = TimelineBlock & { uid: number; custom?: string }
let uid = 0
const blocks = ref<Draft[]>([])
const settings = reactive(new Map<number, SegmentReprocessOptions>())
const config = ref<PublicConfig | null>(null)
const focused = ref(false)
const saving = ref(false)
const reprocessing = ref(false)
const op = ref<Operation | null>(null)
const notice = ref('')
let pollTimer: number | undefined
let disposed = false
const selected = ref(0)
const divider = ref(-1)
const moving = ref(false)
const canMoveBack = ref(false)
const canMoveForward = ref(false)
const busy = computed(() => moving.value || saving.value || reprocessing.value)
const ready = ref(false)
const error = ref('')
const wave = ref<InstanceType<typeof AudioRangePicker>>()
const url = computed(() => `/api/tasks/${taskId}/segments/${segmentId.value}/original-audio?neighbors=true&v=${before.value[0].start_ms}-${before.value.at(-1)!.end_ms}`)
const waveKey = computed(() => before.value.map(s => s.segment_id + ':' + s.file_rev).join(','))
const current = computed(() => blocks.value[selected.value])
const segment = computed(() => current.value && savedBlock(current.value))
const processing = computed({
  get: () => settings.get(current.value.uid)!,
  set: v => { settings.set(current.value.uid, v) },
})
const skipAsr = computed(() => processing.value.asr_engine === 'skip')
const initial = ref<Draft[]>([])
const undo = ref<Draft[][]>([])
const redo = ref<Draft[][]>([])
function savedBlock(b: TimelineBlock) {
  return before.value.find(s => s.start_ms === b.start_ms && s.end_ms === b.end_ms)
}
function data(b: Draft): TimelineBlock {
  return { start_ms: b.start_ms, end_ms: b.end_ms, speaker_id: b.custom ?? b.speaker_id,
    text: b.text, review: b.review }
}
const dirty = computed(() => JSON.stringify(initial.value.map(data)) !== JSON.stringify(blocks.value.map(data)))
const changedBounds = computed(() => blocks.value.some(b => !savedBlock(b)))
function copy(items: Draft[]) { return items.map(item => ({ ...item })) }
function makeDraft(s: Segment, prefs?: SegmentReprocessOptions): Draft {
  const id = ++uid
  settings.set(id, prefs ?? reprocessFormOptions(config.value!, s.reprocess_options))
  return { uid: id, start_ms: s.start_ms, end_ms: s.end_ms, speaker_id: s.speaker_id,
    text: s.text || '', review: s.review ?? 'pending' }
}
function chooseReview(b: Draft, event: Event) {
  const review = (event.target as HTMLSelectElement).value as Review
  if (review === b.review) return
  checkpoint()
  b.review = review
}
function chooseSpeaker(b: Draft, e: Event) {
  checkpoint()
  const value = (e.target as HTMLSelectElement).value
  if (value === '__NEW__') b.custom = ''
  else {
    delete b.custom
    b.speaker_id = value || null
  }
}
function checkpoint() {
  notice.value = ''
  undo.value.push(copy(blocks.value))
  if (undo.value.length > 80) undo.value.shift()
  redo.value = []
}
function select(i: number, locate = true) {
  if (busy.value) return
  selected.value = i
  divider.value = -1
  if (locate) {
    wave.value?.stop()
    void nextTick(() => wave.value?.seek(blocks.value[i].start_ms))
  }
}
function restore(forward: boolean) {
  const from = forward ? redo : undo
  const to = forward ? undo : redo
  const state = from.value.pop()
  if (!state) return
  to.value.push(copy(blocks.value))
  blocks.value = state
  select(Math.min(selected.value, state.length-1))
}
function reset() {
  checkpoint()
  blocks.value = copy(initial.value)
  select(before.value.findIndex(s => s.segment_id === segmentId.value))
}
function edge(i: number) {
  divider.value = i
  selected.value = i
  wave.value?.seek(blocks.value[i].end_ms)
  dragging = false
}
let dragging = false
function shift(i: number, point: number) {
  const a = blocks.value[i], b = blocks.value[i+1]
  if (!b || point <= a.start_ms || point >= b.end_ms || point === a.end_ms) return
  if (!dragging) checkpoint()
  dragging = true
  a.end_ms = b.start_ms = point
  for (const block of [a, b]) {
    const original = savedBlock(block)
    block.review = original ? original.review ?? 'pending' : 'needs_review'
  }
  wave.value?.seek(point)
}
const canSplit = computed(() => blocks.value.some(b => b.start_ms < (wave.value?.cursor ?? 0)
  && (wave.value?.cursor ?? 0) < b.end_ms))
function add(point: number) {
  const i = blocks.value.findIndex(b => b.start_ms < point && point < b.end_ms)
  if (i < 0) return
  checkpoint()
  const block = blocks.value[i]
  const id = ++uid
  settings.set(id, JSON.parse(JSON.stringify(settings.get(block.uid))))
  block.review = 'needs_review'
  blocks.value.splice(i, 1, { ...block, end_ms: point }, { ...block, start_ms: point, uid: id })
  edge(i)
}
function merge() {
  const i = divider.value
  if (i < 0) return
  checkpoint()
  const a = blocks.value[i], b = blocks.value[i+1]
  blocks.value.splice(i, 2, { ...a, end_ms: b.end_ms, review: 'needs_review', text: a.text + b.text })
  select(i)
}
function listen(i: number) {
  select(i, false)
  const b = blocks.value[i]
  void nextTick(() => wave.value?.play(b.start_ms, b.end_ms))
}
function key(event: KeyboardEvent) {
  if (!ready.value || busy.value || (event.target as HTMLElement)?.closest('textarea,input,select')) return
  const i = divider.value
  if (event.code === 'Space' && !(event.target as HTMLElement)?.closest('button:not([role=slider])')) wave.value?.toggle()
  else if (event.key === 'Delete' && !focused.value && i >= 0) merge()
  else if (event.key.toLowerCase() === 'z' && (event.ctrlKey || event.metaKey)) restore(event.shiftKey)
  else if (!focused.value && i >= 0 && ['ArrowLeft','ArrowRight'].includes(event.key)) {
    dragging = false
    shift(i, blocks.value[i].end_ms + (event.key === 'ArrowLeft' ? -10 : 10))
  } else return
  event.preventDefault()
}

function setWindow(segments: Segment[], index: number, preferences = new Map<string, SegmentReprocessOptions>()) {
  canMoveBack.value = index > 0
  canMoveForward.value = index < segments.length - 1
  const first = Math.max(0, index - 1)
  segmentId.value = segments[index].segment_id
  selected.value = index - first
  divider.value = -1
  before.value = segments.slice(first, index+2)
  settings.clear()
  initial.value = before.value.map(s => makeDraft(s, preferences.get(s.segment_id)))
  blocks.value = copy(initial.value)
  undo.value = []
  redo.value = []
}

async function moveWindow(step: -1 | 1) {
  if (busy.value || dirty.value || !(step < 0 ? canMoveBack.value : canMoveForward.value)) return
  moving.value = true
  wave.value?.stop()
  notice.value = error.value = ''
  try {
    const [result, task] = await Promise.all([getResult(taskId), getTask(taskId)])
    const center = result.segments.findIndex(s => s.segment_id === segmentId.value)
    const next = center + step
    if (center < 0 || !result.segments[next]) throw new Error('片段列表已变化，请刷新页面')
    const prefs = new Map(before.value.map((s, i) => [s.segment_id, settings.get(blocks.value[i].uid)!]))
    const failure = await router.replace({
      name: 'segment-edit', params: { taskId, segmentId: result.segments[next].segment_id }, query: route.query,
    })
    if (failure || disposed) return
    speakers.value = result.speakers
    setWindow(result.segments, next, prefs)
    resumeProcessing(task)
  } catch (err) {
    error.value = errorMessage(err)
  } finally {
    moving.value = false
  }
}

async function save() {
  if (busy.value || !dirty.value) return false
  wave.value?.stop()
  error.value = notice.value = ''
  const invalid = blocks.value.findIndex(b => b.custom !== undefined && !SPEAKER_ID_RE.test(b.custom))
  if (invalid >= 0) {
    select(invalid)
    error.value = '请填写新说话人 ID，限 1–32 位字母、数字、下划线或连字符'
    return false
  }
  saving.value = true
  try {
    const index = selected.value
    const structural = changedBounds.value
    const { segments } = await repartition(taskId, segmentId.value, before.value, blocks.value.map(b => ({
      ...data(b), review_override: !savedBlock(b) && b.review !== 'needs_review',
    })))
    const active = segments[index].segment_id
    const prefs = new Map(segments.map((s,i) => [s.segment_id, settings.get(blocks.value[i].uid)!]))
    const anchor = structural ? active : segmentId.value
    if (structural) {
      await router.replace({ name: 'segment-edit', params: { taskId, segmentId: anchor }, query: route.query })
    }
    const result = await getResult(taskId)
    speakers.value = result.speakers
    const center = result.segments.findIndex(s => s.segment_id === anchor)
    if (center < 0) throw new Error('分块已保存，列表已发生变化，请刷新页面')
    setWindow(result.segments, center, prefs)
    const next = before.value.findIndex(s => s.segment_id === active)
    if (next < 0) throw new Error('选中的片段已变化，请刷新页面')
    selected.value = next
    notice.value = structural ? '已保存分块和问题分类' : '已保存修改'
    return true
  } catch (err) {
    error.value = errorMessage(err)
    return false
  } finally {
    saving.value = false
  }
}

const confirmDialog = ref<HTMLDialogElement>()
function onReprocess() {
  if (dirty.value) confirmDialog.value?.showModal()
  else void run()
}
async function run() {
  confirmDialog.value?.close()
  if (busy.value || (dirty.value && !await save())) return
  const target = segment.value
  if (!target) return
  wave.value?.stop()
  notice.value = error.value = ''
  reprocessing.value = true
  op.value = null
  try {
    const res = await reprocessSegment(taskId, target.segment_id, {
      options: reprocessPayload(processing.value),
    })
    poll(res.op_id, target.segment_id)
  } catch (err) {
    reprocessing.value = false
    error.value = errorMessage(err)
  }
}

function poll(id: string, target: string) {
  async function tick() {
    if (disposed) return
    try {
      const status = await getOperation(id)
      op.value = status
      if (status.status === 'done') {
        const latest = await getSegment(taskId, target)
        const i = before.value.findIndex(b => b.segment_id === target)
        before.value[i] = latest
        initial.value[i] = makeDraft(latest)
        blocks.value[i] = { ...initial.value[i] }
        error.value = ''
        notice.value = '第 ' + (i+1) + ' 块已处理完成'
        reprocessing.value = false
        return
      }
      if (status.status === 'failed') {
        error.value = status.error?.message || '重新处理失败'
        reprocessing.value = false
        return
      }
    } catch (err) {
      error.value = '查询处理状态失败，正在重试。' + errorMessage(err)
    }
    if (!disposed) pollTimer = window.setTimeout(tick, 900)
  }
  void tick()
}
function resumeProcessing(task: Awaited<ReturnType<typeof getTask>>) {
  const active = task.operations?.find(o => (o.status === 'queued' || o.status === 'running')
    && before.value.some(s => s.segment_id === o.segment_id))
  if (active?.segment_id) {
    selected.value = before.value.findIndex(s => s.segment_id === active.segment_id)
    reprocessing.value = true
    poll(active.op_id, active.segment_id)
  }
}

function warn(e: BeforeUnloadEvent) {
  if (dirty.value) { e.preventDefault(); e.returnValue = '' }
}
onBeforeRouteLeave(() => !moving.value && !saving.value && (!dirty.value || window.confirm('放弃未保存的编辑？')))
onMounted(async () => {
  window.addEventListener('keydown', key)
  window.addEventListener('beforeunload', warn)
  try {
    const [result, cfg, task] = await Promise.all([getResult(taskId), getPublicConfig(), getTask(taskId)])
    config.value = cfg
    speakers.value = result.speakers
    const i = result.segments.findIndex(s => s.segment_id === segmentId.value)
    if (i < 0) throw new Error('片段已变化，请返回列表重新选择')
    setWindow(result.segments, i)
    resumeProcessing(task)
  } catch (err) { error.value = errorMessage(err) }
})
onBeforeUnmount(() => {
  disposed = true
  window.clearTimeout(pollTimer)
  window.removeEventListener('keydown', key)
  window.removeEventListener('beforeunload', warn)
})
</script>
<template>
  <div class="page edit-page">
    <header class="edit-header">
      <button :disabled="moving || saving" @click="router.push(back)"><Icon name="back" /> 返回片段列表</button>
      <h1>片段编辑</h1>
      <span class="muted">{{ segment?.segment_id ?? (current ? '新分块' : segmentId) }}</span>
      <div v-if="current" class="row nav">
        <button :disabled="busy || !selected" @click="select(selected-1)">上一块</button>
        <span>{{ selected+1 }} / {{ blocks.length }}</span>
        <button :disabled="busy || selected === blocks.length-1" @click="select(selected+1)">下一块</button>
      </div>
    </header>
    <p v-if="error" class="error-banner" role="alert">{{ error }}</p>
    <p v-if="notice" class="notice" role="status">{{ notice }}</p>
    <p v-if="!current && !error">加载片段…</p>
    <div v-if="current" class="edit-grid">
      <section class="card transcript-card">
        <div class="row spread">
          <h2><Icon name="wave" /> 试听与分块</h2>
          <div class="modes">
            <button :aria-pressed="!focused" @click="focused = false">完整时间轴</button>
            <button :aria-pressed="focused" @click="focused = true; divider = -1">聚焦当前块</button>
          </div>
        </div>
        <AudioRangePicker ref="wave" :key="waveKey" :focused="focused" :original-url="url"
          :lo="before[0].start_ms" :hi="before[before.length-1].end_ms" :busy="busy"
          :processed-parts="before" :blocks="blocks" :selected="selected" :divider="divider"
          @ready="ready = $event" @edge="edge" @select="select($event, false)" @shift="shift" @add="add" />
        <fieldset :disabled="busy">
          <div class="row tools">
            <template v-if="!focused">
              <button :disabled="!ready || !canSplit" @click="add(wave!.cursor)"><Icon name="split" /> 添加分割线</button>
              <button class="danger" :disabled="divider < 0" @click="merge">删除分割线</button>
            </template>
            <button :disabled="!undo.length" @click="restore(false)"><Icon name="undo" /> 撤销</button>
            <button :disabled="!redo.length" @click="restore(true)"><Icon name="redo" /> 重做</button>
            <button :disabled="!dirty" @click="reset">重置修改</button>
          </div>
          <div class="block-head muted" aria-hidden="true">
            <span>分块</span><span>说话人</span><span>ASR 文本</span><span>问题分类</span>
          </div>
          <div v-for="(b,i) in blocks" :key="b.uid" class="block" :class="{ chosen: selected === i }"
               @click.self="select(i)" @focusin="selected !== i && select(i)">
            <button class="block-label" :aria-pressed="selected === i" @click="select(i)"
                    @dblclick="focused = true" title="双击聚焦此块">
              <strong>第 {{ i+1 }} 块</strong>
              <small class="muted">{{ ((b.end_ms-b.start_ms)/1000).toFixed(2) }} 秒</small>
            </button>
            <div class="speaker-cell">
              <select :aria-label="'第 '+(i+1)+' 块说话人'" :title="b.speaker_id || '无说话人'"
                      :value="b.custom !== undefined ? '__NEW__' : b.speaker_id ?? ''" @change="chooseSpeaker(b,$event)">
                <option value="">无说话人</option>
                <option v-for="sp in speakers" :key="sp.speaker_id" :value="sp.speaker_id" :title="sp.speaker_id">{{ sp.display_name || sp.speaker_id }}</option>
                <option value="__NEW__">＋ 新建说话人</option>
              </select>
              <input v-if="b.custom !== undefined" v-model.trim="b.custom" type="text" maxlength="32"
                     placeholder="新说话人 ID" @beforeinput="checkpoint" />
            </div>
            <textarea v-model="b.text" :aria-label="'第 '+(i+1)+' 块 ASR 文本'" rows="1"
                      @beforeinput="checkpoint" placeholder="填写 ASR 文本" />
            <select :aria-label="'第 '+(i+1)+' 块问题分类'" class="review-color" :data-review="b.review" :value="b.review" @change="chooseReview(b, $event)">
              <option v-for="(label, k) in reviewLabels" :key="k" :value="k">{{ label }}</option>
            </select>
            <button class="listen" :disabled="!ready" @click="listen(i)">试听</button>
          </div>
          <p v-if="changedBounds" class="muted small">边界变化的块从原音切出，默认待重校验，可直接修改分类。保存不会运行 ASR，请核对拆分或合并后的文本。</p>
          <footer class="row">
            <button class="primary" :disabled="!dirty" @click="save"><Icon name="save" /> {{ saving ? '正在保存…' : '保存修改' }}</button>
            <span v-if="dirty" class="muted">保存所有修改后可移动显示范围</span>
            <div class="row nav" role="group" aria-label="移动显示范围">
              <button :disabled="dirty || !canMoveBack" @click="moveWindow(-1)">
                <Icon name="back" /> 前移一块
              </button>
              <button :disabled="dirty || !canMoveForward" @click="moveWindow(1)">
                后移一块 <Icon name="forward" />
              </button>
            </div>
          </footer>
        </fieldset>
      </section>

      <section class="card reprocess-card">
        <div class="row spread">
          <h2><Icon name="tune" /> 音频处理与识别</h2>
          <strong class="target">第 {{ selected+1 }} 块 · {{ ((current.end_ms-current.start_ms)/1000).toFixed(2) }} 秒</strong>
        </div>
        <p v-if="!config?.segment_reprocess_options" class="error-text">
          当前后端版本无法应用片段处理选项。请重启 AIVlogVoice 服务后刷新此页。
        </p>
        <p v-if="skipAsr" class="muted small">仅处理选中块的原音，保留文本和说话人。</p>
        <p v-else class="muted small">
          仅对选中块执行处理，识别结果将替换该块文本。
        </p>
        <ReprocessOptionsFields v-model="processing" :config="config" :disabled="busy" allow-skip />
        <div class="row">
          <button class="primary"
                  :disabled="busy || !config?.segment_reprocess_options || (processing.asr_engine === 'moss' && config?.moss?.available === false)"
                  @click="onReprocess">
            {{ reprocessing ? '重新处理中…' : skipAsr ? '仅执行后处理' : '从原始录音重新处理' }}
          </button>
          <span v-if="reprocessing && op" class="muted">
            阶段：{{ op.stage || 'queued' }}（{{ Math.round(op.progress || 0) }}%）
          </span>
        </div>
        <ProgressBar v-if="reprocessing && op" :percent="op.progress || 0" :label="`重新处理中 · ${op.stage || '排队'}`" />
        <section v-if="segment" class="meta-card">
          <h3>当前块元信息</h3>
          <div class="meta-grid">
            <div><span class="muted">类型</span> <span class="badge" :class="segment.kind">{{ segment.kind }}</span></div>
            <div><span class="muted">置信度</span> {{ segment.confidence === null ? '—' : segment.confidence.toFixed(2) }}</div>
            <div><span class="muted">响度增益</span> {{ segment.gain_db >= 0 ? '+' : '' }}{{ segment.gain_db.toFixed(1) }} dB</div>
            <div><span class="muted">响度</span> {{ segment.measured_lufs === null ? '—' : segment.measured_lufs.toFixed(1) + ' LUFS' }}</div>
            <div><span class="muted">时间范围</span> {{ segment.start_ms }} – {{ segment.end_ms }} ms</div>
            <div><span class="muted">说话人</span> {{ speakerDisplay(data(current).speaker_id, speakers) }}</div>
            <div><span class="muted">状态</span> {{ segment.edited ? '已人工修改' : '未修改' }}{{ segment.reprocessed ? ' · 已重处理' : '' }}</div>
          </div>
        </section>
        <p v-else class="muted">新分块保存后可查看元信息。</p>
      </section>
    </div>
    <dialog v-if="current" ref="confirmDialog">
      <h2>保存修改并处理第 {{ selected+1 }} 块？</h2>
      <p>将先保存所有已修改的块，再单独处理选中块。{{ skipAsr ? '保留手动填写的文本。' : '识别结果会替换该块的文本。' }}</p>
      <div class="row">
        <button @click="confirmDialog?.close()">取消</button>
        <button class="primary" @click="run">保存并继续处理</button>
      </div>
    </dialog>
  </div>
</template>

<style scoped>
.edit-page {
  max-width: 1920px;
  padding-inline: clamp(12px, 2.5vw, 48px);
}
.edit-grid {
  display: grid;
  align-items: start;
  grid-template-columns: minmax(0, 1.85fr) minmax(430px, 1fr);
  gap: 18px;
}
.edit-grid > section {
  min-width: 0;
  padding: clamp(16px, 1.25vw, 24px);
  overflow-wrap: anywhere;
}
.transcript-card {
  display: flex;
  flex-direction: column;
}
.transcript-card :deep(.picker) {
  margin: 6px 0 8px;
  border: 0;
  padding: 0;
  min-width: 0;
}
.transcript-card :deep(.viewport) {
  margin-top: 14px;
}
.transcript-card :deep(.controls) {
  display: inline-flex;
  vertical-align: middle;
  margin-right: 8px;
  max-width: 100%;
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
h2 {
  margin: 0 0 8px;
  font-size: 16px;
}
.small {
  font-size: 12px;
}
h2 .ui-icon { color:var(--primary); margin-right:4px; width:19px; height:19px; }
.reprocess-card :deep(fieldset) { background:#f8f9fd; border-radius:10px; padding:12px; }
.reprocess-card :deep(summary) { color:var(--primary); }
.reprocess-card {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.reprocess-card h2, .reprocess-card p {
  margin: 0;
}
.reprocess-card :deep(fieldset), .reprocess-card :deep(select) {
  min-width: 0;
  max-width: 100%;
}
.reprocess-card :deep(.enhancement-grid) {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}
.reprocess-card > .row {
  flex-wrap: wrap;
}
fieldset { border: 0; padding: 0; margin: 0; min-width: 0; }
.nav { margin-left: auto; }
.notice { color: #047857; }
.row { flex-wrap: wrap; }
.modes { display: flex; gap: 2px; background: #eef2fa; padding: 3px; border-radius: 8px; }
.modes button { background: transparent; border: none; }
.modes button[aria-pressed=true] { background: white; color: var(--primary); box-shadow: 0 1px 3px #173e8020; }
.tools { padding: 10px 0 16px; }
fieldset { container-type: inline-size; }
.block-head, .block {
  display: grid;
  grid-template-columns: 58px minmax(108px, 18%) minmax(0, 1fr) 116px 54px;
  align-items: center;
  gap: 8px;
  padding: 8px 10px;
  border: 1px solid transparent;
}
.block-head { font-size: 13px; padding-block: 0 6px; }
.block { border-color: var(--border); border-radius: 8px; margin-bottom: 8px; }
.block.chosen { border-color: #f7ac58; background: #fffbf5; }
.block-label { background: transparent; padding: 0; border: 0; text-align: left; }
.block-label small { display: block; margin-top: 3px; }
.block select, .block input, .block textarea { width: 100%; min-width: 0; padding: 6px 7px; }
.block textarea { field-sizing: content; min-height: 36px; max-height: 150px; line-height: 22px; resize: vertical; }
.speaker-cell { min-width: 0; }
.speaker-cell input { margin-top: 5px; }
.listen { padding-inline: 4px; }
@container (max-width: 570px) {
  .block-head { display: none; }
  .block { grid-template-columns: 56px minmax(0, 1fr) 116px 48px; }
  .block textarea { grid-row: 2; grid-column: 1 / -1; }
}
@container (max-width: 385px) {
  .block { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .block-label small { display: inline; margin-left: 5px; }
  .listen { grid-area: 1 / 2; justify-self: end; padding-inline: 10px; }
  .block textarea { grid-row: 3; }
}
.target { font-size: 13px; color: #9e4b0d; background: #fff4e6; border-radius: 6px; padding: 6px 10px; }
footer { position: sticky; bottom: 0; background: var(--panel); padding: 10px 0; }
.meta-card { border-top: 1px solid var(--border); padding-top: 14px; }
.meta-card h3 { font-size: 14px; margin: 0 0 12px; }
dialog { width: min(440px, 93vw); padding: 22px; color: inherit; border: 0; border-radius: 12px; }
dialog::backdrop { background: #0f172a66; }
dialog .row { justify-content: flex-end; }
@media (max-width: 650px) {
  .nav { margin-left: 0; }
}
.meta-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px 16px;
  font-size: 13px;
}
@media (max-width: 1023px) {
  .edit-grid { grid-template-columns: minmax(0, 1fr); }
  .meta-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
  .meta-grid, .reprocess-card :deep(.enhancement-grid) {
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: auto;
  }
  .edit-grid { gap: 12px; }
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
