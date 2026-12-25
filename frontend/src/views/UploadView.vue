<script setup lang="ts">
import Icon from '../components/Icon.vue'
import { onMounted, reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import { deleteTask, getPublicConfig, listTasks, retryTask, uploadTask } from '../api/tasks'
import { getMossStatus, stopMossService } from '../api/moss'
import type { AsrEngine, MossStatus, PublicConfig, TaskOptions, TaskSummary } from '../types'
import { errorMessage } from '../api/client'
import { formatDateTime, formatDurationMs, stageLabel, STATUS_LABEL } from '../utils/format'
import ProgressBar from '../components/ProgressBar.vue'
import CancelTaskButton from '../components/CancelTaskButton.vue'
import UploadDropzone from '../components/UploadDropzone.vue'
import { usePolling } from '../composables/usePolling'

const router = useRouter()
const tasks = ref<TaskSummary[]>([])
const config = ref<PublicConfig | null>(null)
const loading = ref(true)
const loadError = ref<string | null>(null)
const toast = ref<{ text: string; error?: boolean } | null>(null)
const uploads = ref<{ name: string; percent: number; abort: () => void; status: 'uploading' | 'done' | 'error' | 'aborted'; error?: string }[]>([])
let taskListRequest = 0

// task-level options (docs/design/06 §1)
const effects = [
  { key: 'enhance', name: '降噪 + 人声增强', short: '增强' },
  { key: 'sr', name: '超分', short: '超分' },
  { key: 'loudness', name: '响度归一', short: '归一' },
] as const
const pre = reactive({ enhance: true, sr: false, loudness: false })
const post = reactive({ enhance: true, sr: true, loudness: true })
const enhanceModel = ref('')

function processingOptions(): TaskOptions {
  if (config.value && !config.value.processing_options) return { enhance: pre.enhance, asr_engine: asrEngine.value }
  const options: TaskOptions = { asr_engine: asrEngine.value }
  if (enhanceModel.value) options.enhance_model = enhanceModel.value
  for (const { key } of effects) {
    options[`pre_${key}`] = pre[key]
    options[`post_${key}`] = pre[key] || post[key]
  }
  return options
}
const asrEngine = ref<AsrEngine>('funasr')
const mossStatus = ref<MossStatus | null>(null)
const mossStopping = ref(false)

function showToast(text: string, error = false) {
  toast.value = { text, error }
  window.setTimeout(() => {
    if (toast.value?.text === text) toast.value = null
  }, 3200)
}

async function refreshTasks(): Promise<boolean> {
  const request = ++taskListRequest
  try {
    const latest = await listTasks()
    if (request === taskListRequest) {
      tasks.value = latest
      loadError.value = null
    }
  } catch (err) {
    if (request === taskListRequest) {
      loadError.value = errorMessage(err)
      throw err
    }
  }
  return tasks.value.some((t) => t.status === 'running' || t.status === 'queued')
}

const polling = usePolling(refreshTasks, 1000)

async function uploadOne(file: File) {
  const controller = new AbortController()
  const entry = {
    name: file.name,
    percent: 0,
    abort: () => controller.abort(),
    status: 'uploading' as 'uploading' | 'done' | 'error' | 'aborted',
    error: undefined as string | undefined,
  }
  uploads.value.push(entry)
  try {
    await uploadTask(
      file,
      (p) => {
        entry.percent = p
      },
      controller.signal,
      processingOptions(),
    )
    entry.status = 'done'
    showToast(`已上传 ${file.name}，开始处理`)
    await refreshTasks()
    polling.start()
    void refreshMossStatus()
  } catch (err: any) {
    if (err?.code === 'aborted') {
      entry.status = 'aborted'
    } else {
      entry.status = 'error'
      entry.error = errorMessage(err)
      showToast(`上传失败: ${entry.error}`, true)
    }
  }
}

async function onFiles(files: File[]) {
  for (const f of files) {
    await uploadOne(f)
  }
}

async function onRetry(taskId: string) {
  try {
    await retryTask(taskId)
    showToast('已重新排队')
    await refreshTasks()
    polling.start()
  } catch (err) {
    showToast(errorMessage(err), true)
  }
}

async function onCancelled() {
  showToast('任务已强行结束')
  await refreshTasks().catch(() => {})
  void refreshMossStatus()
}

async function onDelete(task: TaskSummary) {
  if (!window.confirm(`确认删除任务「${task.filename}」？工作区文件将一并删除。`)) return
  try {
    await deleteTask(task.task_id)
    showToast('已删除')
    await refreshTasks()
  } catch (err) {
    showToast(errorMessage(err), true)
  }
}

function openTask(task: TaskSummary) {
  void router.push(`/tasks/${task.task_id}`)
}

async function refreshMossStatus() {
  try {
    mossStatus.value = await getMossStatus()
  } catch {
    /* keep previous status on transient errors */
  }
}

const mossPolling = usePolling(async () => {
  await refreshMossStatus()
  // always continue while the page is open: vLLM may be started/stopped by
  // the worker (MOSS task start, FunASR task start) without a page action
  return true
}, 2000)

async function onStopMoss() {
  if (mossStopping.value) return
  mossStopping.value = true
  try {
    await stopMossService()
    showToast('正在停止 vLLM 服务')
    await refreshMossStatus()
    mossPolling.start()
  } catch (err) {
    showToast(errorMessage(err), true)
  } finally {
    mossStopping.value = false
  }
}

function optionLabel(task: TaskSummary): string {
  const opt = task.options || {}
  const engine = opt.asr_engine === 'moss' ? 'MOSS' : 'VAD+ASR'
  if (opt.pre_enhance !== undefined) {
    const selected = (stage: 'pre' | 'post') =>
      effects.filter(({ key }) => opt[`${stage}_${key}`]).map(e => e.short).join('、') || '无'
    return `${engine} · 预处理 ${selected('pre')} · 后处理 ${selected('post')}`
  }
  const enh = opt.enhance === false ? '识别前降噪关' : '识别前降噪开'
  return `${engine} · ${enh}`
}

function mossStateLabel(s: MossStatus | null): string {
  if (!s) return '状态未知'
  switch (s.state) {
    case 'running':
      return s.busy ? '运行中（有任务）' : '运行中（常驻）'
    case 'starting':
      return '启动中…'
    case 'stopping':
      return '停止中…'
    default:
      return '未运行'
  }
}

onMounted(async () => {
  try {
    config.value = await getPublicConfig()
    const modelConfig = config.value.segment_enhancement
    const configured = config.value.profile.enhance.model
    if (modelConfig) {
      enhanceModel.value = configured && modelConfig.models.includes(configured)
        ? configured
        : modelConfig.defaults.model
    }
  } catch {
    config.value = null
  }
  void refreshMossStatus()
  mossPolling.start()
  try {
    await refreshTasks()
    if (tasks.value.some((t) => t.status === 'running' || t.status === 'queued')) {
      polling.start()
    }
  } finally {
    loading.value = false
  }
})
</script>

<template>
  <div class="page">
    <header class="header row">
      <span class="brand"><Icon name="wave" /></span>
      <h1>AIVlogVoice</h1>
      <span class="muted">音频工作台</span>
      <small v-if="config" class="profile">默认配置 · {{ config.model_profile }} / {{ config.profile.enhance.model || '无增强' }} + {{ config.profile.asr.model }}</small>
    </header>

    <section class="card upload-card">
      <UploadDropzone :disabled="false" @files="onFiles" />
      <div class="options">
        <h2><Icon name="tune" /> 处理配置</h2>
        <div v-if="config && !config.processing_options" class="option-row">
          <label class="option-check"><input v-model="pre.enhance" type="checkbox" />识别前降噪 + 人声增强</label>
          <span class="muted">当前后端仅支持识别前降噪，重启后端后可分别设置预处理和后处理。</span>
        </div>
        <div v-else class="processing-grid">
          <span class="option-label">预处理</span>
          <label v-for="effect in effects" :key="'pre-' + effect.key" class="option-check">
            <input v-model="pre[effect.key]" type="checkbox" :aria-label="'预处理 ' + effect.name" />
            {{ effect.name }}
          </label>
          <span class="option-label">后处理</span>
          <label v-for="effect in effects" :key="'post-' + effect.key" class="option-check"
                 :class="{ inherited: pre[effect.key] }"
                 :title="pre[effect.key] ? '已在预处理完成，取消上方勾选后可调整' : undefined">
            <input type="checkbox" :aria-label="'后处理 ' + effect.name"
                   :checked="pre[effect.key] || post[effect.key]" :disabled="pre[effect.key]"
                   @change="post[effect.key] = ($event.target as HTMLInputElement).checked" />
            {{ effect.name }}
          </label>
        </div>
        <div v-if="config?.processing_options" class="muted processing-note">
          预处理应用于整段录音，后处理仅补做各片段尚未执行的步骤。
          <span v-if="asrEngine === 'moss'">MOSS 未识别片段固定放大、降噪后补识别一次，不受以上选项影响。</span>
        </div>
        <div v-if="config?.segment_enhancement" class="option-row">
          <label class="option-label" for="upload-enhance-model">降噪模型</label>
          <select id="upload-enhance-model" v-model="enhanceModel">
            <option v-for="model in config.segment_enhancement.models" :key="model" :value="model">
              {{ model }}
            </option>
          </select>
        </div>
        <div class="option-row">
          <label class="option-label">ASR 方案</label>
          <div class="option-radios">
            <label class="option-check">
              <input v-model="asrEngine" type="radio" value="funasr" />
              <span>VAD+ASR（FunASR）</span>
            </label>
            <label class="option-check">
              <input v-model="asrEngine" type="radio" value="moss" :disabled="config?.moss?.available === false" />
              <span>MOSS（MOSS-Transcribe-Diarize）</span>
            </label>
            <span v-if="config?.moss && config.moss.available === false" class="muted warn">
              MOSS 不可用：{{ config.moss.unavailable_reason || '缺少 vLLM 或模型' }}
            </span>
          </div>
        </div>
        <div class="option-row moss-row">
          <label class="option-label">vLLM 服务</label>
          <div class="moss-status">
            <span class="badge" :class="`moss-${mossStatus?.state || 'stopped'}`">{{ mossStateLabel(mossStatus) }}</span>
            <span v-if="mossStatus?.base_url" class="muted">{{ mossStatus.base_url }}</span>
            <button class="small" :disabled="mossStopping || mossStatus?.state === 'stopped' || mossStatus?.busy" @click="onStopMoss">
              停止 vLLM 服务
            </button>
            <span class="muted">MOSS 按需启动，识别完成后自动释放本服务占用的显存。</span>
          </div>
        </div>
      </div>
      <div v-if="uploads.length" class="uploads">
        <div v-for="(u, i) in uploads" :key="i" class="upload-item">
          <div class="spread">
            <span class="upload-name">{{ u.name }}</span>
            <span class="muted">
              <template v-if="u.status === 'uploading'">上传中 {{ u.percent }}% <button class="link" @click="u.abort()">取消</button></template>
              <template v-else-if="u.status === 'done'">上传完成</template>
              <template v-else-if="u.status === 'aborted'">已取消</template>
              <template v-else>失败：{{ u.error }}</template>
            </span>
          </div>
          <ProgressBar v-if="u.status === 'uploading'" :percent="u.percent" />
        </div>
      </div>
    </section>

    <section class="card list-card">
      <div class="spread section-head">
        <h2>任务列表 <span class="badge">{{ tasks.length }}</span></h2>
        <button class="subtle" @click="refreshTasks(); refreshMossStatus()"><Icon name="refresh" />刷新</button>
        <span v-if="polling.paused.value" class="muted">
          连接中断，<button class="link" @click="polling.start()">重试</button>
        </span>
      </div>
      <div v-if="loadError" class="error-banner">
        加载失败：{{ loadError }} <button @click="refreshTasks()">重试</button>
      </div>
      <div v-if="loading" class="muted">加载中…</div>
      <div v-else-if="!tasks.length" class="muted empty">暂无任务，请上传音频文件开始处理</div>
      <div v-else class="task-list">
        <div class="task-labels muted"><span>文件名</span><span>时长</span><span>状态</span><span>处理配置</span><span>创建时间</span><span>操作</span></div>
        <div v-for="task in tasks" :key="task.task_id" class="task-row">
          <div class="task-main">
            <div class="row task-title">
              <strong class="filename">{{ task.filename }}</strong>
              <span class="muted">{{ formatDurationMs(task.duration_ms) }}</span>
              <span class="badge" :class="`status-${task.status}`">{{ STATUS_LABEL[task.status] || task.status }}</span>
              <div class="config-summary">
                <span v-if="task.options?.asr_engine">{{ optionLabel(task) }}</span>
                <small v-if="task.options?.enhance_model && (task.options.pre_enhance || task.options.post_enhance)" class="muted">{{ task.options.enhance_model }}</small>
              </div>
              <span class="muted task-time">{{ formatDateTime(task.created_at) }}</span>
            </div>
            <div v-if="task.status === 'running' || task.status === 'queued'" class="task-progress">
              <ProgressBar :percent="task.overall_percent" :status="task.status" :label="`${task.overall_percent.toFixed(0)}% ${stageLabel(task.stage)} ${task.message || ''}`" />
            </div>
            <div v-if="(task.status === 'failed' || task.status === 'interrupted') && task.error" class="task-error">
              {{ task.status === 'interrupted' ? '服务重启导致中断' : `失败（${stageLabel(task.error.stage)}）：${task.error.message}` }}
            </div>
          </div>
          <div class="task-actions">
            <button v-if="task.status === 'done' || task.status === 'running'" class="soft" @click="openTask(task)">
              {{ task.status === 'done' ? '进入' : '查看进度' }}
            </button>
            <CancelTaskButton v-if="task.status === 'queued' || task.status === 'running'" :task-id="task.task_id"
              @cancelled="onCancelled" @error="showToast($event, true)" />
            <button v-if="task.status === 'failed' || task.status === 'interrupted' || task.status === 'cancelled'" class="primary" @click="onRetry(task.task_id)">重试</button>
            <button v-if="task.status !== 'queued' && task.status !== 'running'" class="subtle remove" title="删除任务" :aria-label="'删除 '+task.filename" @click="onDelete(task)"><Icon name="trash" /></button>
          </div>
        </div>
      </div>
    </section>

    <div v-if="toast" class="toast" :class="{ error: toast.error }">{{ toast.text }}</div>
  </div>
</template>

<style scoped>
.header {
  margin-bottom: 16px;
}
h1 {
  margin: 0 0 4px;
  font-size: 24px;
}
h2 {
  margin: 0;
  font-size: 16px;
}
.upload-card {
  margin-bottom: 18px;
}
.uploads {
  margin-top: 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.upload-item {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 10px;
}
.upload-name {
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
button.link {
  border: none;
  background: transparent;
  color: var(--primary);
  padding: 0 2px;
}
.section-head {
  margin-bottom: 10px;
}
.task-list {
  display: flex;
  flex-direction: column;
}
.task-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 4px;
  border-bottom: 1px solid var(--border);
}
.task-row:last-child {
  border-bottom: none;
}
.task-main {
  flex: 1 1 auto;
  min-width: 0;
}
.task-title {
  flex-wrap: wrap;
}
.filename {
  max-width: 420px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.task-time {
  font-size: 12px;
}
.task-progress {
  margin-top: 8px;
  max-width: 560px;
}
.task-error {
  margin-top: 6px;
  color: var(--danger);
  font-size: 13px;
}
.task-actions {
  display: flex;
  gap: 8px;
  flex: 0 0 auto;
}
.options {
  display: flex;
  flex-direction: column;
  gap: 13px;
  min-width: 0;
}
.option-row {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.option-label {
  font-size: 13px;
  font-weight: 600;
  min-width: 82px;
}
.option-check {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  cursor: pointer;
}
.processing-grid {
  display: grid;
  grid-template-columns: 82px max-content max-content max-content;
  align-items: center;
  gap: 10px 12px;
}
.processing-grid input { margin: 0; accent-color: var(--primary, #4458d9); }
.inherited { cursor: default; color: var(--muted); }
.processing-note { font-size: 12px; line-height: 1.6; }
.processing-note span { display: block; }
@media (max-width: 650px) {
  .processing-grid { grid-template-columns: max-content 1fr auto auto; gap: 10px 8px; }
  .processing-grid .option-label { min-width: 0; }
  .processing-grid .option-check { font-size: 12px; gap: 4px; }
}
.option-radios {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
}
.moss-status {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  font-size: 13px;
}
button.small {
  padding: 2px 8px;
  font-size: 12px;
}
.warn {
  color: #b91c1c;
}
.empty {
  padding: 16px 0;
}
.error-banner {
  color: #b91c1c;
  background: #fee2e2;
  padding: 8px 12px;
  border-radius: 6px;
  margin-bottom: 10px;
}
.brand { background: var(--primary); color: white; display: grid; place-items: center; width: 40px; height: 40px; border-radius: 12px; }
.brand .ui-icon { width: 26px; height: 26px; }
.header { margin-bottom: 22px; flex-wrap: wrap; }
.header h1 { margin: 0; }
.profile { margin-left:auto; color:var(--muted); overflow-wrap:anywhere; }
@media(max-width:760px) { .profile { display:none; } }
.header .muted { padding-left: 14px; border-left: 1px solid var(--border); }
.upload-card { display: grid; grid-template-columns: minmax(0, 1fr) minmax(530px, 1.25fr); gap: 26px; }
.uploads { grid-column: 1 / -1; }
.options h2 .ui-icon { color: var(--primary); margin-right: 4px; }
.option-radios, .moss-status { flex: 1 1 270px; }
.moss-row { padding-top: 12px; border-top: 1px solid var(--border); }
.moss-status .muted:last-child { font-size: 12px; }
.section-head .badge { background: #edeefe; color: var(--primary-dark); margin-left: 6px; }
.config-summary { font-size: 13px; color: #42516b; }
.config-summary small { display: block; margin-top: 3px; font-size: 12px; }
.task-actions .remove:hover { background: #fff0f2; color: var(--danger); }
.task-labels { display: none; }
@media (min-width: 1060px) {
  .task-row, .task-labels { display: grid; grid-template-columns: minmax(180px,1fr) 78px 82px minmax(275px,1.35fr) 136px 146px; gap: 14px; padding: 14px 12px; }
  .task-labels { background: #f6f8fc; font-size: 12px; border-radius: 8px; padding-block: 10px; }
  .task-labels span:last-child { text-align: right; padding-right: 12px; }
  .task-main, .task-title { display: contents; }
  .task-row .badge { justify-self: start; }
  .task-actions { grid-column: 6; grid-row: 1; justify-content: flex-end; }
  .task-error, .task-progress { grid-column: 1 / -1; }
  .task-row:hover { background: #fafbff; }
}
@media (max-width: 1059px) {
  .upload-card { grid-template-columns: minmax(0, 1fr); }
  .task-row, .task-actions { flex-wrap: wrap; }
  .task-main { flex-basis: 420px; }
  .filename, .option-row select { max-width: 100%; }
}
@media (max-width: 500px) {
  .processing-grid { grid-template-columns: minmax(0, 1fr) auto auto; }
  .processing-grid .option-label { grid-column: 1 / -1; }
  .option-check input { flex: none; }
}
</style>
