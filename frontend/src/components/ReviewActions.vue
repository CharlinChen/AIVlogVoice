<script setup lang="ts">
import Icon from './Icon.vue'
import { computed, onBeforeUnmount, ref, shallowRef } from 'vue'
import { errorMessage } from '../api/client'
import { exportReview, patchSegment } from '../api/tasks'
import { reviewLabels, type Review, type Segment, type Speaker } from '../types'
import { formatRange, speakerDisplay } from '../utils/format'

const props = defineProps<{
  taskId: string
  segments: Segment[]
  scope: Segment[]
  speakers: Speaker[]
  busy: boolean
}>()
const emit = defineEmits<{ start: []; done: [message: string] }>()
const approved = computed(() => props.scope.filter(s => s.review === 'passed'))
const decisions = (Object.keys(reviewLabels) as Review[]).filter(k => k !== 'pending' && k !== 'needs_review')
const dialog = ref<HTMLDialogElement>()
const player = ref<HTMLAudioElement>()
const queue = shallowRef<Segment[]>([])
const index = ref(0)
const current = computed(() => queue.value[index.value])
const saving = ref(false)
const exporting = ref(false)
const prefix = ref('')
const problem = ref('')
const exportError = ref('')

function play() {
  const audio = player.value!
  const item = current.value
  problem.value = ''
  audio.src = item.audio_url || `/api/tasks/${props.taskId}/segments/${item.segment_id}/audio?v=${item.file_rev}`
  audio.play().catch(() => {
    if (current.value === item) problem.value = '播放失败，请点击播放器重试'
  })
}

function start() {
  emit('start')
  // Keep the original order when a decision removes an item from the filtered list.
  queue.value = [...props.segments]
  index.value = 0
  dialog.value!.showModal()
  play()
}

function stop() {
  player.value?.pause()
  queue.value = []
}
onBeforeUnmount(stop)

function onShortcut(event: KeyboardEvent) {
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey || event.isComposing ||
      saving.value || !dialog.value?.open || !current.value) return
  const action = decisions[Number(event.key) - 1]
  if (action) {
    event.preventDefault()
    void decide(action)
  }
}

async function decide(review: Review) {
  if (saving.value) return
  const item = current.value
  saving.value = true
  player.value?.pause()
  try {
    await patchSegment(props.taskId, item.segment_id, { review })
    item.review = review
    index.value++
    if (current.value) play()
    else {
      dialog.value?.close()
      emit('done', `已完成 ${index.value} 条校验`)
    }
  } catch (err) {
    problem.value = '保存失败，请重试。' + errorMessage(err)
  } finally {
    saving.value = false
  }
}

async function download() {
  exporting.value = true
  exportError.value = ''
  try {
    const meta = await exportReview(props.taskId, prefix.value.trim(), approved.value.map(s => s.segment_id))
    const link = document.createElement('a')
    link.href = meta.download_url
    link.download = meta.filename
    link.click()
    emit('done', `已打包 ${meta.segment_count} 条音频和 transcript.txt`)
  } catch (err) {
    exportError.value = errorMessage(err)
  } finally {
    exporting.value = false
  }
}
</script>

<template>
  <section class="card">
    <div class="row spread">
      <button class="primary" :disabled="busy || !segments.length || exporting" @click="start">
        <Icon name="headphones" /> 人工校验（{{ segments.length }}）
      </button>
      <form class="row" @submit.prevent="download">
        <label>导出说话人 <input v-model="prefix" type="text" maxlength="80" placeholder="填写文件名前缀" required /></label>
        <button class="primary" :disabled="busy || !approved.length || !prefix.trim() || exporting">
          <Icon name="download" /> {{ exporting ? '打包中…' : '导出通过音频（' + approved.length + '）' }}
        </button>
      </form>
    </div>
    <p class="muted">校验当前列表。导出仅包含筛选范围内已通过的片段，忽略问题分类。文件示例：{{ prefix.trim() || 'speaker' }}_001.mp3</p>
    <p v-if="exportError" role="alert">{{ exportError }}</p>
  </section>
  <dialog ref="dialog" @keydown="onShortcut" aria-label="人工校验" @cancel="saving && $event.preventDefault()" @close="stop">
    <div class="row spread">
      <strong>人工校验 · {{ index + 1 }} / {{ queue.length }}</strong>
      <button :disabled="saving" @click="dialog?.close()">结束校验</button>
    </div>
    <progress aria-label="本轮校验进度" :value="index" :max="queue.length || 1" />
    <template v-if="current">
      <p class="muted">{{ speakerDisplay(current.speaker_id, speakers) }} · {{ formatRange(current.start_ms, current.end_ms) }} · {{ reviewLabels[current.review ?? 'pending'] }}</p>
      <div class="transcript">{{ current.text || '（无文本）' }}</div>
    </template>
    <audio ref="player" controls />
    <p v-if="problem" role="alert">{{ problem }}</p>
    <div class="decisions">
      <button v-for="(key, i) in decisions" :key="key" :disabled="saving" @click="decide(key)"
              class="review-color" :data-review="key"><kbd>{{ i+1 }}</kbd> {{ reviewLabels[key] }}</button>
    </div>
  </dialog>
</template>

<style scoped>
.row { flex-wrap: wrap; }
p { margin: 12px 0 0; overflow-wrap: anywhere; }
[role=alert] { color: var(--danger); }
dialog {
  width: min(560px, 94vw);
  border: 0;
  border-radius: 14px;
  padding: 24px;
  color: var(--text);
  box-shadow: 0 20px 70px #0f172a33;
}
dialog::backdrop { background: #0f172a80; }
.transcript {
  margin: 20px 0;
  font-size: 18px;
  line-height: 1.6;
  max-height: 32vh;
  overflow: auto;
  overflow-wrap: anywhere;
}
audio { width: 100%; }
.decisions { margin-top: 18px; display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
progress { width:100%; height:7px; margin-top:12px; accent-color:var(--primary); }
section p { font-size:13px; }
form, label, input { max-width:100%; }
.decisions button { padding: 12px 4px; border-color:transparent; }
.decisions button:hover:not(:disabled) { border-color:currentColor; color:var(--ink); background:var(--tint); }
kbd { font: inherit; font-size:12px; padding:1px 5px; border:1px solid; border-radius:4px; }
@media (max-width:520px) {
  .decisions { grid-template-columns:repeat(2,1fr); }
  dialog { padding:14px; }
}
</style>
