<script setup lang="ts">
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
        人工校验（{{ segments.length }}）
      </button>
      <form class="row" @submit.prevent="download">
        <label>导出说话人 <input v-model="prefix" type="text" maxlength="80" placeholder="填写文件名前缀" required /></label>
        <button class="primary" :disabled="busy || !approved.length || !prefix.trim() || exporting">
          {{ exporting ? '打包中…' : '导出通过音频（' + approved.length + '）' }}
        </button>
      </form>
    </div>
    <p class="muted">校验当前列表。导出包含所选说话人和时长范围内全部已通过片段，忽略问题分类筛选。文件示例：{{ prefix.trim() || 'speaker' }}_001.mp3</p>
    <p v-if="exportError" role="alert">{{ exportError }}</p>
  </section>
  <dialog ref="dialog" aria-label="人工校验" @cancel="saving && $event.preventDefault()" @close="stop">
    <div class="row spread">
      <strong>人工校验 · {{ index + 1 }} / {{ queue.length }}</strong>
      <button :disabled="saving" @click="dialog?.close()">结束校验</button>
    </div>
    <template v-if="current">
      <p class="muted">{{ speakerDisplay(current.speaker_id, speakers) }} · {{ formatRange(current.start_ms, current.end_ms) }} · {{ reviewLabels[current.review ?? 'pending'] }}</p>
      <div class="transcript">{{ current.text || '（无文本）' }}</div>
    </template>
    <audio ref="player" controls />
    <p v-if="problem" role="alert">{{ problem }}</p>
    <div class="decisions">
      <button v-for="key in decisions" :key="key" :disabled="saving" @click="decide(key)"
              :class="{ primary: key === 'passed', danger: key === 'excluded' }">{{ reviewLabels[key] }}</button>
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
.decisions button { padding: 12px 4px; }
</style>
