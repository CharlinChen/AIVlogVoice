<script setup lang="ts">
import { ref } from 'vue'

const props = defineProps<{
  disabled?: boolean
}>()

const emit = defineEmits<{
  (e: 'files', files: File[]): void
}>()

const dragOver = ref(false)
const inputRef = ref<HTMLInputElement | null>(null)

function pick() {
  if (props.disabled) return
  inputRef.value?.click()
}

function onInputChange(ev: Event) {
  const target = ev.target as HTMLInputElement
  const files = Array.from(target.files || [])
  if (files.length) emit('files', files)
  target.value = ''
}

function onDrop(ev: DragEvent) {
  ev.preventDefault()
  dragOver.value = false
  if (props.disabled) return
  const files = Array.from(ev.dataTransfer?.files || []).filter(
    (f) => f.type.startsWith('audio/') || f.type.startsWith('video/') || /\.(wav|mp3|m4a|aac|flac|ogg|opus|wma|mp4|mov|mkv|webm)$/i.test(f.name),
  )
  if (files.length) emit('files', files)
}

function onDragOver(ev: DragEvent) {
  ev.preventDefault()
  if (!props.disabled) dragOver.value = true
}

function onDragLeave() {
  dragOver.value = false
}
</script>

<template>
  <div
    class="dropzone"
    :class="{ 'drag-over': dragOver, disabled }"
    role="button"
    tabindex="0"
    @click="pick"
    @keydown.enter.prevent="pick"
    @drop="onDrop"
    @dragover="onDragOver"
    @dragleave="onDragLeave"
  >
    <div class="dz-title">拖拽音频文件到此处，或点击选择</div>
    <div class="dz-sub muted">支持 wav / mp3 / m4a / flac / ogg / aac 等，可处理 2 小时以上长音频，可多选逐个上传</div>
    <input ref="inputRef" type="file" accept="audio/*,video/*" multiple hidden @change="onInputChange" />
  </div>
</template>

<style scoped>
.dropzone {
  border: 2px dashed var(--border);
  border-radius: 10px;
  padding: 28px 16px;
  text-align: center;
  cursor: pointer;
  background: #fff;
  transition: border-color 0.15s, background 0.15s;
}
.dropzone:hover,
.dropzone.drag-over {
  border-color: var(--primary);
  background: #eff6ff;
}
.dropzone.disabled {
  opacity: 0.6;
  cursor: not-allowed;
}
.dz-title {
  font-size: 16px;
  font-weight: 600;
  margin-bottom: 6px;
}
.dz-sub {
  font-size: 13px;
}
</style>
