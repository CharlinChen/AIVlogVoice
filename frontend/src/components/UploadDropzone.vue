<script setup lang="ts">
import Icon from './Icon.vue'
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
    @keydown.enter.prevent="pick" @keydown.space.prevent="pick"
    @drop="onDrop"
    @dragover="onDragOver"
    @dragleave="onDragLeave"
  >
    <div class="illustration" aria-hidden="true">
      <svg viewBox="0 0 360 80" preserveAspectRatio="none">
        <line v-for="i in 60" :key="i" :x1="i*6-3" :x2="i*6-3"
              :y1="38-28*Math.sin(i*.38)**2*Math.sin(i*.052)**2" :y2="42+28*Math.sin(i*.38)**2*Math.sin(i*.052)**2" />
      </svg>
      <span><Icon name="upload" /></span>
    </div>
    <div class="dz-title">拖入音频或视频文件</div>
    <div class="dz-sub muted">支持 WAV、MP3、M4A、FLAC、MP4 等格式</div>
    <span class="choose">选择文件</span>
    <div class="dz-sub muted">支持多选，按当前配置依次处理</div>
    <input ref="inputRef" type="file" accept="audio/*,video/*" multiple hidden @change="onInputChange" />
  </div>
</template>

<style scoped>
.dropzone {
  display: grid;
  align-content: center;
  justify-items: center;
  border: 1.5px dashed #b9b8ef;
  border-radius: 10px;
  padding: 28px 16px;
  text-align: center;
  cursor: pointer;
  background: linear-gradient(145deg, #f7f7ff, #eef3ff);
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
.choose { background: var(--primary); color: white; font-weight: 600; padding: 9px 26px; border-radius: 8px; margin: 20px 0 10px; }
.illustration { position: relative; width: min(100%, 360px); height: 80px; display: grid; place-items: center; margin-bottom: 10px; }
.illustration > svg { position: absolute; width: 100%; height: 100%; stroke: #aaa8fa; stroke-width: 3; stroke-linecap: round; }
.illustration span { display: grid; place-items: center; width: 62px; height: 62px; background: white; border-radius: 18px; z-index: 1; box-shadow: 0 6px 20px #5046df18; }
.illustration .ui-icon { width: 30px; height: 30px; color: var(--primary); }
.dz-title { font-size: 19px; }
</style>
