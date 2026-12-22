<script setup lang="ts">
import { computed, ref } from 'vue'
import type { Segment, Speaker } from '../types'
import AudioPlayerButton from './AudioPlayerButton.vue'
import SpeakerTag from './SpeakerTag.vue'
import { formatRange, formatTimeMs } from '../utils/format'

const props = defineProps<{
  taskId: string
  segment: Segment
  speakers: Speaker[]
  playing: boolean
  tailDraft?: number
  canExtend?: boolean
}>()

const emit = defineEmits<{
  (e: 'select-speaker', speakerId: string | null): void
  (e: 'edit', segmentId: string): void
  (e: 'extend'): void
}>()

const expanded = ref(false)

const displaySpeaker = computed(() => {
  if (!props.segment.speaker_id) return '无语音'
  const spk = props.speakers.find((s) => s.speaker_id === props.segment.speaker_id)
  return spk?.display_name || props.segment.speaker_id
})

const audioUrl = computed(
  () => props.segment.audio_url || `/api/tasks/${props.taskId}/segments/${props.segment.segment_id}/audio?v=${props.segment.file_rev}`,
)

const textDisplay = computed(() => {
  if (props.segment.kind === 'non_speech' && !props.segment.text) return '（无语音）'
  if (!props.segment.text) return '（低置信，无文本）'
  return props.segment.text
})

function rowClass() {
  return {
    [`kind-${props.segment.kind}`]: true,
    playing: props.playing,
  }
}
</script>

<template>
  <div class="segment-row" :class="rowClass()">
    <div class="col-play">
      <AudioPlayerButton :segment-id="segment.segment_id" :audio-url="audioUrl" />
    </div>
    <div class="col-time" :title="`${segment.start_ms}ms – ${segment.end_ms}ms（时长 ${segment.end_ms - segment.start_ms}ms）`">
      <span class="time-point">{{ formatTimeMs(segment.start_ms) }}</span>
      <span class="time-range muted">{{ formatRange(segment.start_ms, segment.end_ms) }}</span>
      <span v-if="tailDraft" class="time-range muted">待保存至 {{ formatTimeMs(segment.end_ms + tailDraft) }}</span>
    </div>
    <div class="col-speaker">
      <SpeakerTag
        :speaker-id="segment.speaker_id"
        :display-name="displaySpeaker"
        :kind="segment.kind"
        clickable
        @select="(sid) => emit('select-speaker', sid)"
      />
      <span v-if="segment.kind === 'low_confidence'" class="badge low_confidence">低置信</span>
    </div>
    <div class="col-text" :class="{ expanded }" @click="expanded = !expanded" :title="expanded ? '点击收起' : '点击展开'">
      <span :class="{ 'empty-text': !segment.text }">{{ textDisplay }}</span>
      <span v-if="segment.edited" class="flag" title="已人工修改">已改</span>
      <span v-if="segment.reprocessed" class="flag" title="已从原始片段重新处理">已重处理</span>
    </div>
    <div class="col-actions">
      <span class="seg-id muted">{{ segment.segment_id }}</span>
      <button v-if="canExtend" class="edit-btn" @click.stop="emit('extend')">尾部 +100 ms</button>
      <button class="edit-btn" @click.stop="emit('edit', segment.segment_id)">编辑</button>
    </div>
  </div>
</template>

<style scoped>
.segment-row {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 8px 12px;
  border-bottom: 1px solid var(--border);
  background: #fff;
  min-height: 52px;
  border-left: 4px solid transparent;
}
.segment-row.kind-low_confidence {
  background: var(--warn-bg);
  border-left-color: var(--warn-border);
}
.segment-row.kind-non_speech {
  background: var(--muted-bg);
  border-left-color: #cbd5e1;
  color: var(--muted);
}
.segment-row.playing {
  background: #eff6ff;
}
.col-play {
  flex: 0 0 36px;
}
.col-time {
  flex: 0 0 190px;
  display: flex;
  flex-direction: column;
  gap: 2px;
  font-variant-numeric: tabular-nums;
}
.time-point {
  font-weight: 600;
}
.time-range {
  font-size: 11px;
}
.col-speaker {
  flex: 0 0 190px;
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.col-text {
  flex: 1 1 auto;
  min-width: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  cursor: pointer;
}
.col-text.expanded {
  white-space: normal;
  overflow: visible;
  word-break: break-word;
}
.empty-text {
  color: var(--muted);
}
.flag {
  display: inline-block;
  font-size: 11px;
  color: #1d4ed8;
  background: #dbeafe;
  border-radius: 4px;
  padding: 0 4px;
  margin-left: 6px;
}
.col-actions {
  flex: 0 0 auto;
  display: flex;
  align-items: center;
  gap: 8px;
}
.seg-id {
  font-size: 11px;
}
.edit-btn {
  padding: 4px 10px;
}
@media (max-width: 900px) {
  .segment-row {
    flex-wrap: wrap;
  }
  .col-time,
  .col-speaker {
    flex: 0 0 auto;
  }
  .col-text {
    flex-basis: 100%;
    order: 5;
  }
}
</style>
