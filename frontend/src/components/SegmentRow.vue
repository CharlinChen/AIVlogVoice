<script setup lang="ts">
import Icon from './Icon.vue'
import { computed, ref } from 'vue'
import { reviewLabels } from '../types'
import type { Segment, Speaker } from '../types'
import AudioPlayerButton from './AudioPlayerButton.vue'
import SpeakerTag from './SpeakerTag.vue'
import { formatRange } from '../utils/format'

const props = defineProps<{
  taskId: string
  segment: Segment
  speakers: Speaker[]
  playing: boolean
}>()

const emit = defineEmits<{
  (e: 'select-speaker', speakerId: string | null): void
  (e: 'edit', segmentId: string): void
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
  <div class="segment-row segment-columns" :class="rowClass()">
    <div class="col-play">
      <AudioPlayerButton :segment-id="segment.segment_id" :audio-url="audioUrl" />
    </div>
    <div class="col-time" :title="`${segment.start_ms}ms – ${segment.end_ms}ms（时长 ${segment.end_ms - segment.start_ms}ms）`">
      {{ formatRange(segment.start_ms, segment.end_ms) }}
    </div>
    <span class="duration">{{ ((segment.end_ms - segment.start_ms) / 1000).toFixed(2) }} s</span>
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
    <span class="badge review-color" :data-review="segment.review">{{ reviewLabels[segment.review ?? 'pending'] }}</span>
    <button class="edit-btn subtle" :title="segment.segment_id" @click.stop="emit('edit', segment.segment_id)"><Icon name="edit" />编辑</button>
  </div>
</template>

<style scoped>
.segment-row { border-top: 1px solid #edf0f6; font-size: 14px; }
.segment-row:hover { background: #f7f8ff; }
.segment-row.playing { background: #efefff; box-shadow: inset 3px 0 var(--primary); }
.col-time, .duration { font-size: 13px; color: #4c5a73; }
.duration, .empty-text, .kind-non_speech .col-time { color: var(--muted); }
.col-speaker { display:flex; flex-wrap:wrap; align-items:center; gap:4px; }
.col-text { cursor:pointer; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; line-height:1.7; }
.col-text.expanded { overflow-wrap:anywhere; white-space:pre-wrap; }
.flag { font-size:11px; background:#eef2ff; color:#555baa; margin-left:8px; padding:2px 5px; border-radius:4px; }
.review-color { justify-self:start; }
.edit-btn { padding:5px; color:var(--primary-dark); }
@media(max-width:900px) {
  .col-time { grid-column: 2 / 4; }
  .duration { text-align:right; }
  .col-speaker { grid-column: 2; }
  .col-text { grid-row: 3; grid-column: 2 / -1; }
  .edit-btn { grid-row:2; grid-column:4; }
  .review-color { grid-row:2; grid-column:3; }
}
</style>
