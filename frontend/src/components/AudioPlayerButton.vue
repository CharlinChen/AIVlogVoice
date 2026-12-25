<script setup lang="ts">
import Icon from './Icon.vue'
import { useAudioPlayer } from '../composables/useAudioPlayer'

const props = defineProps<{
  segmentId: string
  audioUrl: string
  size?: 'sm' | 'md'
}>()

const { playingSegmentId, toggle } = useAudioPlayer()

function onClick() {
  void toggle(props.segmentId, props.audioUrl)
}
</script>

<template>
  <button
    class="play-btn"
    :class="{ playing: playingSegmentId === segmentId, [size || 'md']: true }"
    :title="playingSegmentId === segmentId ? '暂停' : '播放片段'"
    @click.stop="onClick"
  >
    <Icon :name="playingSegmentId === segmentId ? 'pause' : 'play'" />
  </button>
</template>

<style scoped>
.play-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 50%;
  padding: 0;
  background: #f0f1ff;
  border-color: transparent;
  color: var(--primary);
  width: 32px;
  height: 32px;
  flex: 0 0 32px;
}
.play-btn.sm {
  width: 28px;
  height: 28px;
  flex-basis: 28px;
}
.play-btn.playing {
  background: var(--primary);
  border-color: var(--primary);
  color: #fff;
}
</style>
