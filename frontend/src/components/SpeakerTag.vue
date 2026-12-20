<script setup lang="ts">
import { computed } from 'vue'
import { speakerColor } from '../utils/format'

const props = defineProps<{
  speakerId: string | null
  displayName?: string
  kind?: string
  clickable?: boolean
}>()

const emit = defineEmits<{ (e: 'select', speakerId: string | null): void }>()

const label = computed(() => {
  if (!props.speakerId) return '无语音'
  return props.displayName || props.speakerId
})

const color = computed(() => speakerColor(props.speakerId))

function onClick() {
  if (props.clickable) emit('select', props.speakerId)
}
</script>

<template>
  <span class="speaker-tag" :class="{ clickable: clickable && !!speakerId }" :style="{ borderColor: color, color }" @click="onClick">
    {{ label }}
  </span>
</template>

<style scoped>
.speaker-tag {
  display: inline-block;
  border: 1px solid;
  border-radius: 999px;
  padding: 1px 10px;
  font-size: 12px;
  line-height: 20px;
  white-space: nowrap;
  max-width: 160px;
  overflow: hidden;
  text-overflow: ellipsis;
}
.speaker-tag.clickable {
  cursor: pointer;
}
</style>
