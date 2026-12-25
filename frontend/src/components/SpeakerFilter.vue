<script setup lang="ts">
import { computed } from 'vue'
import type { Speaker } from '../types'

const props = defineProps<{
  speakers: Speaker[]
  modelValue: string | null | undefined
}>()

const emit = defineEmits<{ (e: 'update:modelValue', value: string | null | undefined): void }>()

const value = computed({
  get: () => props.modelValue === null ? 'UNKNOWN' : props.modelValue ?? 'ALL',
  set: (v: string) => {
    if (v === 'ALL') emit('update:modelValue', undefined)
    else if (v === 'UNKNOWN') emit('update:modelValue', null)
    else if (v === 'LOW_CONF') emit('update:modelValue', 'LOW_CONF')
    else emit('update:modelValue', v)
  },
})
</script>

<template>
  <select v-model="value" class="speaker-filter">
    <option value="ALL">全部说话人</option>
    <option v-for="spk in speakers" :key="spk.speaker_id" :value="spk.speaker_id">
      {{ spk.display_name }}（{{ spk.segment_count }}）
    </option>
    <option value="UNKNOWN">未知 / 无语音</option>
    <option value="LOW_CONF">低置信片段</option>
  </select>
</template>

<style scoped>
.speaker-filter {
  min-width: 180px;
}
</style>
