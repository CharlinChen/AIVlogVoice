<script setup lang="ts">
import { computed, useId } from 'vue'
import type { PublicConfig, SegmentReprocessOptions } from '../types'

defineProps<{ config: PublicConfig | null; disabled: boolean; postOnly?: boolean; allowSkip?: boolean }>()
const model = defineModel<SegmentReprocessOptions>({ required: true })
const skip = computed(() => model.value.asr_engine === 'skip')
const id = useId()
const effects = [
  { key: 'enhance', name: '降噪 + 人声增强' },
  { key: 'sr', name: '超分辨率' },
  { key: 'loudness', name: '响度归一化' },
] as const
</script>

<template>
  <div v-if="!postOnly" class="row wrap">
    <label :for="`${id}-asr-engine`">ASR 方案</label>
    <select :id="`${id}-asr-engine`" v-model="model.asr_engine" :disabled="disabled">
      <option value="funasr">VAD+ASR（FunASR）</option>
      <option value="moss" :disabled="config?.moss?.available === false">MOSS（MOSS-Transcribe-Diarize）</option>
      <option v-if="allowSkip" value="skip">跳过（仅后处理）</option>
    </select>
    <span v-if="!skip && config?.moss?.available === false" class="muted small">{{ config.moss.unavailable_reason }}</span>
  </div>
  <fieldset v-if="!postOnly && !skip" :disabled="disabled">
    <legend>预处理（识别前）</legend>
    <div class="row wrap">
      <label v-for="{ key, name } in effects" :key="key">
        <input v-model="model[`pre_${key}`]" type="checkbox" /> {{ name }}
      </label>
    </div>
  </fieldset>
  <fieldset :disabled="disabled">
    <legend>后处理（生成音频）</legend>
    <div class="row wrap">
      <label v-for="{ key, name } in effects" :key="key" :title="!skip && model[`pre_${key}`] ? '已在预处理完成' : undefined">
        <input type="checkbox" :checked="(!skip && model[`pre_${key}`]) || model[`post_${key}`]" :disabled="!skip && model[`pre_${key}`]"
               @change="model[`post_${key}`] = ($event.target as HTMLInputElement).checked" /> {{ name }}
      </label>
    </div>
  </fieldset>
  <template v-if="model.enhancement && config?.segment_enhancement && ((!skip && model.pre_enhance) || model.post_enhance)">
    <div class="row wrap">
      <label :for="`${id}-enhancement-model`">降噪模型</label>
      <select :disabled="disabled" :id="`${id}-enhancement-model`" v-model="model.enhancement.model">
        <option v-for="model in config.segment_enhancement.models" :key="model" :value="model">
          {{ model }}
        </option>
      </select>
    </div>
    <details class="enhancement-details" :open="!allowSkip">
      <summary>高级降噪设置</summary>
      <fieldset :disabled="disabled" aria-label="高级降噪设置">
        <div class="enhancement-grid">
          <div>
            <label :for="`${id}-enhancement-chunk-ms`">分块长度（ms）</label>
            <input :id="`${id}-enhancement-chunk-ms`" v-model.number="model.enhancement.chunk_ms" type="number"
                   min="1000" max="60000" step="1" />
          </div>
          <div>
            <label :for="`${id}-enhancement-overlap-ms`">相邻块重叠（ms）</label>
            <input :id="`${id}-enhancement-overlap-ms`" v-model.number="model.enhancement.overlap_ms" type="number"
                   min="0" :max="Math.floor(model.enhancement.chunk_ms / 2)" step="1" />
          </div>
          <div>
            <label :for="`${id}-enhancement-gain`">降噪前最大增益（dB）</label>
            <input :id="`${id}-enhancement-gain`" v-model.number="model.enhancement.max_gain_db" type="number"
                   min="0" max="24" step="0.1" />
          </div>
          <div>
            <label :for="`${id}-enhancement-peak`">放大目标峰值（dBFS）</label>
            <input :id="`${id}-enhancement-peak`" v-model.number="model.enhancement.peak_dbfs" type="number"
                   min="-60" max="0" step="0.1" :disabled="!model.enhancement.max_gain_db" />
          </div>
        </div>
        <p class="muted small enhancement-hint">最大增益为 0 时跳过降噪前放大。</p>
      </fieldset>
    </details>
  </template>
</template>

<style scoped>
.wrap { flex-wrap: wrap; }
.small { font-size: 12px; }
fieldset {
  border: 1px solid var(--border);
  border-radius: 6px;
  margin: 0;
  padding: 8px 12px;
}
fieldset label {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.enhancement-details summary {
  cursor: pointer;
}
.enhancement-details fieldset {
  margin-top: 8px;
  min-width: 0;
}
.enhancement-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(185px, 100%), 1fr));
  gap: 12px;
}
.wrap select { max-width: 100%; }
.enhancement-grid input {
  display: block;
  margin-top: 4px;
  min-width: 0;
  width: 100%;
}
.enhancement-hint {
  margin: 8px 0 0;
}
</style>
