<script setup lang="ts">
defineProps<{
  percent: number
  status?: string
  label?: string
}>()
</script>

<template>
  <div class="progress">
    <div class="progress-track">
      <div
        class="progress-fill"
        :class="status === 'done' ? 'done' : status === 'failed' ? 'failed' : ''"
        :style="{ width: Math.max(0, Math.min(100, percent)) + '%' }"
      />
    </div>
    <div v-if="label" class="progress-label muted">{{ label }}</div>
  </div>
</template>

<style scoped>
.progress-label {
  font-size: 12px;
  margin-top: 4px;
}
</style>
