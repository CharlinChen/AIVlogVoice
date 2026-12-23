<script setup lang="ts">
import { ref } from 'vue'
import { errorMessage } from '../api/client'
import { cancelTask } from '../api/tasks'

const props = defineProps<{ taskId: string }>()
const emit = defineEmits<{ cancelled: []; error: [message: string] }>()
const stopping = ref(false)

async function stop() {
  if (stopping.value || !window.confirm('确定强行结束这个任务？原文件会保留，可在任务列表重试。')) return
  stopping.value = true
  try {
    await cancelTask(props.taskId)
    emit('cancelled')
  } catch (err) {
    emit('error', errorMessage(err))
  } finally {
    stopping.value = false
  }
}
</script>

<template>
  <button type="button" class="danger" :disabled="stopping" @click="stop">
    {{ stopping ? '正在结束…' : '强行结束' }}
  </button>
</template>
