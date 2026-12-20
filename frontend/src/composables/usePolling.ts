// Polling composable with consecutive-failure handling (docs/design/03 §5, §7).
import { onBeforeUnmount, ref, type Ref } from 'vue'

export interface PollingState {
  paused: Ref<boolean>
  consecutiveErrors: Ref<number>
  lastError: Ref<string | null>
  start: () => void
  stop: () => void
}

export function usePolling(
  fn: () => Promise<boolean>,
  intervalMs: number,
): PollingState {
  const paused = ref(false)
  const consecutiveErrors = ref(0)
  const lastError = ref<string | null>(null)
  let timer: number | null = null
  let stopped = true

  const schedule = () => {
    if (stopped) return
    timer = window.setTimeout(tick, intervalMs)
  }

  const tick = async () => {
    timer = null
    if (stopped) return
    try {
      const shouldContinue = await fn()
      consecutiveErrors.value = 0
      lastError.value = null
      paused.value = false
      if (shouldContinue) schedule()
    } catch (err) {
      consecutiveErrors.value += 1
      lastError.value = err instanceof Error ? err.message : String(err)
      if (consecutiveErrors.value >= 3) {
        paused.value = true
        return
      }
      schedule()
    }
  }

  const start = () => {
    if (!stopped) return
    stopped = false
    paused.value = false
    consecutiveErrors.value = 0
    void tick()
  }

  const stop = () => {
    stopped = true
    if (timer !== null) {
      window.clearTimeout(timer)
      timer = null
    }
  }

  onBeforeUnmount(stop)

  return { paused, consecutiveErrors, lastError, start, stop }
}
