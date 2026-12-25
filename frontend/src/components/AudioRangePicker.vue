<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import type { TimelineBlock } from '../api/tasks'
import type { Segment } from '../types'

const props = defineProps<{
  focused: boolean
  originalUrl: string
  processedUrl?: string
  processedParts?: Segment[]
  lo: number
  hi: number
  busy: boolean
  blocks?: TimelineBlock[]
  selected?: number
  divider?: number
}>()
const emit = defineEmits<{
  select: [index: number]
  edge: [index: number]
  shift: [index: number, ms: number]
  add: [ms: number]
  ready: [value: boolean]
}>()
const start = computed(() => props.blocks?.[props.selected ?? 0]?.start_ms ?? props.lo)
const end = computed(() => props.blocks?.[props.selected ?? 0]?.end_ms ?? props.hi)
const audio = shallowRef<AudioBuffer>()
const original = ref(false)
const error = ref(false)
const lo = computed(() => props.focused ? start.value : props.lo)
const hi = computed(() => props.focused ? end.value : props.hi)
const span = computed(() => hi.value - lo.value)
const pos = (ms: number) => (ms - lo.value) / span.value * 100 + '%'
const right = computed(() => (hi.value - end.value) / span.value * 100 + '%')
function time(ms: number) {
  const cs = Math.round(ms / 10)
  return Math.floor(cs / 6000) + ':' + ((cs % 6000) / 100).toFixed(2).padStart(5, '0')
}
const cursor = ref(start.value)
const playing = ref(false)
const rate = ref(1)
const zoom = ref(1)
const track = ref<HTMLElement>()
const viewport = ref<HTMLElement>()
let ctx: AudioContext | undefined
let source: AudioBufferSourceNode | undefined
let animation = 0
let request: AbortController | undefined
let playbackEnd = props.hi
const cache = new Map<boolean, AudioBuffer>()

async function decode(url: string, signal: AbortSignal, checkBounds = false) {
  const res = await fetch(url, { signal })
  if (!res.ok) throw new Error()
  if (checkBounds && (Number(res.headers.get('X-Preview-Start')) !== props.lo
    || Number(res.headers.get('X-Preview-End')) !== props.hi)) throw new Error()
  const bytes = await res.arrayBuffer()
  signal.throwIfAborted()
  ctx ??= new AudioContext()
  return ctx.decodeAudioData(bytes)
}

async function processed(signal: AbortSignal) {
  const parts = props.processedParts
  if (!parts) return decode(props.processedUrl!, signal)
  const clips = await Promise.all(parts.map(part => decode(part.audio_url!, signal)))
  signal.throwIfAborted()
  // Anchor each saved clip independently so MP3 padding cannot shift later boundaries.
  const frame = (ms: number) => Math.round((ms - props.lo) * clips[0].sampleRate / 1000)
  const joined = ctx!.createBuffer(1, frame(props.hi), clips[0].sampleRate)
  parts.forEach((part, i) => {
    const offset = frame(part.start_ms)
    const samples = clips[i].getChannelData(0).subarray(0, frame(part.end_ms) - offset)
    joined.copyToChannel(samples, 0, offset)
  })
  return joined
}

async function load() {
  request?.abort()
  const { signal } = request = new AbortController()
  emit('ready', false)
  audio.value = undefined
  error.value = false
  const raw = original.value
  try {
    const decoded = cache.get(raw) ?? await (raw
      ? decode(props.originalUrl, signal, !!props.blocks)
      : processed(signal))
    if (signal.aborted) return
    cache.set(raw, decoded)
    audio.value = decoded
    emit('ready', true)
    await nextTick()
    if (!signal.aborted && viewport.value) reveal(cursor.value)
    return !signal.aborted
  } catch {
    if (signal.aborted) return
    error.value = true
    request?.abort()
  }
}
function switchAudio(useOriginal: boolean) {
  if (original.value === useOriginal || props.busy) return
  const resume = playing.value
  stop()
  original.value = useOriginal
  void load().then(loaded => {
    if (loaded && resume && !props.busy) void play(cursor.value, playbackEnd)
  })
}
onMounted(load)
onBeforeUnmount(() => {
  request?.abort()
  stop()
  void ctx?.close()
})

const bars = computed(() => {
  const buffer = audio.value
  if (!buffer) return ''
  const frame = (ms: number) => Math.round((ms - props.lo) * buffer.sampleRate / 1000)
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, c) =>
    buffer.getChannelData(c).subarray(frame(lo.value), frame(hi.value)))
  const count = 180 * zoom.value
  const peaks = Array.from({ length: count }, (_, x) => {
    const from = Math.floor(x * channels[0].length / count)
    const to = Math.floor((x + 1) * channels[0].length / count)
    let peak = 0
    for (const data of channels) {
      for (let i = from; i < to; i++) peak = Math.max(peak, Math.abs(data[i]))
    }
    return peak
  })
  const max = Math.max(0.001, ...peaks)
  return peaks.map((peak, i) => {
    const h = 0.3 + 40 * Math.sqrt(peak / max)
    return `M${i*4+2} ${48-h}v${2*h}`
  }).join('')
})

function stop() {
  cancelAnimationFrame(animation)
  if (source) {
    source.onended = null
    source.stop()
    source = undefined
  }
  playing.value = false
}
watch(() => props.busy, stop)
defineExpose({ stop, play, seek, cursor, toggle })

function reveal(ms: number) {
  const view = viewport.value!
  const x = (ms - lo.value) / span.value * view.scrollWidth
  if (x < view.scrollLeft || x > view.scrollLeft + view.clientWidth) view.scrollLeft = x - view.clientWidth / 2
}

async function play(a: number, b: number) {
  stop()
  if (!ctx || !audio.value || b <= a) return
  const context = ctx
  const node = source = context.createBufferSource()
  node.buffer = audio.value
  node.playbackRate.value = rate.value
  node.connect(context.destination)
  cursor.value = a
  playbackEnd = b
  playing.value = true
  await context.resume()
  if (source !== node) return
  const t = context.currentTime
  node.start(t, (a - props.lo) / 1000, (b - a) / 1000)
  node.onended = () => {
    if (node !== source) return
    cursor.value = b
    stop()
  }
  function tick() {
    cursor.value = Math.min(b, a + Math.round((context.currentTime - t) * 1000 * rate.value))
    reveal(cursor.value)
    animation = requestAnimationFrame(tick)
  }
  tick()
}

function toggle() {
  if (playing.value) stop()
  else void play(cursor.value >= hi.value ? lo.value : cursor.value, hi.value)
}

function seek(ms: number) {
  stop()
  cursor.value = Math.min(hi.value, Math.max(lo.value, Math.round(ms)))
  if (viewport.value) reveal(cursor.value)
}

function position(event: MouseEvent) {
  const rect = track.value!.getBoundingClientRect()
  return Math.round(lo.value + (event.clientX - rect.left) / rect.width * span.value)
}

let drag = -1
let offset = 0
function pointer(event: PointerEvent) {
  if (props.busy) return
  const el = track.value!
  const point = position(event)
  if (event.type === 'pointerdown') {
    const edge = (event.target as HTMLElement).closest('[data-edge]')
    drag = edge ? Number(edge.getAttribute('data-edge')) : -1
    el.setPointerCapture(event.pointerId)
    if (drag >= 0) {
      emit('edge', drag)
      offset = props.blocks![drag].end_ms - point
    } else {
      const i = props.blocks?.findIndex(b => b.end_ms > point)
      if (!props.focused && i !== undefined) emit('select', i < 0 ? props.blocks!.length - 1 : i)
    }
  }
  if (!el.hasPointerCapture(event.pointerId)) return
  if (drag < 0) seek(point)
  else {
    const blocks = props.blocks!
    const value = Math.max(blocks[drag].start_ms + 1, Math.min(blocks[drag+1].end_ms - 1, point + offset))
    seek(value)
    emit('shift', drag, value)
  }
}

function quiet() {
  const buffer = audio.value!
  const samples = buffer.getChannelData(0)
  const rate = buffer.sampleRate / 1000
  let best = cursor.value
  let min = Infinity
  for (let ms = Math.max(lo.value+15, cursor.value-300); ms <= Math.min(hi.value-15, cursor.value+300); ms++) {
    const from = Math.round((ms-props.lo-15)*rate)
    const to = Math.round((ms-props.lo+15)*rate)
    if (to > samples.length) break
    let energy = 0
    for (let i = from; i < to; i++) energy += samples[i] ** 2
    if (energy < min || (energy === min && Math.abs(ms-cursor.value) < Math.abs(best-cursor.value))) {
      min = energy
      best = ms
    }
  }
  seek(best)
}

watch([() => props.focused, lo, hi], () => {
  stop()
  zoom.value = 1
  if (cursor.value < lo.value || cursor.value >= hi.value) cursor.value = start.value
})
watch(zoom, async () => {
  await nextTick()
  if (viewport.value) reveal(cursor.value)
})
</script>

<template>
  <section class="picker" aria-label="音频波形">
    <div class="row spread">
      <div class="sources" role="group" aria-label="波形音源">
        <button :aria-pressed="!original" :disabled="busy" @click="switchAudio(false)">处理后</button>
        <button :aria-pressed="original" :disabled="busy" @click="switchAudio(true)">原音</button>
      </div>
      <span class="range">{{ time(start) }} – {{ time(end) }} · 共 {{ ((end-start)/1000).toFixed(2) }} 秒</span>
    </div>
    <div v-if="error" role="alert">{{ original ? '原音' : '处理后音频' }}加载失败。 <button @click="load">重新加载</button></div>
    <p v-else-if="!audio" class="muted">正在读取波形…</p>
    <template v-else>
      <p v-if="blocks && !focused" class="muted">拖动分割线调整边界，点击波形定位，双击添加分割线。选中分割线后可按 Delete 合并。</p>
      <div ref="viewport" class="viewport">
        <div ref="track" class="track" :style="{width: zoom * 100 + '%'}" @pointerdown="pointer" @pointermove="pointer"
             @dblclick="blocks && !focused && !busy && drag < 0 && emit('add', position($event))">
          <svg :viewBox="'0 0 ' + 720 * zoom + ' 96'" preserveAspectRatio="none">
            <path :d="bars" stroke="#9aa8bc" />
            <path :d="bars" stroke="#e97910" :style="{clipPath: 'inset(0 ' + right + ' 0 ' + pos(start) + ')'}" />
          </svg>
          <div class="selection" :style="{left: pos(start), right}"></div>
          <div class="needle" :style="{ left: 'clamp(0px, ' + pos(cursor) + ', 100% - 2px)' }"></div>
          <button v-for="(block, i) in focused ? [] : blocks?.slice(0,-1)" :key="i" :data-edge="i" class="grip"
                  :class="{ active: divider === i }" :disabled="busy" role="slider" :aria-label="'分割线 ' + (i+1)"
                  :aria-valuemin="block.start_ms+1" :aria-valuemax="blocks![i+1].end_ms-1"
                  :aria-valuenow="block.end_ms" :aria-valuetext="time(block.end_ms)"
                  :style="{left: pos(block.end_ms)}" @focus="divider !== i && emit('edge', i)"></button>
          <div class="ticks">
            <span v-for="i in 4*zoom+1" :key="i">{{ time(lo + span*(i-1)/(4*zoom)) }}</span>
          </div>
        </div>
      </div>
      <div class="row controls">
        <button class="primary" :disabled="busy" @click="toggle">
          <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
            <g v-if="playing">
              <rect x="3" y="2" width="3.5" height="12" rx="1" />
              <rect x="9.5" y="2" width="3.5" height="12" rx="1" />
            </g>
            <path v-else d="M3 2a1 1 0 0 1 1.5-.86l10 6a1 1 0 0 1 0 1.72l-10 6A1 1 0 0 1 3 14Z" />
          </svg>
          {{ playing ? '暂停' : '从指针播放' }}
        </button>
        <strong>{{ time(cursor) }}</strong>
        <select v-model.number="rate" :disabled="playing" aria-label="试听速度">
          <option v-for="r in [0.5, 0.75, 1, 1.25, 1.5]" :key="r" :value="r">{{ r }}×</option>
        </select>
        <button v-if="blocks" :disabled="busy" @click="quiet">定位附近停顿</button>
        <select v-model.number="zoom" aria-label="波形缩放">
          <option v-for="z in [1,2,4,8]" :key="z" :value="z">波形 {{ z }}×</option>
        </select>
      </div>
      <div class="row controls">
        <button v-if="blocks" :disabled="busy" @click="play(start, end)">试听选中块</button>
        <button v-if="!focused" :disabled="busy" @click="play(lo, hi)">{{ blocks ? '听完整上下文' : '听完整片段' }}</button>
      </div>
    </template>
  </section>
</template>

<style scoped>
.picker { padding: 14px; border: 1px solid #dce4ef; border-radius: 10px; margin: 14px 0; font-variant-numeric: tabular-nums; }
.row { flex-wrap: wrap; gap: 8px; }
.sources { display: flex; gap: 2px; background: #eef2fa; padding: 3px; border-radius: 8px; }
.sources button { border: 0; background: transparent; }
.sources button[aria-pressed=true] { background: var(--primary); color: white; }
.range { color: #a54809; background: #fff4e6; padding: 5px 10px; border-radius: 6px; }
.viewport { overflow-x: auto; }
.track { height: 126px; position: relative; overflow: clip; touch-action: none; cursor: crosshair; user-select: none; }
.track svg, .selection, .needle { position: absolute; top: 0; height: 96px; pointer-events: none; }
.track svg { width: 100%; stroke-width: 1.9; stroke-linecap: round; }
.controls .primary { display: inline-flex; align-items: center; gap: 6px; }
.selection { border: 2px solid #f68a21; border-radius: 6px; background: #ff980016; }
.needle { border-left: 2px solid #274bd7; }
.needle::before { content: ''; display:block; margin-left:-6px; border:5px solid transparent; border-top:8px solid #274bd7; }
.grip { position: absolute; top: 0; height: 96px; width: 16px; padding: 0; transform: translateX(-50%); border: none; cursor: ew-resize; background: transparent; color: #374151; touch-action: none; }
.grip::before { content: ''; display: block; margin: auto; width: 2px; height: 100%; background: currentColor; }
.grip::after { content: ''; position: absolute; top: 0; left: 1px; width: 14px; height: 23px; border-radius: 5px; background: currentColor; }
.grip.active, .grip:hover:not(:disabled) { color: #dc2626; z-index: 1; }
.ticks { border-top:1px solid var(--border); padding-top:3px; font-variant-numeric:tabular-nums; }
.ticks { position: absolute; bottom: 3px; width: 100%; display: flex; justify-content: space-between; font-size: 12px; color: #66758d; }
.controls { margin-top: 10px; }
.controls strong { color: #274bd7; }
.warning { color: #92400e; }
[role=alert] { color: var(--danger); }
</style>
