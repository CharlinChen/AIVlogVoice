// Global single-audio-element player (docs/design/03 §3.6).
import { ref } from 'vue'

const audioEl = new Audio()
audioEl.preload = 'auto'

const playingSegmentId = ref<string | null>(null)
const playError = ref<string | null>(null)

audioEl.addEventListener('ended', () => {
  playingSegmentId.value = null
})
audioEl.addEventListener('error', () => {
  if (playingSegmentId.value) {
    playError.value = '音频文件缺失或无法播放'
  }
  playingSegmentId.value = null
})

export function useAudioPlayer() {
  const pause = () => {
    audioEl.pause()
    playingSegmentId.value = null
  }

  const play = async (segmentId: string, url: string) => {
    playError.value = null
    audioEl.pause()
    audioEl.src = url
    playingSegmentId.value = segmentId
    try {
      await audioEl.play()
    } catch {
      playError.value = '音频文件缺失或无法播放'
      playingSegmentId.value = null
    }
  }

  const toggle = async (segmentId: string, url: string) => {
    if (playingSegmentId.value === segmentId) {
      pause()
    } else {
      await play(segmentId, url)
    }
  }

  return { playingSegmentId, playError, play, pause, toggle }
}
