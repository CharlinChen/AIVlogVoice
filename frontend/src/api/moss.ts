import { apiFetch } from './client'
import type { MossStatus } from '../types'

export function getMossStatus(): Promise<MossStatus> {
  return apiFetch('/api/moss/status')
}

export function stopMossService(): Promise<{ state: string; base_url?: string }> {
  return apiFetch('/api/moss/stop', { method: 'POST' })
}
