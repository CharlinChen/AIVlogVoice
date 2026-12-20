// Unified fetch wrapper for the /api backend.

import type { ApiErrorBody } from '../types'

export class ApiError extends Error {
  status: number
  code: string
  detail?: unknown

  constructor(status: number, body: ApiErrorBody) {
    super(body.message || `HTTP ${status}`)
    this.status = status
    this.code = body.code || 'error'
    this.detail = body.detail
  }
}

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, {
      ...init,
      headers: {
        ...(init?.body && !(init.body instanceof FormData) ? { 'Content-Type': 'application/json' } : {}),
        ...(init?.headers || {}),
      },
    })
  } catch (err) {
    throw new ApiError(0, { code: 'network_error', message: '网络连接失败' })
  }
  if (res.status === 204) {
    return undefined as T
  }
  const text = await res.text()
  let data: unknown = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = null
  }
  if (!res.ok) {
    const err = (data as { error?: ApiErrorBody } | null)?.error
    if (err && typeof err === 'object') {
      throw new ApiError(res.status, err)
    }
    throw new ApiError(res.status, { code: 'http_error', message: text || `HTTP ${res.status}` })
  }
  return data as T
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message
  if (err instanceof Error) return err.message
  return String(err)
}
