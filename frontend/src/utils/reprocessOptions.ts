import type { PublicConfig, SegmentReprocessOptions } from '../types'

export function reprocessFormOptions(config: PublicConfig, options?: SegmentReprocessOptions): SegmentReprocessOptions {
  const defaults = config.segment_enhancement?.defaults
  return {
    pre_enhance: options?.pre_enhance ?? options?.enhance ?? true,
    pre_sr: options?.pre_sr ?? false,
    pre_loudness: options?.pre_loudness ?? false,
    post_enhance: options?.post_enhance ?? true,
    post_sr: options?.post_sr ?? false,
    post_loudness: options?.post_loudness ?? true,
    asr_engine: options?.asr_engine ?? 'funasr',
    enhancement: defaults && {
      ...defaults,
      model: options?.enhance_model ?? defaults.model,
      ...options?.enhancement,
    },
  }
}

export function reprocessPayload(options: SegmentReprocessOptions): SegmentReprocessOptions {
  const { enhancement, ...steps } = options
  if (steps.asr_engine === 'skip') {
    steps.pre_enhance = steps.pre_sr = steps.pre_loudness = false
  }
  return {
    ...steps,
    post_enhance: steps.pre_enhance || steps.post_enhance,
    post_sr: steps.pre_sr || steps.post_sr,
    post_loudness: steps.pre_loudness || steps.post_loudness,
    enhancement: (steps.pre_enhance || steps.post_enhance) ? enhancement : undefined,
  }
}
