import type { Model, Objective, Policy } from './research'

export const apiBase = import.meta.env.VITE_API_BASE_URL?.trim().replace(/\/+$/, '') ?? ''
export type InferenceMode = 'deterministic' | 'mc'
export interface ModelAvailability {
  id: Model
  mode: InferenceMode
  label: string
  available: boolean
  thresholds: Partial<Record<Objective, number>>
  reason: string | null
}
export interface Prediction {
  model: ModelAvailability['id']
  mode: InferenceMode
  objective: Objective
  predicted_class: 'Tumor' | 'Normal'
  tumor_probability: number
  mean_tumor_probability: number | null
  normal_probability: number
  predictive_entropy: number
  predictive_std: number | null
  mutual_information: number | null
  mc_passes: number | null
  threshold: number
  threshold_distance: number
  device: 'cpu' | 'cuda'
  inference_ms?: number
}
export interface ComparisonResult {
  objective: Objective
  results: {
    model: Model
    label: string
    mode: InferenceMode
    prediction: Prediction | null
    error: string | null
  }[]
}
export interface BatchRow extends Prediction {
  filename: string
  uncertainty_rank: number
  referred: boolean
  review_priority: number | null
}
export interface BatchResult {
  predictions: BatchRow[]
  inference_ms: number
  review: { target_budget_pct: number; target_slots: number; policy: Policy; referred_count: number; coverage: number; random_seed: number | null }
}

export async function request<T>(endpoint: string, options?: RequestInit): Promise<T> {
  if (!apiBase) throw new Error('Set VITE_API_BASE_URL to connect the inference service.')
  const limit = AbortSignal.timeout(options?.method === 'POST' ? 120_000 : 7_000)
  const signal = options?.signal ? AbortSignal.any([limit, options.signal]) : limit
  let response: Response
  try {
    response = await fetch(apiBase + endpoint, { ...options, signal })
  } catch (error) {
    if (options?.signal?.aborted) throw error
    if (limit.aborted) throw new Error('The inference service did not respond within the time limit.')
    throw new Error('The inference service is unreachable. Check the API URL and backend status.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok || data == null) {
    const detail = data?.detail
    const validation = Array.isArray(detail) ? detail.map(item => item.msg).join('. ') : null
    throw new Error(typeof detail === 'string' ? detail : validation || `Unexpected inference response (HTTP ${response.status}).`)
  }
  return data as T
}
