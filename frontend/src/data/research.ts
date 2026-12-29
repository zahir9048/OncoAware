import sourceData from './research.json'

export type Hospital = 1 | 2
export type Model = 'original' | 'stain' | 'dropout' | 'dropout_off'
export type Objective = 'balanced_accuracy' | 'sensitivity_focused'
export type Policy = 'none' | 'general' | 'uncertain_normal' | 'random_normal' | 'hybrid'
export type Budget = 0 | 5 | 10 | 20
export interface Selection { hospital: Hospital; model: Model; objective: Objective; budget: Budget; policy: Policy }
export interface ResearchRow extends Selection {
  reviewed: number
  fn?: number
  fp?: number
  tn?: number
  tp?: number
  sensitivity?: number
  specificity?: number
  balancedAccuracy?: number
  yield?: number
  source: string
}
export interface Discrimination { hospital: Hospital; model: Model; auroc?: number; ap?: number; source: string }
export interface Curve { hospital: Hospital; model: Model; roc: [number, number][]; pr: [number, number][] }
export interface TrainingRun { model: Model; epochs: { epoch: number; loss: number; balancedAccuracy: number }[] }
interface ResearchOverrides {
  rows?: ResearchRow[]
  discrimination?: Discrimination[]
  curves?: Curve[]
  training?: TrainingRun[]
  thresholds?: Partial<Record<Model, Partial<Record<Objective, number>>>>
}

const overrideImport = import.meta.glob<{ default: ResearchOverrides }>('./imported.json', { eager: true })
const imported = Object.values(overrideImport)[0]?.default
const reported = sourceData.rows as ResearchRow[]
const rowKey = (row: Selection) => [row.hospital, row.model, row.objective, row.budget, row.policy].join(':')
const scoreKey = (row: Discrimination) => [row.hospital, row.model].join(':')
export const rows = [...new Map([...reported, ...imported?.rows ?? []].map(row => [rowKey(row), row])).values()]
export const discrimination = [...new Map([...(sourceData.discrimination as Discrimination[]),
  ...imported?.discrimination ?? []].map(row => [scoreKey(row), row])).values()]
export const curves = imported?.curves ?? []
export const training = imported?.training ?? []
export const research = sourceData
export const thresholds: Partial<Record<Model, Partial<Record<Objective, number>>>> = {
  ...sourceData.thresholds, ...imported?.thresholds,
}
export const models: Record<Model, string> = {
  original: 'Original ResNet-18', stain: 'Stain-augmented ResNet-18',
  dropout: 'Fine-tuned MC dropout', dropout_off: 'Fine-tuned · dropout off',
}
export const objectives: Record<Objective, string> = {
  balanced_accuracy: 'Balanced accuracy', sensitivity_focused: 'Sensitivity-focused',
}
export const policies: Record<Policy, string> = {
  none: 'No referral', general: 'General uncertainty', uncertain_normal: 'Uncertain-normal',
  random_normal: 'Random predicted-normal', hybrid: '70/30 hybrid · exploratory',
}
export const budgets: Budget[] = [0, 5, 10, 20]
export const getRow = (selection: Selection) => rows.find(row => rowKey(row) === rowKey(selection))
export const standalone = (selection: Selection) => getRow({ ...selection, budget: 0, policy: 'none' })
export const patchCount = (hospital: Hospital) => hospital === 1 ? 34904 : 85054
export const ratio = (numerator: number, denominator: number) => denominator > 0 ? numerator / denominator : undefined
export const percent = (value?: number, precision = 2) => value == null ? '—' : `${(value * 100).toFixed(precision)}%`
export const count = (value?: number) => value == null ? '—' : value.toLocaleString('en-US', { maximumFractionDigits: 1 })
export const score = (value?: number, precision = 5) => value == null ? '—' : value.toFixed(precision)
export const fixedReduction = (row?: ResearchRow, base?: ResearchRow) =>
  row?.fn != null && base?.fn != null ? ratio(base.fn - row.fn, base.fn) : undefined

export function classificationMetrics(row: ResearchRow) {
  const { tp, tn, fp, fn } = row
  let accuracy: number | undefined
  let precision: number | undefined
  let f1: number | undefined
  let sensitivity = row.sensitivity
  let specificity = row.specificity
  if (tp != null && tn != null && fp != null && fn != null && row.policy !== 'random_normal') {
    accuracy = ratio(tp + tn, tp + tn + fp + fn)
    precision = ratio(tp, tp + fp)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    sensitivity ??= ratio(tp, tp + fn)
    specificity ??= ratio(tn, tn + fp)
  }
  return {
    accuracy, precision, f1, sensitivity, specificity,
    balancedAccuracy: row.balancedAccuracy ?? (sensitivity != null && specificity != null ? (sensitivity + specificity) / 2 : undefined),
    fpr: specificity == null ? undefined : 1 - specificity,
    fnr: sensitivity == null ? undefined : 1 - sensitivity,
  }
}
