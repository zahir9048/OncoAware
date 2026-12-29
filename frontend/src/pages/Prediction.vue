<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { AlertCircle, Beaker, Check, Columns3, Cpu, FileImage, ImagePlus, Info, Layers, LoaderCircle, Microscope, RotateCcw, ScanLine, Upload, X } from 'lucide-vue-next'
import Chart from '../components/Chart.vue'
import PredictionComparison from '../components/PredictionComparison.vue'
import { apiBase, request, type ModelAvailability, type Prediction, type BatchResult, type ComparisonResult } from '../data/api'
import { budgets, models, objectives, percent, policies, score, type Budget, type Objective, type Policy } from '../data/research'

const samples = [
  { file: 'patch-275147.png', name: 'Normal sample', id: 275147 },
  { file: 'patch-47170.png', name: 'Tumor sample', id: 47170 },
]
const samplePath = (name: string) => import.meta.env.BASE_URL + 'samples/' + name
const descriptions: Record<ModelAvailability['id'], string> = {
  stain: 'Released checkpoint · stain augmentation',
  original: 'Original deterministic classifier',
  dropout_off: 'Fine-tuned classifier with dropout disabled',
  dropout: '30 stochastic passes through the classifier head',
}
const defaultModels: ModelAvailability[] = (['stain', 'original', 'dropout_off', 'dropout'] as const)
  .map(id => ({
    id, label: models[id], mode: id === 'dropout' ? 'mc' : 'deterministic',
    available: false, thresholds: {}, reason: null,
  }))
const availability = ref(defaultModels)
const modelId = ref<ModelAvailability['id']>('stain')
const objective = ref<Objective>('sensitivity_focused')
const mode = ref<'single' | 'batch' | 'compare'>('single')
const files = ref<{ file: File; url: string }[]>([])
const fileInput = ref<HTMLInputElement>()
const budget = ref<Budget>(10)
const policy = ref<Exclude<Policy, 'none'>>('uncertain_normal')
const error = ref('')
const statusError = ref('')
const checking = ref(true)
const busy = ref(false)
const sampleLoading = ref(false)
const dragging = ref(false)
const prediction = ref<Prediction>()
const batch = ref<BatchResult>()
const comparison = ref<ComparisonResult>()
let action: AbortController | undefined
let lookup: AbortController | undefined
const model = computed(() => availability.value.find(item => item.id === modelId.value))
const threshold = computed(() => model.value?.thresholds[objective.value])
const valid = computed(() => (mode.value === 'compare' ? availability.value.some(item => item.available) : model.value?.available)
  && files.value.length >= (mode.value === 'batch' ? 2 : 1))
const ordered = computed(() => [...batch.value?.predictions ?? []].sort((a, b) =>
  (a.review_priority ?? Number.MAX_SAFE_INTEGER) - (b.review_priority ?? Number.MAX_SAFE_INTEGER)
  || a.uncertainty_rank - b.uncertainty_rank))
const probabilityChart = computed(() => ({
  grid: { top: 6, right: 55, bottom: 20, left: 55 },
  tooltip: { trigger: 'axis', valueFormatter: (value: number) => percent(value) },
  xAxis: { type: 'value', min: 0, max: 1, axisLabel: { formatter: (value: number) => percent(value, 0) }, splitLine: { lineStyle: { color: '#eaf0f4' } } },
  yAxis: { type: 'category', inverse: true, data: ['Tumor', 'Normal'], axisLine: { show: false }, axisTick: { show: false } },
  series: [{ type: 'bar', barWidth: 16,
    label: { show: true, position: 'right', formatter: ({ value }: { value: number }) => percent(value) },
    data: [
      { value: prediction.value?.tumor_probability, itemStyle: { color: '#ac4f78', borderRadius: [0, 4, 4, 0] } },
      { value: prediction.value?.normal_probability, itemStyle: { color: '#008777', borderRadius: [0, 4, 4, 0] } },
    ] }],
}))

async function check() {
  lookup?.abort()
  const controller = new AbortController()
  lookup = controller
  checking.value = true
  statusError.value = ''
  try {
    const response = await request<{ models: ModelAvailability[] }>('/models', { signal: controller.signal })
    if (controller.signal.aborted) return
    availability.value = response.models
    if (!model.value?.available) modelId.value = response.models.find(item => item.available)?.id ?? modelId.value
  } catch (reason) {
    if (controller.signal.aborted) return
    availability.value = defaultModels
    statusError.value = reason instanceof Error ? reason.message : 'Unable to check inference service.'
  } finally {
    if (!controller.signal.aborted) checking.value = false
  }
}

function clearResult() {
  action?.abort()
  busy.value = false
  sampleLoading.value = false
  prediction.value = undefined
  batch.value = undefined
  comparison.value = undefined
  error.value = ''
}
function clearFiles() {
  clearResult()
  for (const entry of files.value) URL.revokeObjectURL(entry.url)
  files.value = []
  if (fileInput.value) fileInput.value.value = ''
}
function selectFiles(items: File[]) {
  if (!items.length) return
  clearResult()
  if (mode.value !== 'batch' && items.length !== 1) {
    error.value = 'This mode accepts one patch. Switch to batch review for multiple patches.'
    return
  }
  if (items.length + (mode.value === 'batch' ? files.value.length : 0) > 32) {
    error.value = 'A batch can contain at most 32 patches.'
    return
  }
  if (items.some(file => !file.size || file.size > 1024 * 1024 || !/\.(png|jpe?g|webp)$/i.test(file.name))) {
    error.value = 'Choose PNG, JPEG, or WebP patches up to 1 MiB each.'
    return
  }
  if (mode.value !== 'batch') clearFiles()
  files.value.push(...items.map(file => ({ file, url: URL.createObjectURL(file) })))
}
function remove(index: number) {
  clearResult()
  const [entry] = files.value.splice(index, 1)
  if (entry) URL.revokeObjectURL(entry.url)
}
function onDrop(event: DragEvent) {
  dragging.value = false
  if (!busy.value && event.dataTransfer) selectFiles(Array.from(event.dataTransfer.files))
}
async function selectSample(sample: (typeof samples)[number]) {
  clearResult()
  const controller = new AbortController()
  action = controller
  sampleLoading.value = true
  try {
    const response = await fetch(samplePath(sample.file), { signal: controller.signal })
    if (!response.ok) throw new Error('Benchmark sample unavailable.')
    const blob = await response.blob()
    if (!controller.signal.aborted) selectFiles([new File([blob], sample.file, { type: blob.type })])
  } catch (reason) {
    if (!controller.signal.aborted) error.value = reason instanceof Error ? reason.message : 'Benchmark sample unavailable.'
  } finally {
    if (!controller.signal.aborted) sampleLoading.value = false
  }
}
async function analyze() {
  if (!valid.value || busy.value) return
  clearResult()
  const controller = new AbortController()
  action = controller
  busy.value = true
  const payload = new FormData()
  payload.set('model', modelId.value)
  payload.set('objective', objective.value)
  const isBatch = mode.value === 'batch'
  const isComparison = mode.value === 'compare'
  if (isBatch) {
    files.value.forEach(entry => payload.append('files', entry.file))
    payload.set('budget', String(budget.value))
    payload.set('policy', policy.value)
  } else {
    payload.set('file', files.value[0].file)
  }
  try {
    const options = { method: 'POST', body: payload, signal: controller.signal }
    if (isBatch) batch.value = await request<BatchResult>('/predict/batch', options)
    else if (isComparison) comparison.value = await request<ComparisonResult>('/predict/compare', options)
    else prediction.value = await request<Prediction>('/predict', options)
  } catch (reason) {
    if (!controller.signal.aborted) error.value = reason instanceof Error ? reason.message : 'Unable to analyze the upload.'
  } finally {
    if (!controller.signal.aborted) busy.value = false
  }
}
watch(mode, (next, previous) => {
  if (next === 'batch' || previous === 'batch') clearFiles()
  else clearResult()
})
watch([modelId, objective, budget, policy], clearResult)
onMounted(check)
onUnmounted(() => { lookup?.abort(); clearFiles() })
</script>

<template>
  <div class="page-heading"><div><h1>Live Prediction</h1><p>Analyze a 96 × 96 histopathology patch, compare model outputs, or build a batch review queue.</p></div>
    <span class="badge" :class="statusError ? 'warning' : checking ? 'neutral' : 'teal'" role="status"><span class="status-dot"></span>{{ checking ? 'Checking service' : statusError ? 'Inference offline' : 'Inference connected' }}</span>
  </div>
  <div v-if="statusError" class="callout warning">
    <AlertCircle :size="19" /><div><strong>Live inference is unavailable</strong><p>{{ statusError }}</p></div>
    <button class="button secondary small" type="button" @click="check">{{ apiBase ? 'Retry connection' : 'Check again' }}</button>
  </div>
  <div class="two-column prediction-layout" :class="{ 'is-comparison': mode === 'compare' }">
    <section class="panel">
      <div class="panel-heading"><div><h2>Prepare input</h2><p>Use benchmark histopathology patches.</p></div><span class="metric-icon"><Microscope :size="19" /></span></div>
      <div class="segmented prediction-modes" aria-label="Input mode">
        <button type="button" :aria-pressed="mode === 'single'" @click="mode = 'single'"><ScanLine :size="17" /> Single patch</button>
        <button type="button" :aria-pressed="mode === 'batch'" @click="mode = 'batch'"><Layers :size="17" /> Batch review</button>
        <button type="button" :aria-pressed="mode === 'compare'" @click="mode = 'compare'"><Columns3 :size="17" /> Compare models</button>
      </div>
      <input ref="fileInput" type="file" class="sr-only" tabindex="-1" accept=".jpg,.jpeg,.png,.webp" :multiple="mode === 'batch'" aria-label="Select patch images" @change="selectFiles(Array.from(($event.target as HTMLInputElement).files ?? [])); ($event.target as HTMLInputElement).value = ''">
      <button type="button" class="drop-zone" :class="{ dragging }" :disabled="busy" @click="fileInput?.click()" @dragover.prevent="dragging = true" @dragleave="dragging = false" @drop.prevent="onDrop">
        <Upload :size="25" /><strong>{{ mode === 'batch' ? 'Drop images or browse' : 'Drop an image or browse' }}</strong>
        <small>PNG, JPEG, WebP · 96 × 96 px · 1 MiB each</small>
      </button>
      <div v-if="files.length" class="preview-list" :class="{ single: mode !== 'batch' }">
        <div v-for="(entry, index) in files" :key="entry.url" class="file-preview"><img :src="entry.url" :alt="`Preview of ${entry.file.name}`"><span :title="entry.file.name">{{ entry.file.name }}</span>
          <button class="icon-button" type="button" :aria-label="`Remove ${entry.file.name}`" @click="remove(index)"><X :size="17" /></button>
        </div>
      </div>
      <p v-if="mode === 'batch'" class="fineprint mt-2">{{ files.length }} of 32 patches selected · minimum 2</p>
      <div class="sample-options">
        <h3>Try a benchmark patch</h3>
        <div><button v-for="sample in samples" :key="sample.file" type="button" class="sample-button" :disabled="busy || sampleLoading" @click="selectSample(sample)">
          <img :src="samplePath(sample.file)" alt=""><span>{{ sample.name }}<small>WILDS · {{ sample.id }}</small></span><ImagePlus :size="16" />
        </button></div>
      </div>
      <div class="prediction-fields">
        <label v-if="mode !== 'compare'">Classifier
          <select v-model="modelId">
            <option v-for="item in availability" :key="item.id" :value="item.id" :disabled="!item.available">{{ item.label }}{{ item.available ? '' : checking ? ' · Checking' : ' · Unavailable' }}</option>
          </select>
        </label>
        <label>Threshold objective
          <select v-model="objective"><option v-for="(label, key) in objectives" :key="key" :value="key">{{ label }}</option></select>
        </label>
        <label v-if="mode === 'batch'">Referral budget
          <select v-model.number="budget"><option v-for="value in budgets" :key="value" :value="value">{{ value }}%</option></select>
        </label>
        <label v-if="mode === 'batch'">Referral policy
          <select v-model="policy" :disabled="budget === 0"><option v-for="value in (['uncertain_normal', 'general', 'random_normal', 'hybrid'] as const)" :key="value" :value="value">{{ policies[value] }}</option></select>
        </label>
      </div>
      <p v-if="mode !== 'compare' && threshold !== undefined" class="fineprint mt-2">Frozen cutoff <strong>{{ threshold }}</strong></p>
      <p v-if="mode === 'compare'" class="fineprint mt-2">Each mode uses its own frozen cutoff for the selected objective.</p>
      <p v-if="mode === 'batch'" class="fineprint mt-3">Review slots are rounded down. Ranking applies across this batch, and a small batch can have zero slots.</p>
      <details class="model-details"><summary>Checkpoint availability</summary>
        <ul><li v-for="item in availability" :key="item.id"><span>{{ item.label }}<small>{{ item.reason ?? descriptions[item.id] }}</small></span><span class="badge" :class="item.available ? 'teal' : 'neutral'">{{ item.available ? 'Available' : checking ? 'Checking' : 'Unavailable' }}</span></li></ul>
      </details>
      <p v-if="error" class="callout warning" role="alert"><AlertCircle :size="18" /> {{ error }}</p>
      <div class="form-actions"><button type="button" class="button primary" :disabled="!valid || busy || sampleLoading" @click="analyze">
        <LoaderCircle v-if="busy" class="animate-spin" :size="17" /><Beaker v-else :size="17" /> {{ busy ? 'Analyzing…' : mode === 'compare' ? 'Run comparison' : mode === 'batch' ? 'Analyze batch' : 'Analyze patch' }}
      </button><button type="button" class="button secondary" :disabled="!files.length && !error" @click="clearFiles"><RotateCcw :size="16" /> Reset</button></div>
    </section>

    <section class="panel result-panel" aria-live="polite">
      <div class="panel-heading"><div><h2>{{ mode === 'compare' ? 'Model comparison' : mode === 'batch' ? 'Batch review results' : 'Prediction result' }}</h2><p>{{ mode === 'compare' ? 'One patch across all classifiers and inference modes' : mode === 'batch' ? 'Predictions ranked for simulated review' : 'Model scores and decision boundary' }}</p></div></div>
      <div v-if="busy" class="empty-state result-empty" role="status"><LoaderCircle :size="30" class="animate-spin" /><strong>Running inference</strong><p>The first request also loads and verifies the checkpoint.</p></div>
      <PredictionComparison v-else-if="comparison" :comparison="comparison" />
      <template v-else-if="prediction">
        <div class="prediction-outcome" :class="prediction.predicted_class.toLowerCase()">
          <div><small>Predicted class</small><strong>{{ prediction.predicted_class }}</strong></div>
          <span class="badge" :class="prediction.predicted_class === 'Tumor' ? 'rose' : 'teal'"><Check :size="15" /> Patch analyzed</span>
        </div>
        <Chart :option="probabilityChart" :label="`Tumor score ${percent(prediction.tumor_probability)}; normal score ${percent(prediction.normal_probability)}`" :height="118" />
        <h3>Decision boundary</h3>
        <div class="boundary" role="img" :aria-label="`Tumor score ${percent(prediction.tumor_probability)} and cutoff ${percent(prediction.threshold)}`"
          :style="{ '--cutoff': percent(prediction.threshold, 5), '--probability': percent(prediction.tumor_probability, 5) }"><span class="boundary-cutoff"></span><span class="boundary-score"></span></div>
        <div class="boundary-labels"><span>0 · Normal</span><span>1 · Tumor</span></div>
        <div class="boundary-key"><span><i></i> {{ prediction.mc_passes ? 'Mean tumor probability' : 'Tumor score' }} {{ percent(prediction.tumor_probability) }}</span><span><i></i> Cutoff {{ score(prediction.threshold, 6) }}</span></div>
        <dl class="result-details">
          <div class="uncertainty"><dt>Predictive entropy</dt><dd>{{ score(prediction.predictive_entropy, 4) }} nats</dd></div>
          <div class="uncertainty"><dt>Distance to cutoff</dt><dd>{{ score(prediction.threshold_distance, 5) }}</dd></div>
          <div><dt>Frozen cutoff</dt><dd>{{ prediction.threshold }}</dd></div>
          <div v-if="prediction.mc_passes"><dt>Predictive standard deviation</dt><dd>{{ score(prediction.predictive_std ?? undefined) }}</dd></div>
          <div v-if="prediction.mc_passes"><dt>Mutual information</dt><dd>{{ score(prediction.mutual_information ?? undefined) }} nats</dd></div>
          <div><dt>Inference time</dt><dd>{{ score(prediction.inference_ms, 1) }} ms</dd></div>
          <div><dt>Inference device</dt><dd><Cpu :size="15" /> {{ prediction.device === 'cuda' ? 'CUDA GPU' : 'CPU' }}</dd></div>
          <div><dt>Classifier</dt><dd>{{ models[prediction.model] }}</dd></div>
          <div><dt>Operating point</dt><dd>{{ objectives[prediction.objective] }}</dd></div>
          <div v-if="prediction.mc_passes"><dt>Stochastic passes</dt><dd>{{ prediction.mc_passes }}</dd></div>
        </dl>
        <p class="callout uncertainty"><Info :size="18" /> Higher entropy reflects more evenly split class scores. A smaller cutoff distance means a smaller score change could flip the decision. Scores are uncalibrated.</p>
      </template>
      <template v-else-if="batch">
        <div class="matrix-counts">
          <div><small>Referred</small><strong>{{ batch.review.referred_count }}</strong></div>
          <div><small>Automatic</small><strong>{{ batch.predictions.length - batch.review.referred_count }}</strong></div>
          <div><small>Coverage</small><strong>{{ percent(batch.review.coverage) }}</strong></div>
          <div><small>Inference time</small><strong>{{ score(batch.inference_ms, 1) }} ms</strong></div>
        </div>
        <p class="fineprint mt-3">{{ models[batch.predictions[0].model] }} · {{ objectives[batch.predictions[0].objective] }} · {{ batch.predictions[0].device === 'cuda' ? 'CUDA GPU' : 'CPU' }}</p>
        <p class="fineprint mt-2">{{ policies[batch.review.policy] }} · {{ batch.review.target_slots }} target slots
          <template v-if="batch.review.random_seed != null"> · seed {{ batch.review.random_seed }}</template>
        </p>
        <p v-if="batch.review.referred_count < batch.review.target_slots" class="callout"><Info :size="18" /> The eligible prediction groups did not fill the target quota.</p>
        <div class="table-scroll mt-4"><table>
          <caption>Referral queue and automatic decisions</caption>
          <thead><tr><th>Patch</th><th>Prediction</th><th>{{ batch.predictions[0].mc_passes ? 'Mean tumor probability' : 'Tumor score' }}</th><th>Cutoff distance</th>
              <th v-if="batch.predictions[0].mc_passes">Predictive std.</th><th v-if="batch.predictions[0].mc_passes">Entropy (nats)</th><th v-if="batch.predictions[0].mc_passes">Mutual info (nats)</th><th>Rank</th><th>Decision</th></tr></thead>
          <tbody><tr v-for="row in ordered" :key="row.uncertainty_rank">
            <th scope="row">{{ row.filename }}</th><td><span class="badge" :class="row.predicted_class === 'Tumor' ? 'rose' : 'teal'">{{ row.predicted_class }}</span></td>
            <td>{{ percent(row.tumor_probability) }}</td><td class="uncertainty-score">{{ score(row.threshold_distance, 4) }}</td>
            <td v-if="row.mc_passes">{{ score(row.predictive_std ?? undefined, 4) }}</td><td v-if="row.mc_passes">{{ score(row.predictive_entropy, 4) }}</td>
            <td v-if="row.mc_passes">{{ score(row.mutual_information ?? undefined, 4) }}</td><td>{{ row.uncertainty_rank }}</td>
            <td><span class="badge" :class="row.referred ? 'warning' : 'neutral'">{{ row.referred ? 'Review #' + row.review_priority : 'Automatic' }}</span></td>
          </tr></tbody>
        </table></div>
      </template>
      <div v-else class="empty-state result-empty"><FileImage :size="29" /><strong>{{ mode === 'batch' ? 'Ready for a batch' : 'Ready for a patch' }}</strong><p>{{ mode === 'batch' ? 'Add at least two patches, choose the review settings, and analyze the batch.' : 'Upload a patch or select a benchmark sample to run inference.' }}</p></div>
    </section>
  </div>
  <p class="fineprint mt-5">Academic research prototype for patch-level classification. Do not upload private patient images.</p>
</template>
