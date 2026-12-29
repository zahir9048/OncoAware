<script setup lang="ts">
import { computed, ref } from 'vue'
import { ArrowUpRight, ChartNoAxesCombined, CircleDot, Info } from 'lucide-vue-next'
import Chart from '../components/Chart.vue'
import ResearchFilters from '../components/ResearchFilters.vue'
import SourceNote from '../components/SourceNote.vue'
import {
  classificationMetrics, count, curves, discrimination, getRow, models, percent, policies,
  score, standalone, training, type Model, type Selection,
} from '../data/research'

const selection = ref<Selection>({ hospital: 2, model: 'stain', objective: 'sensitivity_focused', budget: 0, policy: 'none' })
const active = computed(() => getRow(selection.value))
const before = computed(() => standalone(selection.value))
const measures = computed(() => active.value ? classificationMetrics(active.value) : undefined)
const rankMetrics = computed(() => discrimination.find(row => row.hospital === selection.value.hospital && row.model === selection.value.model))
const displayMetrics = computed(() => [
  ['Accuracy', percent(measures.value?.accuracy)], ['Balanced accuracy', percent(measures.value?.balancedAccuracy)],
  ['Precision', percent(measures.value?.precision)], ['Recall', percent(measures.value?.sensitivity)],
  ['Sensitivity', percent(measures.value?.sensitivity)], ['Specificity', percent(measures.value?.specificity)],
  ['F1-score', percent(measures.value?.f1)], ['False-positive rate', percent(measures.value?.fpr)],
  ['False-negative rate', percent(measures.value?.fnr)],
  ['AUROC · standalone', score(rankMetrics.value?.auroc)], ['Average precision · standalone', score(rankMetrics.value?.ap)],
])
const confusion = computed(() => {
  const row = active.value
  return row && row.tp != null && row.tn != null && row.fp != null && row.fn != null ? [
    [0, 0, row.tn], [1, 0, row.fp], [0, 1, row.fn], [1, 1, row.tp],
  ] : null
})
const matrix = computed(() => ({
  grid: { top: 12, left: 90, right: 18, bottom: 36 },
  tooltip: { formatter: ({ value }: { value: number[] }) => `${['Actual normal', 'Actual tumor'][value[1]]}<br/>${['Predicted normal', 'Predicted tumor'][value[0]]}: ${count(value[2])}` },
  xAxis: { type: 'category', data: ['Predicted normal', 'Predicted tumor'], axisTick: { show: false }, axisLine: { show: false } },
  yAxis: { type: 'category', inverse: true, data: ['Actual normal', 'Actual tumor'], axisTick: { show: false }, axisLine: { show: false } },
  visualMap: { show: false, min: 0, max: Math.max(1, ...(confusion.value ?? []).map(row => row[2])), inRange: { color: ['#eff7f8', '#91cdc5', '#067264'] } },
  series: [{ type: 'heatmap', data: (confusion.value ?? []).map(([x, y, value]) => ({
    value: [x, y, value],
    label: { color: value >= Math.max(...(confusion.value ?? []).map(row => row[2])) * 0.68 ? '#fff' : '#173047' },
  })), label: { show: true, fontSize: 16, fontWeight: 'bold', formatter: ({ value }: { value: number[] }) => count(value[2]) },
  itemStyle: { borderWidth: 5, borderColor: '#fff', borderRadius: 8 } }],
}))
const modelComparisons = computed(() => (['original', 'stain', 'dropout_off', 'dropout'] as Model[])
  .map(model => standalone({ ...selection.value, model }))
  .filter(row => row !== undefined))
const comparison = computed(() => ({
  color: ['#008777', '#7699ad'],
  grid: { top: 25, right: 10, left: 48, bottom: 54 },
  tooltip: { trigger: 'axis', valueFormatter: (value: number) => percent(value) },
  legend: { bottom: 0, icon: 'roundRect' },
  xAxis: { type: 'category', data: modelComparisons.value.map(row => ({ original: 'Original', stain: 'Stain', dropout: 'MC', dropout_off: 'Dropout off' })[row.model]) },
  yAxis: { type: 'value', min: 0, max: 1, axisLabel: { formatter: (value: number) => percent(value, 0) }, splitLine: { lineStyle: { color: '#eaf0f4' } } },
  series: [
    { name: 'Sensitivity', type: 'bar', barMaxWidth: 24, data: modelComparisons.value.map(row => row.sensitivity ?? null) },
    { name: 'Specificity', type: 'bar', barMaxWidth: 24, data: modelComparisons.value.map(row => row.specificity ?? null) },
  ],
}))
const across = computed(() => ([1, 2] as const).map(hospital => ({
  hospital, original: standalone({ ...selection.value, hospital, model: 'original' }),
  stain: standalone({ ...selection.value, hospital, model: 'stain' }),
})))
const figure = (file: string) => import.meta.env.BASE_URL + 'report/' + file
const availableCurves = computed(() => curves.filter(row => row.hospital === selection.value.hospital))
const curveDefinitions = [
  { key: 'roc' as const, title: 'ROC curves', filename: 'roc.png', report: 'Fig. 5', x: 'False-positive rate', y: 'True-positive rate' },
  { key: 'pr' as const, title: 'Precision–recall curves', filename: 'precision-recall.png', report: 'Fig. 6', x: 'Recall', y: 'Precision' },
]
function curveOption(def: (typeof curveDefinitions)[number]) {
  return {
    color: ['#325b79', '#008777', '#a74c76', '#6a7b8a'],
    grid: { top: 28, right: 18, left: 58, bottom: 76 },
    tooltip: { trigger: 'item', valueFormatter: (value: number) => percent(value) },
    legend: { bottom: 0 },
    xAxis: { type: 'value', name: def.x, nameLocation: 'center', nameGap: 28, min: 0, max: 1 },
    yAxis: { type: 'value', name: def.y, min: 0, max: 1 },
    series: availableCurves.value.map(row => ({ name: models[row.model], type: 'line', showSymbol: false, data: row[def.key] })),
  }
}
function trainingOption(field: 'balancedAccuracy' | 'loss') {
  return {
    color: ['#325b79', '#008777', '#a74c76'],
    grid: { top: 22, right: 18, left: 60, bottom: 66 },
    tooltip: { trigger: 'axis', valueFormatter: (value: number) => field === 'loss' ? score(value, 4) : percent(value) },
    legend: { bottom: 0 },
    xAxis: { type: 'value', minInterval: 1, name: 'Epoch', nameLocation: 'center', nameGap: 26 },
    yAxis: { type: 'value', scale: true, axisLabel: { formatter: (value: number) => field === 'loss' ? score(value, 3) : percent(value, 0) } },
    series: training.map(run => ({ type: 'line', name: models[run.model], data: run.epochs.map(epoch => [epoch.epoch, epoch[field]]) })),
  }
}
</script>

<template>
  <div class="page-heading"><div><h1>Model Performance</h1><p>Inspect operating points, classification errors, and retained performance across hospitals.</p></div></div>
  <section class="panel">
    <div class="panel-heading"><div><h2>Evaluation filters</h2><p>Thresholds were fitted on Hospital 1 and frozen for the Hospital 2 follow-up.</p></div><ChartNoAxesCombined :size="21" class="accent" /></div>
    <ResearchFilters v-model="selection" />
  </section>

  <div class="two-column mt-6">
    <section class="panel">
      <div class="panel-heading"><div><h2>Classification metrics</h2><p>{{ models[selection.model] }} · Hospital {{ selection.hospital }}</p></div><span class="badge" :class="selection.budget ? 'teal' : 'neutral'">{{ selection.budget ? 'Retained decisions' : 'Standalone' }}</span></div>
      <div v-if="active || rankMetrics" class="table-scroll"><table aria-label="Classification metrics">
        <thead><tr><th>Metric</th><th>Value</th></tr></thead>
        <tbody><tr v-for="[label, value] in displayMetrics" :key="label"><th scope="row">{{ label }}</th><td>{{ value }}</td></tr></tbody>
      </table></div>
      <div v-if="!active" class="empty-state compact"><CircleDot :size="20" /><strong>Selected operating point unavailable</strong><p>Standalone ranking metrics appear when the report provides them.</p></div>
      <p v-if="active?.policy === 'random_normal'" class="callout"><Info :size="18" /> Random referral rates are averages across 200 seeds.</p>
      <SourceNote v-if="active" :text="active.source" />
      <SourceNote v-if="rankMetrics && rankMetrics.source !== active?.source" :text="rankMetrics.source" />
    </section>
    <div class="stack">
      <section class="panel">
        <div class="panel-heading"><div><h2>Confusion matrix</h2><p>Rows are actual labels. Columns are model predictions.</p></div></div>
        <Chart v-if="confusion" :option="matrix" :label="`True positives ${count(active?.tp)}, true negatives ${count(active?.tn)}, false positives ${count(active?.fp)}, false negatives ${count(active?.fn)}.`" :height="235" />
        <div v-else class="empty-state compact"><CircleDot :size="20" /><strong>Full counts unavailable</strong><p>Exact matrix heatmaps require all four confusion counts.</p></div>
        <div class="matrix-counts">
          <div v-for="[label, value] in [['True positive', active?.tp], ['True negative', active?.tn], ['False positive', active?.fp], ['False negative', active?.fn]]" :key="label"><small>{{ label }}</small><strong>{{ count(value as number | undefined) }}</strong></div>
        </div>
      </section>
      <section class="panel">
        <div class="panel-heading"><div><h2>Before and after referral</h2><p>{{ policies[selection.policy] }} · {{ selection.budget }}% target budget</p></div></div>
        <div v-if="active" class="table-scroll"><table aria-label="Performance before and after referral">
          <thead><tr><th>Metric</th><th>Standalone</th><th>Selected</th></tr></thead>
          <tbody>
            <tr><th scope="row">False negatives</th><td>{{ count(before?.fn) }}</td><td>{{ count(active.fn) }}</td></tr>
            <tr><th scope="row">False positives</th><td>{{ count(before?.fp) }}</td><td>{{ count(active.fp) }}</td></tr>
            <tr><th scope="row">Sensitivity</th><td>{{ percent(before?.sensitivity) }}</td><td>{{ percent(active.sensitivity) }}</td></tr>
            <tr><th scope="row">Specificity</th><td>{{ percent(before?.specificity) }}</td><td>{{ percent(active.specificity) }}</td></tr>
          </tbody>
        </table></div>
        <div v-else class="empty-state compact"><p>Comparison results unavailable for this selection.</p></div>
      </section>
    </div>
  </div>

  <div class="two-column mt-6">
    <section class="panel">
      <div class="panel-heading"><div><h2>Standalone model comparison</h2><p>Hospital {{ selection.hospital }} · selected threshold objective</p></div></div>
      <Chart :option="comparison" label="Model comparison showing standalone sensitivity and specificity at the selected operating objective." :height="270" />
      <SourceNote :text="selection.hospital === 1 ? 'Report Tables II and IV' : 'Report Table III'" />
    </section>
    <section class="panel">
      <div class="panel-heading"><div><h2>Across hospitals</h2><p>Standalone sensitivity and balanced accuracy</p></div></div>
      <div class="table-scroll"><table>
        <thead><tr><th>Split</th><th>Model</th><th>Sensitivity</th><th>Balanced accuracy</th></tr></thead>
        <tbody v-for="item in across" :key="item.hospital">
          <tr><th scope="row">Hospital {{ item.hospital }}<small>{{ item.hospital === 1 ? 'Validation' : 'Frozen test' }}</small></th><td>Original</td><td>{{ percent(item.original?.sensitivity) }}</td><td>{{ percent(item.original ? classificationMetrics(item.original).balancedAccuracy : undefined) }}</td></tr>
          <tr><th scope="row">Hospital {{ item.hospital }}</th><td>Stain-augmented</td><td>{{ percent(item.stain?.sensitivity) }}</td><td>{{ percent(item.stain ? classificationMetrics(item.stain).balancedAccuracy : undefined) }}</td></tr>
        </tbody>
      </table></div>
    </section>
  </div>

  <div class="two-column mt-6">
    <section v-for="def in curveDefinitions" :key="def.key" class="panel">
      <div class="panel-heading"><div><h2>{{ def.title }}</h2><p>Hospital {{ selection.hospital }} · standalone scores</p></div><span v-if="!availableCurves.length && selection.hospital === 2" class="badge neutral">Report figure</span></div>
      <Chart v-if="availableCurves.length" :option="curveOption(def)" :label="`${def.title} from imported per-patch scores`" :height="350" />
      <a v-else-if="selection.hospital === 2" class="figure-link plot" :href="figure(def.filename)" target="_blank" rel="noopener noreferrer">
        <img :src="figure(def.filename)" :alt="`Original Hospital 2 ${def.title} for both ResNet-18 classifiers.`" loading="lazy"><span>Open full figure <ArrowUpRight :size="15" /></span>
      </a>
      <div v-else class="empty-state"><CircleDot :size="22" /><strong>Hospital 1 curve data unavailable</strong><p>Import aligned per-patch scores and labels to render this chart. Available AUROC and average precision appear above.</p></div>
      <SourceNote v-if="selection.hospital === 2 && !availableCurves.length" :text="`Report ${def.report}`" />
    </section>
  </div>

  <section class="panel mt-6">
    <div class="panel-heading"><div><h2>Training loss and validation performance</h2><p>Training split loss and in-distribution validation balanced accuracy by epoch</p></div><span v-if="!training.length" class="badge neutral">Report figure</span></div>
    <div v-if="training.length" class="two-column">
      <div><h3>Mean training loss</h3><Chart :option="trainingOption('loss')" label="Mean training loss by epoch" /></div>
      <div><h3>Validation balanced accuracy</h3><Chart :option="trainingOption('balancedAccuracy')" label="ID validation balanced accuracy by epoch" /></div>
    </div>
    <template v-else>
      <a class="figure-link training-figure" :href="figure('training.png')" target="_blank" rel="noopener noreferrer"><img :src="figure('training.png')" alt="Original report plot of training loss and ID validation balanced accuracy by epoch." loading="lazy"><span>Open full figure <ArrowUpRight :size="15" /></span></a>
      <SourceNote text="Report Fig. 3" />
    </template>
  </section>
</template>
