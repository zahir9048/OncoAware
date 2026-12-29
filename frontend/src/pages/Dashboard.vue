<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  ArrowDown, ArrowRight, ArrowUpRight, CircleDot, Database, FlaskConical, Focus,
  Info, Microscope, ScanLine, ShieldCheck, Workflow,
} from 'lucide-vue-next'
import Chart from '../components/Chart.vue'
import ResearchFilters from '../components/ResearchFilters.vue'
import SourceNote from '../components/SourceNote.vue'
import {
  budgets, count, fixedReduction, getRow, patchCount, percent, policies,
  research, rows, standalone, type Selection,
} from '../data/research'

const selection = ref<Selection>({ hospital: 2, model: 'stain', objective: 'sensitivity_focused', budget: 20, policy: 'uncertain_normal' })
const active = computed(() => getRow(selection.value))
const baseline = computed(() => standalone(selection.value))
const total = computed(() => patchCount(selection.value.hospital))
const reportUrl = (name: string) => import.meta.env.BASE_URL + 'report/' + name
const sampleUrl = (name: string) => import.meta.env.BASE_URL + 'samples/' + name
const palette = ['#284964', '#6e8ea5', '#5abaae', '#008777']
const stages = ['Original standalone', 'Stain standalone', 'Stain + 20% referral']
const highlights = [
  { label: 'Original sensitivity', rate: research.headline.sensitivity[0], detail: 'Baseline · balanced-accuracy cutoff', icon: Focus },
  { label: 'Improved sensitivity', rate: research.headline.sensitivity[1], detail: 'Standalone · sensitivity-focused cutoff', icon: ScanLine },
  { label: 'Retained sensitivity', rate: research.headline.sensitivity[2], detail: 'After 20% uncertain-normal referral', icon: ShieldCheck },
]

const headlineChart = {
  grid: { top: 32, right: 16, bottom: 32, left: 120 },
  tooltip: { trigger: 'axis', valueFormatter: (v: number) => count(v) + ' missed patches' },
  xAxis: { type: 'value', max: 25000, splitNumber: 5, axisLabel: { formatter: (v: number) => v ? v / 1000 + 'k' : '0' }, splitLine: { lineStyle: { color: '#e9eff3' } } },
  yAxis: { type: 'category', inverse: true, data: ['Original', 'Stain', 'Stain + review'], axisTick: { show: false }, axisLine: { show: false } },
  series: [{
    type: 'bar', barMaxWidth: 26,
    label: { show: true, position: 'right', color: '#263c50', fontWeight: 700, formatter: ({ value }: { value: number }) => count(value) },
    data: research.headline.misses.map((value, i) => ({ value, name: stages[i], itemStyle: { color: ['#294963', '#5c8da1', '#009382'][i], borderRadius: [0, 5, 5, 0] } })),
  }],
}
const splitTotal = research.splits.reduce((sum, split) => sum + split.count, 0)
const datasetMode = ref<'split' | 'hospital'>('split')
const datasetLegend = computed(() => datasetMode.value === 'split'
  ? research.splits.map((split, index) => ({ name: split.label, count: split.count,
    detail: (split.hospital.includes(',') ? 'Hospitals ' : 'Hospital ') + split.hospital, color: palette[index] }))
  : research.hospitals.map((item, index) => ({
    name: 'Hospital ' + item.hospital,
    count: item.training + item.idValidation + item.oodValidation + item.test,
    detail: item.training ? 'Train ' + count(item.training) + ' · ID ' + count(item.idValidation)
      : item.oodValidation ? 'OOD validation' : 'OOD test',
    color: ['#284964', '#5abaae', '#008777', '#6e8ea5', '#916ca7'][index],
  })))
const datasetChart = computed(() => ({
  color: datasetLegend.value.map(item => item.color),
  tooltip: { trigger: 'item', formatter: '{b}<br/>{c} patches ({d}%)' },
  series: [{ type: 'pie', radius: ['65%', '91%'], center: ['50%', '50%'], label: { show: false }, itemStyle: { borderColor: '#fff', borderWidth: 3 },
    data: datasetLegend.value.map(item => ({ name: item.name, value: item.count })) }],
}))
const coverage = computed(() => active.value ? 1 - active.value.reviewed / total.value : undefined)
const coverageChart = computed(() => ({
  color: ['#008b7b', '#adc7d6'],
  tooltip: { trigger: 'item', formatter: '{b}<br/>{c} patches ({d}%)' },
  series: [{ type: 'pie', radius: ['70%', '90%'], label: { show: false },
    itemStyle: { borderColor: '#fff', borderWidth: 2 },
    data: active.value ? [{ name: 'Automatic', value: total.value - active.value.reviewed }, { name: 'Referred', value: active.value.reviewed }] : [] }],
}))
const records = computed(() => rows.filter(row => row.hospital === selection.value.hospital
  && row.model === selection.value.model && row.objective === selection.value.objective
  && row.budget === selection.value.budget))
const trend = computed(() => budgets.map(budget =>
  getRow({ ...selection.value, budget, policy: budget ? (selection.value.policy === 'none' ? 'uncertain_normal' : selection.value.policy) : 'none' })))
const trendChart = computed(() => ({
  color: ['#a74c76', '#356a9a'],
  tooltip: { trigger: 'axis', valueFormatter: (value: number) => count(value) },
  grid: { top: 28, right: 24, bottom: 42, left: 66 },
  legend: { bottom: 0, icon: 'roundRect' },
  xAxis: { type: 'category', data: budgets.map(budget => budget + '%') },
  yAxis: { type: 'value', min: 0, axisLabel: { formatter: (v: number) => count(v) }, splitLine: { lineStyle: { color: '#eaf0f4' } } },
  series: [
    { name: 'False negatives', type: 'line', symbolSize: 8, lineStyle: { width: 3 }, data: trend.value.map(row => row?.fn ?? null) },
    { name: 'False positives', type: 'line', symbolSize: 8, lineStyle: { width: 3 }, data: trend.value.map(row => row?.fp ?? null) },
  ],
}))
const mcChart = {
  grid: { top: 10, right: 46, bottom: 28, left: 150 },
  tooltip: { trigger: 'axis', valueFormatter: (value: number) => count(value) + ' missed patches' },
  xAxis: { type: 'value', max: 450, splitLine: { lineStyle: { color: '#eaf0f4' } } },
  yAxis: { type: 'category', inverse: true, axisLine: { show: false }, axisTick: { show: false },
    data: ['Stain · distance', 'MC · distance', 'MC · mean risk', 'MC · entropy', 'MC · std. deviation', 'MC · mutual info'] },
  series: [{ type: 'bar', barMaxWidth: 16, label: { show: true, position: 'right' },
    data: research.mcRankings.map((row, i) => ({ value: row.fn, itemStyle: { color: i === 5 ? '#008777' : '#80a6b6', borderRadius: [0, 4, 4, 0] } })) }],
}
</script>

<template>
  <div class="page-heading">
    <div><h1>Research Dashboard</h1><p>Explore tumor patch classification and uncertainty-guided referral under hospital shift.</p></div>
    <RouterLink class="button primary" to="/prediction"><Microscope :size="18" /> Run live prediction <ArrowRight :size="16" /></RouterLink>
  </div>

  <section class="hero" aria-labelledby="hero-title">
    <div class="hero-copy">
      <div class="hero-label"><FlaskConical :size="15" /> CAMELYON17-WILDS STUDY</div>
      <h2 id="hero-title">Detecting tumors.<br><span>Recognizing uncertainty.</span></h2>
      <p>A histopathology research prototype that scores tissue patches and prioritizes uncertain predictions for simulated human review.</p>
      <a class="hero-link" :href="research.sourceUrl" target="_blank" rel="noopener noreferrer">Read the research report <ArrowUpRight :size="16" /></a>
    </div>
    <div class="hero-visual" aria-hidden="true">
      <div class="specimen-grid"></div>
      <div class="specimen secondary"><img :src="sampleUrl('patch-275147.png')" alt=""></div>
      <div class="specimen main-patch"><img :src="sampleUrl('patch-47170.png')" alt=""><span></span></div>
      <div class="specimen-caption"><span></span> H&E · 96 × 96 px</div>
    </div>
  </section>

  <div class="section-heading mt-8">
    <div><h2>Hospital 2 results</h2><p>Frozen evaluation on 85,054 benchmark patches</p></div>
    <span class="badge neutral">Held-out hospital</span>
  </div>
  <div class="metric-grid">
    <article v-for="(metric, index) in highlights" :key="metric.label" class="panel metric-card" :class="{ 'metric-highlight': index === 2 }">
      <div class="metric-top"><span>{{ metric.label }}</span><span class="metric-icon"><component :is="metric.icon" :size="18" /></span></div>
      <strong class="metric-number">{{ percent(metric.rate) }}</strong>
      <p>{{ metric.detail }}</p>
    </article>
  </div>

  <div class="two-column dashboard-charts">
    <section class="panel">
      <div class="panel-heading"><div><h2>Missed tumor patches</h2><p>False negatives remaining in automatic decisions</p></div><span class="badge teal"><ArrowDown :size="14" /> 89.6%</span></div>
      <Chart :option="headlineChart" label="Original baseline: 20,842 missed tumor patches. Stain model before referral: 8,263. Stain model after 20% uncertain-normal referral: 2,172." :height="194" />
      <div class="comparison-note"><strong>{{ percent(research.headline.referralReduction) }} fewer misses from referral alone.</strong> The {{ percent(research.headline.combinedReduction, 1) }} reduction also includes the change in classifier and cutoff.</div>
      <SourceNote :text="research.headline.source" />
    </section>
    <section class="panel">
      <div class="panel-heading"><div><h2>Dataset at a glance</h2><p>CAMELYON17-WILDS · Five hospitals</p></div><span class="metric-icon"><Database :size="17" /></span></div>
      <div class="dataset-content">
        <div class="donut dataset-donut"><Chart :option="datasetChart" :label="`Dataset breakdown by patch count, ${count(splitTotal)} total`" :height="160" /><div class="donut-center"><strong>{{ count(splitTotal) }}</strong><small>labeled patches</small></div></div>
        <ul class="dataset-legend">
          <li v-for="item in datasetLegend" :key="item.name">
            <span class="legend-dot" :style="{ background: item.color }"></span>
            <span>{{ item.name }}<small>{{ item.detail }}</small></span><strong>{{ count(item.count) }}</strong>
          </li>
        </ul>
      </div>
      <div class="dataset-controls">
        <div class="segmented" aria-label="Dataset grouping">
          <button type="button" :aria-pressed="datasetMode === 'split'" @click="datasetMode = 'split'">By split</button>
          <button type="button" :aria-pressed="datasetMode === 'hospital'" @click="datasetMode = 'hospital'">By hospital</button>
        </div>
        <SourceNote v-if="datasetMode === 'split'" text="Report §IV and Fig. 2" />
        <p v-else class="source-note"><a :href="research.hospitalCountsSource" target="_blank" rel="noopener noreferrer">Extended Data Table 1 <ArrowUpRight :size="13" /></a></p>
      </div>
    </section>
  </div>

  <section class="panel mt-6" aria-labelledby="simulation">
    <div class="panel-heading"><div><h2 id="simulation">Referral simulator</h2><p>Compare how a fixed review budget changes the automatic decision set.</p></div><span class="badge neutral">Historical simulation</span></div>
    <ResearchFilters v-model="selection" />
    <template v-if="active">
      <div class="simulation-metrics">
        <div v-for="[label, value] in [
          ['False negatives left', count(active.fn)], ['False positives left', count(active.fp)],
          ['Referred patches', count(active.reviewed)], ['Automatic coverage', percent(coverage)],
          ['Referral error yield', percent(active.yield)], ['Retained sensitivity', percent(active.sensitivity)],
          ['Retained specificity', percent(active.specificity)], ['Miss reduction · same model', percent(fixedReduction(active, baseline))]
        ]" :key="label"><small>{{ label }}</small><strong>{{ value }}</strong></div>
      </div>
      <div class="two-column sim-charts">
        <div><h3>Errors by review budget</h3><Chart :option="trendChart" label="Residual false-negative and false-positive counts by available budget for the selected policy." :height="240" /></div>
        <div><h3>Decision coverage</h3><div class="donut coverage-donut"><Chart :option="coverageChart" :label="`${count(active.reviewed)} referred; ${percent(coverage)} retained`" :height="220" /><div class="donut-center"><strong>{{ percent(coverage, 1) }}</strong><small>automatic</small></div></div></div>
      </div>
      <p v-if="active.policy === 'random_normal'" class="callout"><Info :size="18" /> The random comparator averages 200 seeds (42–241). Fractional counts are means.</p>
      <SourceNote :text="active.source" />
    </template>
    <div v-else class="empty-state"><CircleDot :size="23" /><strong>Results unavailable for this selection</strong><p>Choose another configuration or import the saved experiment results.</p></div>

    <div v-if="records.length" class="table-scroll mt-4"><table>
      <caption>Policy comparison at {{ selection.budget }}% budget</caption>
      <thead><tr><th>Policy</th><th>Reviewed</th><th>False negatives</th><th>False positives</th><th>Error yield</th><th>Retained sensitivity</th></tr></thead>
      <tbody><tr v-for="record in records" :key="record.policy" :class="{ 'active-row': record.policy === selection.policy }">
        <th scope="row"><button type="button" class="text-button" @click="selection.policy = record.policy">{{ policies[record.policy] }}</button></th>
        <td>{{ count(record.reviewed) }}</td><td>{{ count(record.fn) }}</td><td>{{ count(record.fp) }}</td><td>{{ percent(record.yield) }}</td><td>{{ percent(record.sensitivity) }}</td>
      </tr></tbody>
    </table></div>
  </section>

  <div class="two-column mt-6">
    <section class="panel">
      <div class="panel-heading"><div><h2>Why test across hospitals?</h2><p>Staining differences can shift what the model sees.</p></div><span class="metric-icon"><Workflow :size="18" /></span></div>
      <ol class="method-list">
        <li v-for="split in [research.splits[0], research.splits[2], research.splits[3]]" :key="split.label"><span class="method-node"></span><div><strong>{{ split.role }}</strong><small>{{ split.hospital.includes(',') ? 'Hospitals' : 'Hospital' }} {{ split.hospital }} · {{ split.label }}</small></div></li>
      </ol>
      <p class="body-copy">The stain-augmented classifier learned from H&E intensity variation during training. At 88.41% specificity on Hospital 1, sensitivity was 94.56% with stain augmentation and 81.26% with the original model.</p>
      <SourceNote text="Report Fig. 2 and Table II" />
    </section>
    <section class="panel">
      <div class="panel-heading"><div><h2>MC dropout experiment</h2><p>Hospital 1 · 10% predicted-normal referral</p></div></div>
      <Chart :option="mcChart" label="Misses remaining: stain distance 385, MC distance 354, mean risk 354, entropy 354, standard deviation 342, mutual information 332." :height="228" />
      <p class="body-copy">Mutual information left 22 fewer misses than distance within the MC model. Its standalone balanced accuracy was 90.57%, compared with 92.16% for the stain model.</p>
      <SourceNote text="Report Tables IV and V" />
    </section>
  </div>

  <section class="panel figure-feature mt-6">
    <div><h2>Confident false negatives</h2><p class="body-copy mt-3">Six illustrative tumor patches from Hospital 2 show how stain augmentation corrected some misses, referral intercepted others, and two very low-scoring tumor patches stayed automatic.</p><p class="body-copy mt-3">Operational self-awareness here means estimating uncertainty and prioritizing patches for review within a quota. The outcome is measured at the patch level in simulated review.</p><SourceNote text="Report Fig. 12 and §VII.F" /></div>
    <a class="figure-link" :href="reportUrl('confident-misses.jpg')" target="_blank" rel="noopener noreferrer"><img :src="reportUrl('confident-misses.jpg')" alt="Original report figure showing six tumor patches, model scores, predicted classes and review status at 10% and 20%." loading="lazy"><span>Open full figure <ArrowUpRight :size="15" /></span></a>
  </section>
</template>
