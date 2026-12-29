<script setup lang="ts">
import { AlertCircle, Info } from 'lucide-vue-next'
import { objectives, percent, score } from '../data/research'
import type { ComparisonResult } from '../data/api'

defineProps<{ comparison: ComparisonResult }>()
</script>

<template>
  <p class="fineprint mb-3">{{ objectives[comparison.objective] }} · Same uploaded patch</p>
  <div class="comparison-grid">
    <article v-for="entry in comparison.results" :key="entry.model" class="comparison-card">
      <div class="comparison-card-heading">
        <h3>{{ entry.label }}</h3>
        <span v-if="entry.prediction" class="badge" :class="entry.prediction.predicted_class === 'Tumor' ? 'rose' : 'teal'">
          {{ entry.prediction.predicted_class }}
        </span>
      </div>
      <template v-if="entry.prediction">
        <div class="comparison-score">
          <small>{{ entry.mode === 'mc' ? 'Mean tumor probability' : 'Tumor probability' }}</small>
          <strong>{{ percent(entry.prediction.tumor_probability) }}</strong>
        </div>
        <div class="boundary" role="img" :aria-label="`Tumor score ${percent(entry.prediction.tumor_probability)} and cutoff ${percent(entry.prediction.threshold)}`"
          :style="{ '--cutoff': percent(entry.prediction.threshold, 5), '--probability': percent(entry.prediction.tumor_probability, 5) }">
          <span class="boundary-cutoff"></span><span class="boundary-score"></span>
        </div>
        <dl class="result-details">
          <div class="comparison-cutoff"><dt>Frozen cutoff</dt><dd>{{ entry.prediction.threshold }}</dd></div>
          <div class="uncertainty"><dt>Predictive entropy</dt><dd>{{ score(entry.prediction.predictive_entropy, 4) }} nats</dd></div>
          <div class="uncertainty"><dt>Distance to cutoff</dt><dd>{{ score(entry.prediction.threshold_distance, 5) }}</dd></div>
          <div v-if="entry.prediction.mc_passes"><dt>Predictive standard deviation</dt><dd>{{ score(entry.prediction.predictive_std ?? undefined) }}</dd></div>
          <div v-if="entry.prediction.mc_passes"><dt>Mutual information</dt><dd>{{ score(entry.prediction.mutual_information ?? undefined) }} nats</dd></div>
          <div><dt>Inference time</dt><dd>{{ score(entry.prediction.inference_ms, 1) }} ms</dd></div>
          <div><dt>Device</dt><dd>{{ entry.prediction.device === 'cuda' ? 'CUDA GPU' : 'CPU' }}</dd></div>
        </dl>
      </template>
      <p v-else class="callout warning"><AlertCircle :size="17" /> {{ entry.error || 'Prediction unavailable' }}</p>
    </article>
  </div>
  <p class="callout uncertainty"><Info :size="17" /> The MC mode averages 30 stochastic head passes. Scores are uncalibrated.</p>
</template>
