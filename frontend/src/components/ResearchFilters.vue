<script setup lang="ts">
import { computed, watch } from 'vue'
import { budgets, models, objectives, policies, rows, thresholds, type Model, type Selection } from '../data/research'

const selection = defineModel<Selection>({ required: true })
const availableModels = computed(() => Object.entries(models).filter(([key]) => rows.some(row => row.model === key && row.hospital === selection.value.hospital)))
const availablePolicies = computed(() => Object.entries(policies).filter(([key]) =>
  key !== 'none' && (key !== 'hybrid' || rows.some(row => row.hospital === selection.value.hospital && row.model === selection.value.model && row.objective === selection.value.objective && row.budget === selection.value.budget && row.policy === 'hybrid'))))
const cutoff = computed(() => thresholds[selection.value.model]?.[selection.value.objective])
watch(() => [selection.value.hospital, selection.value.budget, selection.value.model, selection.value.objective], () => {
  if (!availableModels.value.some(([key]) => key === selection.value.model)) selection.value.model = 'stain'
  if (selection.value.budget === 0) selection.value.policy = 'none'
  else if (!availablePolicies.value.some(([key]) => key === selection.value.policy)) selection.value.policy = 'uncertain_normal'
})
</script>

<template>
  <div class="filters">
    <label>Hospital
      <select v-model.number="selection.hospital"><option :value="1">Hospital 1 · Validation</option><option :value="2">Hospital 2 · Frozen test</option></select>
    </label>
    <label>Classifier
      <select v-model="selection.model"><option v-for="([key, label]) in availableModels" :key="key" :value="key as Model">{{ label }}</option></select>
    </label>
    <label>Threshold objective
      <select v-model="selection.objective"><option v-for="(label, key) in objectives" :key="key" :value="key">{{ label }}</option></select>
    </label>
    <label>Referral budget
      <select v-model.number="selection.budget"><option v-for="budget in budgets" :key="budget" :value="budget">{{ budget }}%</option></select>
    </label>
    <label>Referral policy
      <select v-model="selection.policy" :disabled="selection.budget === 0">
        <option v-if="selection.budget === 0" value="none">No referral</option>
        <option v-for="([key, label]) in availablePolicies" :key="key" :value="key">{{ label }}</option>
      </select>
    </label>
  </div>
  <p v-if="cutoff !== undefined" class="fineprint mt-3">Frozen cutoff <strong>{{ cutoff }}</strong></p>
</template>
