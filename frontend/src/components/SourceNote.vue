<script setup lang="ts">
import { ArrowUpRight } from 'lucide-vue-next'
import { research } from '../data/research'
defineProps<{ text: string }>()
</script>

<template><p class="source-note"><a v-if="!text.startsWith('runs/')" :href="research.sourceUrl" target="_blank" rel="noopener noreferrer">{{ text }} <ArrowUpRight :size="13" /></a><span v-else>{{ text }}</span></p></template>
