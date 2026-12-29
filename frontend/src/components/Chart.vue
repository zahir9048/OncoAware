<script setup lang="ts">
import { onMounted, onUnmounted, ref, watch } from 'vue'
import { init, use, type EChartsType, type EChartsCoreOption } from 'echarts/core'
import { BarChart, HeatmapChart, LineChart, PieChart } from 'echarts/charts'
import { AriaComponent, GridComponent, LegendComponent, MarkLineComponent, TooltipComponent, VisualMapComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

use([BarChart, HeatmapChart, LineChart, PieChart, AriaComponent, GridComponent, LegendComponent, MarkLineComponent, TooltipComponent, VisualMapComponent, CanvasRenderer])
const props = defineProps<{ option: EChartsCoreOption; label: string; height?: number }>()
const canvas = ref<HTMLElement>()
let chart: EChartsType | undefined
let resize: ResizeObserver | undefined
const motion = window.matchMedia('(prefers-reduced-motion: reduce)')
function draw() {
  chart?.setOption({
    textStyle: { color: '#42546a', fontFamily: 'Inter, system-ui, sans-serif' },
    aria: { enabled: true, label: { description: props.label } },
    animation: !motion.matches,
    animationDuration: 450,
    ...props.option,
  }, { notMerge: true })
}
onMounted(() => {
  if (!canvas.value) return
  chart = init(canvas.value)
  draw()
  resize = new ResizeObserver(() => chart?.resize())
  resize.observe(canvas.value)
})
watch(() => props.option, draw)
onUnmounted(() => { resize?.disconnect(); chart?.dispose() })
</script>

<template><div ref="canvas" class="chart" role="img" :aria-label="label" :style="{ height: (height ?? 250) + 'px' }"></div></template>
