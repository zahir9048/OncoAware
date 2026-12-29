<script setup lang="ts">
import { Activity, ArrowUpRight, ChevronRight, FlaskConical, LayoutDashboard, Microscope, ChartNoAxesCombined, Menu, X } from 'lucide-vue-next'
import { ref, watch } from 'vue'
import { useRoute } from 'vue-router'

const route = useRoute()
const menu = ref(false)
const links = [
  { to: '/', label: 'Research Dashboard', icon: LayoutDashboard },
  { to: '/prediction', label: 'Live Prediction', icon: Microscope },
  { to: '/performance', label: 'Model Performance', icon: ChartNoAxesCombined },
]
watch(() => route.path, () => { menu.value = false })
</script>

<template>
  <a class="skip-link" href="#main-content">Skip to content</a>
  <button v-if="menu" class="nav-backdrop" type="button" aria-label="Close navigation" @click="menu = false"></button>
  <aside id="workspace-navigation" class="sidebar" :class="{ 'is-open': menu }" aria-label="Primary navigation" @keydown.esc="menu = false">
    <RouterLink to="/" class="brand" aria-label="OncoAware home">
      <span class="brand-mark"><Activity :size="23" /></span>
      <span>Onco<span class="brand-accent">Aware</span><small>RESEARCH PLATFORM</small></span>
    </RouterLink>
    <nav aria-label="Research workspace">
      <p class="nav-label">WORKSPACE</p>
      <RouterLink v-for="link in links" :key="link.to" :to="link.to" class="nav-link">
        <component :is="link.icon" :size="19" /><span>{{ link.label }}</span>
      </RouterLink>
    </nav>
    <div class="sidebar-bottom">
      <div class="sidebar-note"><FlaskConical :size="17" /><span><strong>Academic prototype</strong><br>FAST-NUCES Karachi</span></div>
      <a class="repo-link" href="https://github.com/zahir9048/OncoAware" target="_blank" rel="noopener noreferrer">GitHub repository <ArrowUpRight :size="15" /></a>
    </div>
  </aside>
  <div class="workspace">
    <header class="topbar">
      <div class="breadcrumb">
        <button class="icon-button mobile-menu" type="button" aria-controls="workspace-navigation" :aria-expanded="menu" :aria-label="menu ? 'Close navigation' : 'Open navigation'" @click="menu = !menu"><X v-if="menu" :size="21" /><Menu v-else :size="21" /></button>
        <span class="breadcrumb-root">Workspace</span><ChevronRight class="breadcrumb-root" :size="14" /><strong>{{ route.meta.title }}</strong>
      </div>
      <span class="top-tag"><span></span> Research use only</span>
    </header>
    <main class="content" id="main-content"><RouterView /></main>
    <footer class="footer">OncoAware · Histopathology patch classification · Zahir Khan and Muhammad Haris</footer>
  </div>
</template>
