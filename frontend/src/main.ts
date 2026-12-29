import { createApp } from 'vue'
import { createRouter, createWebHistory } from 'vue-router'
import App from './App.vue'
import Dashboard from './pages/Dashboard.vue'
import './style.css'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    { path: '/', component: Dashboard, meta: { title: 'Research Dashboard' } },
    { path: '/prediction', component: () => import('./pages/Prediction.vue'), meta: { title: 'Live Prediction' } },
    { path: '/performance', component: () => import('./pages/Performance.vue'), meta: { title: 'Model Performance' } },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
  scrollBehavior: () => ({ top: 0 }),
})
router.afterEach(to => { document.title = `${to.meta.title} · OncoAware` })
createApp(App).use(router).mount('#app')
