import { createRouter, createWebHistory } from 'vue-router'
import MainLayout from '@/layouts/MainLayout.vue'
import DashboardView from '@/views/DashboardView.vue'
import DatasetView from '@/views/DatasetView.vue'
import TrainingView from '@/views/TrainingView.vue'
import InferenceView from '@/views/InferenceView.vue'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: '/',
      component: MainLayout,
      children: [
        {
          path: '',
          name: 'dashboard',
          component: DashboardView
        },
        {
          path: 'dataset',
          name: 'dataset',
          component: DatasetView
        },
        {
          path: 'training',
          name: 'training',
          component: TrainingView
        },
        {
          path: 'inference',
          name: 'inference',
          component: InferenceView
        }
      ]
    }
  ]
})

export default router
