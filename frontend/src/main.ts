import { createApp } from 'vue'
import { createRouter, createWebHistory } from 'vue-router'
import App from './App.vue'
import UploadView from './views/UploadView.vue'
import WorkspaceView from './views/WorkspaceView.vue'
import SegmentEditView from './views/SegmentEditView.vue'
import './styles/main.css'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'upload', component: UploadView },
    { path: '/tasks/:taskId', name: 'workspace', component: WorkspaceView },
    { path: '/tasks/:taskId/segments/:segmentId', name: 'segment-edit', component: SegmentEditView },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
})

createApp(App).use(router).mount('#app')
