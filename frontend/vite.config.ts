import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 28738,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:28736',
        changeOrigin: false,
      },
    },
  },
})
