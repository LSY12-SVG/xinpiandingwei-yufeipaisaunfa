import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    fs: {
      allow: ['..'],
    },
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8765',
      '/ws': {
        target: 'ws://127.0.0.1:8765',
        ws: true,
      },
      '/twin-assets': 'http://127.0.0.1:8765',
      '/twin-results': 'http://127.0.0.1:8765',
      '/analysis-sessions': 'http://127.0.0.1:8765',
    },
  },
});
