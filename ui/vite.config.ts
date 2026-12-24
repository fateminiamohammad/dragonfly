import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  publicDir: mode === 'agent-demo' ? 'benchmark-public' : 'public',
  build: mode === 'agent-demo' ? {
    outDir: 'build/agent-demo',
    rollupOptions: { input: 'demo.html' },
  } : {},
  server: {
    port: 5173,
    proxy: { '/api': 'http://localhost:3000' },
    fs: { allow: ['.', '../docs'] }, // the Docs page bundles ../docs
  },
}));
