import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://gliotrust.vercel.app',
  compressHTML: true,
  build: { inlineStylesheets: 'always' },
  prefetch: false,
  devToolbar: { enabled: false },
});
