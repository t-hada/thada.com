import react from '@astrojs/react';
import sitemap from '@astrojs/sitemap';
import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://pixiewing.net',
  integrations: [react(), sitemap()],
  vite: {
    resolve: {
      // 3D の図書館が使う three.js のクラスだけを同梱する（src/library/threeSubset.ts）
      alias: [{ find: /^three$/, replacement: new URL('./src/library/threeSubset.ts', import.meta.url).pathname }],
    },
  },
});
