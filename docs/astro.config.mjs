import { readFileSync } from 'node:fs';
import starlight from '@astrojs/starlight';
import { defineConfig } from 'astro/config';

const stirGrammar = JSON.parse(readFileSync(
  new URL('./syntax/stir.tmLanguage.json', import.meta.url),
  'utf8',
));

export default defineConfig({
  site: 'https://sharadc.github.io',
  base: '/STIR',
  integrations: [
    starlight({
      title: 'STIR',
      description: 'Symbolic Transformer IR language guide and reference.',
      routeMiddleware: './src/routeMiddleware.ts',
      expressiveCode: {
        shiki: { langs: [stirGrammar] },
      },
      social: [
        { icon: 'github', label: 'STIR on GitHub', href: 'https://github.com/sharadc/STIR' },
      ],
      sidebar: [
        { label: 'Overview', link: '/' },
        { slug: 'getting-started' },
        { slug: 'models' },
        { slug: 'models/hugging-face' },
        {
          label: 'Language reference',
          items: [
            { slug: 'reference/modules' },
            { slug: 'reference/primitives' },
            { slug: 'reference/model-primitives' },
            { slug: 'reference/bundles' },
            { slug: 'reference/shapes' },
            { slug: 'reference/shape-functions' },
            { slug: 'reference/control-flow' },
            { slug: 'reference/state-and-bindings' },
          ],
        },
        {
          label: 'Examples',
          items: [
            { slug: 'examples/runtime-regions' },
          ],
        },
      ],
    }),
  ],
});
