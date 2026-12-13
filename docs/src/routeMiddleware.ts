import { defineRouteMiddleware } from '@astrojs/starlight/route-data';
import { huggingFaceProviderInitials } from './data/public-model-groups';
import { modelUseCases } from './data/model-use-cases';

const catalogueSections = new Map([
  ['models', modelUseCases.map(({ label, id }) => ({ label, id }))],
  ['models/hugging-face', huggingFaceProviderInitials.map(({ label, id }) => ({ label, id }))],
]);

export const onRequest = defineRouteMiddleware(({ locals }, next) => {
  const route = locals.starlightRoute;
  const { toc } = route;
  if (!toc) return next();

  // Starlight adds a link to the page title before the section headings.
  toc.items = toc.items.filter(({ slug }) => slug !== '_top');
  const groups = catalogueSections.get(route.id);
  if (groups) {
    toc.items.push(...groups.map(({ label, id }) => ({
      depth: 2,
      text: label,
      slug: id,
      children: [],
    })));
  }
  if (toc.items.length === 0) route.toc = undefined;

  return next();
});
