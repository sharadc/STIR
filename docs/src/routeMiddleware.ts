import { defineRouteMiddleware } from '@astrojs/starlight/route-data';
import { publicModelGroups } from './data/public-model-groups';

export const onRequest = defineRouteMiddleware(({ locals }, next) => {
  const route = locals.starlightRoute;
  const { toc } = route;
  if (!toc) return next();

  // Starlight adds a link to the page title before the section headings.
  toc.items = toc.items.filter(({ slug }) => slug !== '_top');
  if (route.id === 'models') {
    toc.items.push(...publicModelGroups.map(({ developer, id }) => ({
      depth: 2,
      text: developer,
      slug: id,
      children: [],
    })));
  }
  if (toc.items.length === 0) route.toc = undefined;

  return next();
});
