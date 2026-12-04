import { defineRouteMiddleware } from '@astrojs/starlight/route-data';
import { publicModelGroups } from './data/public-model-groups';

export const onRequest = defineRouteMiddleware(({ locals }, next) => {
  const { id, toc } = locals.starlightRoute;
  if (id === 'models' && toc) {
    toc.items.push(...publicModelGroups.map(({ developer, id }) => ({
      depth: 2,
      text: developer,
      slug: id,
      children: [],
    })));
  }
  return next();
});
