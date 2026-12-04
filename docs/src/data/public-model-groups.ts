import models from './public-models.json';

const usedIds = new Set<string>();

export const publicModelGroups = Object.entries(Object.groupBy(models, (model) => model.developer))
  .sort(([a], [b]) => a.localeCompare(b))
  .map(([developer, entries]) => {
    const slug = developer.normalize('NFKC').toLowerCase()
      .replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '');
    const prefix = `developer-${slug || 'section'}`;
    let id = prefix;
    for (let suffix = 2; usedIds.has(id); suffix += 1) {
      id = `${prefix}-${suffix}`;
    }
    usedIds.add(id);
    return { developer, id, models: entries ?? [] };
  });
