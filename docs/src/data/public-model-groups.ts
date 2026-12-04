import models from './public-models.json';

type PublicModel = (typeof models)[number];

function groupSections(entries: PublicModel[], labelOf: (model: PublicModel) => string) {
  const usedSlugs = new Set<string>();
  return Object.entries(Object.groupBy(entries, labelOf))
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([label, members]) => {
      const stem = label.normalize('NFKC').toLowerCase()
        .replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '') || 'section';
      let slug = stem;
      for (let suffix = 2; usedSlugs.has(slug); suffix += 1) {
        slug = `${stem}-${suffix}`;
      }
      usedSlugs.add(slug);
      return { label, slug, models: members ?? [] };
    });
}

export const publicModelGroups = groupSections(models, (model) => model.developer)
  .map(({ label: developer, slug, models }) => ({
    developer,
    slug,
    id: `developer-${slug}`,
    mappedCount: models.reduce((count, model) => count + 1 + (model.aliases?.length ?? 0), 0),
    families: groupSections(models, (model) => model.family).map(({ label, slug, models }) => ({
      name: label,
      id: `family-${slug}`,
      models,
    })),
  }));

export type { PublicModel };
