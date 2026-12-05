import models from './public-models.json';

type PublicModel = (typeof models)[number];

function groupSections<T>(entries: T[], labelOf: (entry: T) => string) {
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

const developerLabels = new Map(models.map(({ developer }) => developer).toSorted().reverse()
  .map((developer) => [developer.toLowerCase(), developer] as const));
const developerLabel = (name: string) => developerLabels.get(name.toLowerCase()) ?? name;

export const publicModelGroups = groupSections(models, (model) => developerLabel(model.developer))
  .map(({ label: developer, slug, models }) => ({
    developer,
    slug,
    id: `developer-${slug}`,
    families: groupSections(models, (model) => model.family).map(({ label, slug, models }) => ({
      name: label,
      id: `family-${slug}`,
      models,
    })),
  }));

type HuggingFaceMapping = Pick<PublicModel, 'id' | 'entry' | 'source' | 'family'>;

const publisher = (id: string) => id.split('/')[0];
const providerLabels = new Map(models.map(({ id, developer }) => [publisher(id), developerLabel(developer)]));
const mappings = models.flatMap(({ id, aliases, entry, source, family }) =>
  [id, ...(aliases ?? [])].map((modelId) => ({
    id: modelId, entry, source, family, isAlias: modelId !== id,
    provider: providerLabels.get(publisher(modelId)) ?? publisher(modelId),
  })),
);

export const huggingFaceProviders = groupSections(mappings, ({ provider }) => provider)
  .map(({ label: name, slug, models }) => {
    const aliasCount = models.filter(({ isAlias }) => isAlias).length;
    return {
      name,
      slug,
      mappedCount: models.length,
      directCount: models.length - aliasCount,
      aliasCount,
      families: groupSections(models, ({ family }) => family).map(({ label, slug, models }) => ({
        name: label,
        id: `family-${slug}`,
        mappings: models,
      })),
    };
  });

export type { HuggingFaceMapping };
