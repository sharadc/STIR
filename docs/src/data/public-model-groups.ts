import models from './public-models.json';
import quantizedModels from './quantized-models.json';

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

type QuantizedRelease = { id: string; base: string; format: string; formats?: string[]; component?: string };
type HuggingFaceMapping = Pick<PublicModel, 'id' | 'entry' | 'source' | 'family'> & {
  kind: 'direct' | 'alias' | 'quantized';
  provider: string;
  repoType?: 'dataset';
  quantization?: Omit<QuantizedRelease, 'id'>;
};

const publisher = (id: string) => id.split('/')[0];
const providerLabels = new Map(models.map(({ id, developer }) => [publisher(id), developerLabel(developer)]));
const providerOf = (id: string) => providerLabels.get(publisher(id)) ?? publisher(id);
const directAndAliased = models.flatMap(({ id, aliases, entry, source, family, repoType }) =>
  [id, ...(aliases ?? [])].map((modelId): HuggingFaceMapping => ({
    id: modelId, entry, source, family,
    kind: modelId === id ? 'direct' : 'alias',
    provider: providerOf(modelId),
    repoType: modelId === id && repoType === 'dataset' ? repoType : undefined,
  })),
);
const namedBases = new Map(directAndAliased.map((mapping) => [mapping.id, mapping]));
const seen = new Set(namedBases.keys());
const quantized = (quantizedModels as QuantizedRelease[]).map(({ id, base, format, formats, component }): HuggingFaceMapping => {
  const upstream = namedBases.get(base);
  const mapping = namedBases.get(component ?? base);
  if (!upstream || !mapping || seen.has(id)) {
    throw new Error(`Invalid quantized model mapping for ${id} to ${base}`);
  }
  seen.add(id);
  const { entry, source } = mapping;
  return { id, entry, source, family: upstream.family, kind: 'quantized', provider: providerOf(id),
    quantization: { base, format, formats, component } };
});
const mappings = [...directAndAliased, ...quantized];

export const huggingFaceProviders = groupSections(mappings, ({ provider }) => provider)
  .map(({ label: name, slug, models }) => {
    const counts = Object.groupBy(models, ({ kind }) => kind);
    return {
      name,
      slug,
      mappedCount: models.length,
      directCount: counts.direct?.length ?? 0,
      aliasCount: counts.alias?.length ?? 0,
      quantizedCount: counts.quantized?.length ?? 0,
      families: groupSections(models, ({ family }) => family).map(({ label, slug, models }) => ({
        name: label,
        id: `family-${slug}`,
        mappings: models,
      })),
    };
  });

export type { HuggingFaceMapping };
