import { models } from './public-model-groups';

// Most guides follow their source directory. Give cross-cutting tasks a home
// here by guide slug, so a new checkpoint never needs its own catalogue row.
const useCases = [
  { id: 'language-models', label: 'Language models', root: 'llm' },
  {
    id: 'text-analysis', label: 'Text analysis and retrieval',
    guides: [
      'bert', 'clipstral-text', 'clm', 'deberta', 'distilbert-classification', 'dozero', 'electra',
      'embedding-gemma-2', 'fnet', 'gliner2', 'granite-embedding-r2', 'gte', 'harrier-oss-v1-0-6b',
      'harrier-oss-v1-270m', 'harrier-oss-v1-27b', 'iris-content-guard', 'jina-reranker', 'lateon',
      'lateon-hpool-regularized', 'laya', 'lfm25-encoder', 'lfm25-pii', 'lfm25-policy',
      'lfm25-retrieval', 'lighton-denseon', 'medextractor', 'mixedbread-rerank', 'mlateon',
      'mlateon-unsupervised', 'mmbert', 'mpnet', 'nemotron-3-embed', 'neomme-text', 'nomic-embed',
      'pii-tracer', 'privacy-filter', 'qwen3-embedding-0-6b', 'qwen3-embedding-4b',
      'qwen3-embedding-8b', 'sat', 'skill-venus', 'span-marker', 'tencent-r3-embedding-0-6b',
      'tapas', 'trident-text', 'xlm-roberta-qa', 'yuanbao-reranker',
    ],
  },
  {
    id: 'translation', label: 'Translation and summarization',
    guides: [
      'bart', 'hy-mt2', 'hy-mt3', 'longt5', 'm2m100', 'marian', 'mbart', 'mt5', 'north-translate',
      'pegasus', 'versormt',
    ],
  },
  {
    id: 'decisions', label: 'Decisions and routing',
    guides: [
      'artemis-decision', 'd3-decisions', 'dialog-dcn', 'gev-26b-decide', 'hdatf', 'karpo',
      'lemondecider-4b-preview', 'lfm25-router', 'liquid-d1-3b', 'livekit-turn', 'martelo',
      'pplx-decider-early', 'pplx-decider-v1-2', 'pplx-decider-v1-3', 'qwen2-math-rewards',
      'smaug-decisions', 'strands-decider', 'thx-02', 'vlx-decide',
    ],
  },
  { id: 'multimodal', label: 'Multimodal models', root: 'multimodal' },
  { id: 'vision', label: 'Computer vision', root: 'vision' },
  {
    id: 'documents', label: 'Documents and OCR', root: 'documents',
    guides: [
      'datalab-ocr', 'glm-ocr', 'granite-docling-v2', 'granite-docling-v2-500m', 'lightonocr3',
      'minicpm-ocr-10', 'minicpm-ocr-10-dspark', 'ovisocr', 'pix2struct', 'table-transformer', 'teleocr',
    ],
  },
  {
    id: 'audio', label: 'Audio and speech', root: 'audio',
    guides: ['hy-simulmt-audio', 'voxtral-realtime-arabic'],
  },
  {
    id: 'generation', label: 'Image, video and motion generation',
    guides: [
      'cogvideox', 'flux2-vae', 'hy-motion', 'ltx-video', 'minimax-h3-image', 'qwen-image', 'refalign', 'shap-e',
      'stable-diffusion', 'stable-video-diffusion', 'wan',
    ],
  },
  {
    id: 'robotics', label: 'Robotics and control', root: 'robotics',
    guides: ['alpamayo2-edge-answer', 'decision-transformer', 'voice2policy', 'worlddit'],
  },
  { id: 'world', label: 'World models', root: 'world' },
  { id: 'forecasting', label: 'Time series and forecasting', root: 'time_series' },
  { id: 'tabular', label: 'Tabular prediction', root: 'tabular' },
  { id: 'graphs', label: 'Graph prediction', root: 'graph' },
];

const guides = new Map<string, Set<string>>();
for (const { guide, source } of models) {
  const roots = guides.get(guide) ?? new Set<string>();
  roots.add(source.split('/')[0]);
  guides.set(guide, roots);
}

const sections = useCases.map((section) => ({ ...section, paths: [] as string[] }));
for (const [guide, roots] of guides) {
  const category = sections.find(({ guides }) => guides?.includes(guide.replace(/^examples\//, '')))
    ?? sections.find(({ root }) => root === 'multimodal' && roots.has(root))
    ?? sections.find(({ root }) => root && roots.has(root));
  if (!category) throw new Error(`Missing use case for ${guide} in ${[...roots].join(', ')}`);
  category.paths.push(guide);
}

export const modelUseCases = sections.filter(({ paths }) => paths.length > 0);
