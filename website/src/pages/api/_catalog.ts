import rawCatalog from '../../data/api_catalog.json'
import websiteCopy from './_copy.json'
import explorer from './_explorer.json'
import { withBase } from '../../lib/url'

// Keep upstream docstrings intact. A revision only applies to an exact match
// in a prose field. New upstream wording falls back to the source by default.
const revisions = new Map<string, string>(Object.entries(websiteCopy))
const prose = new Set(['desc', 'body_html', 'desc_html', 'note', 'blurb', 'description'])
function displayCopy(key: string, value: unknown) {
  return typeof value === 'string' && prose.has(key) ? revisions.get(value) ?? value : value
}

// The catalog's HTML links to /api/ from the root, so move those links under the site base.
const catalog: typeof rawCatalog = JSON.parse(
  JSON.stringify(rawCatalog, displayCopy).replaceAll('href=\\"/api/', `href=\\"${withBase('/api/')}`),
)

export type Entry = (typeof catalog.symbols)[number]

export const { counts, domains } = catalog
export const crates = catalog.package.crates
export const symbols = catalog.symbols
export const bySlug = new Map(symbols.map((entry) => [entry.slug, entry]))
export const pick = (slugs: string[]) => slugs.map((slug) => bySlug.get(slug)!)
export const label = (lang: string) => (lang === 'rust' ? 'Rust' : 'Python')

/** Domain names short enough for a row of filters. */
export const shortTitles: Record<string, string> = {
  core: 'Core',
  centrality: 'Centrality',
  community: 'Communities',
  layout: 'Layouts',
  hyper: 'Hypergraphs',
  io: 'File formats',
}

export const groupId = (domain: string, group: string) =>
  `${domain}-${group.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`

// The catalog records some pairs on one side only, so read them in both directions.
const reverse = new Map<string, string[]>()
for (const entry of symbols)
  for (const slug of entry.counterparts)
    reverse.set(slug, [...(reverse.get(slug) ?? []), entry.slug])

/** Symbols in the other language that do the same job, best match first. */
export const equivalents = (entry: Entry) =>
  pick([...new Set([...entry.counterparts, ...(reverse.get(entry.slug) ?? [])])])

/** Python first, then Rust. The sort is stable, so catalog order holds within each language. */
export const byLanguage = (entries: Entry[]) =>
  [...entries].sort((a, b) => a.lang.localeCompare(b.lang))

/** The signature on one line, without visibility, attributes or a body. */
export function shortSignature(entry: Entry) {
  let text = entry.signature.replace(/^\s*#\[[^\]]*\]\s*/gm, '')
  if (/ (struct|enum|trait)$/.test(' ' + entry.kind)) text = text.split(/\s*\{/)[0]
  return text
    .replace(/\s+/g, ' ')
    .replace(/([([]) /g, '$1')
    .replace(/,? ([)\]])/g, '$1')
    .replace(/^pub /, '')
    .trim()
}

/** The API networks, with coordinates and pictures written by _explorer.py. */
export const { clusters, links } = explorer
export const thumbs: Record<string, { caption: string; svg: string }> = explorer.thumbs
export const thumbSrc = (name: string) => withBase(`/api/thumbs/${name}.svg`)

/** The picture of a symbol, or of its counterpart in the other language. */
export const thumbOf = (entry: Entry) =>
  [entry, ...equivalents(entry)].map((e) => e.slug).find((slug) => slug in thumbs)

/** Nodes of the API networks that open a page instead of a symbol. */
export const guides: Record<string, { name: string; text: string; href: string }> = {
  'guide-cookbook': {
    name: 'Cookbook',
    text: 'Check a shortest path or test Leiden on a graph with known groups.',
    href: '/cookbook',
  },
  'guide-central': {
    name: 'Centrality guide',
    text: 'Eight definitions of centrality, compared on the same Karate Club network.',
    href: '/centrality',
  },
  'guide-disagree': {
    name: 'Contacts and brokerage',
    text: 'Member 33 has the most contacts. Member 0 lies on more shortest paths.',
    href: '/centrality#compare',
  },
  'guide-atlas': {
    name: 'Layout atlas',
    text: 'Compare 24 layouts on the same graph.',
    href: '/layouts',
  },
  'guide-reading': {
    name: 'Layout methods',
    text: 'Compare layouts for groups and paths.',
    href: '/how-about#layouts',
  },
  'guide-cliques': {
    name: 'Shared guests',
    text: 'Count how many guests two events have in common.',
    href: '/cookbook#meetings',
  },
}
guides['guide-recipes'] = guides['guide-cookbook']

/** The network that shows a symbol, for the breadcrumb of its page. */
export const networkOf = (entry: Entry) =>
  ['Flows and cuts', 'Matchings'].includes(entry.group)
    ? 'paths'
    : entry.domain
