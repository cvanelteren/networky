import { readFileSync, readdirSync, existsSync } from 'node:fs'
import { strict as assert } from 'node:assert'

const banned =
  /[\u00b7\u2022\u25cf\u2219\u22c5\u30fb\u2190-\u21ff\u27f0-\u27ff]|&(?:middot|bull|rarr|nearr);|&#(?:183|8226|9679|8729|8594|8599);|\b(?:GPU|CPU|Threadripper|EPYC|Core i[3579]|i[3579]-\d{4,}\w*|GTX ?\d+|Apple M\d|\d+ ?Gi?B (?:of )?(?:RAM|memory)|GeForce|Ryzen|NVIDIA|Radeon|Intel Core|Xeon|RTX\s?\d+|GHz)\b/i
const kicker = /(?:class|id)=["'][^"']*\b(?:kicker|eyebrow)\b|text-transform\s*:\s*uppercase/i
const privateData =
  /\bper[t]urb|\/(?:home|Users)\/[\w.-]+\/|\b\d+[- ](?:cores|threads|core (?:processor|chip))\b|\b(?:hostname|host name|machine id)\s*[:=]/i
// The canvas is slate navy. These are the brown surfaces it replaced.
const brownSurface =
  /#(?:110e0c|120e0c|130f0d|14100d|181310|191411|1f1814|201813|241c17|2c1e13|30251e|332720|4b3a30)\b|rgba?\((?:17, ?14, ?12|20, ?16, ?13|19, ?15, ?16)\b/i
const styleViolations =
  /border-(?:left|inline-start)\s*:|inset\s+[2-9]px\s+0(?:px)?\s+0|#the[m]e\b|data-theme\s*=\s*['"]?light|prefers-color-sche[m]e|(?:github|shiki)-li[g]ht|\bcolor-scheme\s*:\s*light|pypi\.org\/project\/networky/i
let scanned = 0
function scan(path) {
  const source = readFileSync(path, 'utf8')
  // npm lists compatible platforms for each optional binary in its lockfile.
  const data = path === './package-lock.json' ? source.replaceAll('"cpu":', '') : source
  for (const pattern of [banned, kicker, privateData, styleViolations, brownSurface]) {
    const match = data.match(pattern)
    if (match) assert.fail(path + ' contains ' + match[0].slice(0, 90))
  }
  scanned++
}
function scanTree(root) {
  for (const file of readdirSync(root, { withFileTypes: true })) {
    const path = root + '/' + file.name
    if (file.isDirectory()) {
      if (
        !['node_modules', 'target', '.git', '.astro', '.cache', '.qa-screenshots'].includes(
          file.name,
        )
      )
        scanTree(path)
    } else if (
      file.isFile() &&
      path !== './scripts/check-site.mjs' &&
      /\.(?:html|astro|js|mjs|ts|css|md|json|txt|svg|py|rs|lean|toml)$/.test(file.name)
    ) {
      scan(path)
    }
  }
}
scanTree('.')
console.log({
  scanned,
  unicodeDots: 0,
  rawArrows: 0,
  privateData: 0,
  hardwareSpecs: 0,
  kickers: 0,
  styleViolations: 0,
})

const mainLinks = ['getting-started', 'layouts', 'centrality', 'cookbook', 'benchmarks', 'api']
const footerLinks = [
  ...mainLinks,
  'how-about',
  'architecture',
  'migration',
  'ai-policy',
]
const files = new Set(readdirSync('dist', { recursive: true }))
const pages = [...files].filter((f) => f.endsWith('.html'))
for (const slug of footerLinks) assert(files.has(slug + '/index.html'), 'missing route ' + slug)
const read = (f) => readFileSync('dist/' + f, 'utf8')
const anchors = new Map()
const references = []
const origin = 'https://networky.test'
let symbols = 0,
  blocks = 0,
  links = 0,
  assets = 0
for (const file of pages) {
  const html = read(file)
  if (!file.startsWith('insights/'))
    assert(!html.includes('/insights/'), file + ' links to a hidden guide')
  anchors.set(file, new Set(Array.from(html.matchAll(/\sid="([^"]+)"/g), (m) => m[1])))
  for (const [, tag, value] of html.matchAll(
    /<(a|img|link|script|source)\b[^>]*?\s(?:href|src)="([^"]+)"/gi,
  )) {
    references.push({ file, value, tag })
  }
  assert(html.includes('href="/favicon.svg"') && html.includes('property="og:image"'), file)
  assert(html.includes('data-theme="dark"') && !html.includes('id="theme"'), file)
  const header = html.match(/<header class="plt-h(?:eader|ero)"[^>]*>[^]*?<\/header>/)?.[0]
  const footer = html.match(/<footer class="plt-(?:footer|closing)"[^>]*>[^]*?<\/footer>/)?.[0]
  for (const slug of mainLinks)
    assert(header?.includes('href="/' + slug + '/"'), file + ' missing nav ' + slug)
  for (const slug of footerLinks)
    assert(footer?.includes('href="/' + slug + '/"'), file + ' missing footer ' + slug)
  for (const href of [
    'https://github.com/cvanelteren/networky',
    'https://crates.io/crates/networky-rs',
    'https://docs.rs/networky-rs',
    '/llms.txt',
  ])
    assert(footer?.includes('href="' + href + '"'), file + ' missing project link ' + href)
  let count = 0
  for (const [pre] of html.matchAll(/<pre\b[^>]*>[\s\S]*?<\/pre>/g)) {
    // Shiki runs two ways: our highlighter writes --shiki-dark, Astro's <Code> writes colors.
    const themed = /<pre class="[^"]*networky-dark[^"]*astro-code/.test(pre)
      ? /<span style="[^"]*--shiki-dark:/
      : /<pre class="astro-code github-dark-dimmed/.test(pre) && /<span style="color:#[0-9A-F]{6}/i
    assert(themed && themed.test(pre), file + ' plain block')
    count++
  }
  assert.equal(count, (html.match(/<pre\b/g) ?? []).length, file + ' unclosed block')
  blocks += count
  if (/^api\/[^/]+\/index\.html$/.test(file)) {
    assert(count >= 3, file + ' missing example')
    symbols++
  }
}
for (const [, value] of read('llms.txt').matchAll(/\]\((\/[^)]+)\)/g)) {
  references.push({ file: 'llms.txt', value, tag: 'a' })
}
for (const { file, value, tag } of references) {
  const url = new URL(value.replaceAll('&amp;', '&'), origin + '/' + file)
  if (url.origin !== origin) continue
  const path =
    decodeURIComponent(url.pathname.slice(1)) + (url.pathname.endsWith('/') ? 'index.html' : '')
  assert(files.has(path), file + ' missing ' + value)
  if (url.hash)
    assert(
      anchors.get(path)?.has(decodeURIComponent(url.hash.slice(1))),
      file + ' missing anchor ' + value,
    )
  if (tag === 'a') links++
  else assets++
}
assert.equal(symbols, 896)
assert(pages.length >= 919)
const explorer = read('api/index.html')
const count = (pattern) => (explorer.match(pattern) ?? []).length
assert.equal(count(/ data-non-level="/g), 8)
assert.equal(count(/ data-open-cluster="/g), 7)
assert.equal(count(/<a\b[^>]*href="\/[^"]+"[^>]*class="plt-non-leaf\b/g), 97)
// Seven symbols open a guide. The rest open their own API page.
assert.equal(count(/<a\b[^>]*href="\/api\/[^/"]+\/"[^>]*class="plt-non-leaf\b/g), 90)
assert.equal(count(/<div\b[^>]*\sdata-api-row[\s>=]/g), 896)
console.log({ pages: pages.length, symbols, blocks, links, assets, broken: 0 })
const source = process.env.NETWORKY_SHOWCASE ?? '../data/showcase_graphs.json'
if (existsSync(source)) {
  const sourceData = JSON.parse(readFileSync(source, 'utf8'))
  // Attribute order and whitespace vary between Astro versions.
  const extract = (file, id) => {
    const scripts = [...read(file).matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)]
    const data = scripts.find(
      ([, attrs]) => attrs.match(/\bid\s*=\s*["']([^"']+)["']/i)?.[1] === id,
    )
    assert(data, file + ' missing JSON payload #' + id)
    return JSON.parse(data[2])
  }
  const atlas = extract('layouts/index.html', 'graphs')
  const home = extract('index.html', 'graphs')
  const events = extract('index.html', 'events')
  const canonical = (obj) =>
    JSON.stringify(obj, (_k, v) => (typeof v === 'number' ? +v.toPrecision(10) : v))
  let layouts = 0
  for (const network of sourceData.networks) {
    const find = (graphs) => graphs.find((g) => canonical(g.edges) === canonical(network.edges))
    const graph = find(atlas)
    assert(graph, network.id)
    for (const [key, p] of Object.entries(graph.positions)) {
      if (key === 'seed7') continue
      const alias = key.replace('spectral_layout_2d', 'spectral').replace('_layout', '')
      assert(canonical(p) === canonical(network.layouts[alias].positions), network.id + ' ' + key)
      layouts++
    }
    const lens = find(home)
    assert(lens, network.id + ' landing page')
    for (const [key, p] of Object.entries(lens.positions))
      assert(canonical(p) === canonical(network.layouts[key].positions), network.id + ' ' + key)
  }
  assert.equal(layouts, 216)
  assert.equal(events.length, 2)
  for (const [i, event] of sourceData.hypergraphs.entries()) {
    assert.equal(canonical(event.hyperedges), canonical(events[i].members))
    assert.equal(canonical(event.layout.node_positions), canonical(events[i].positions.incidence))
    assert.equal(canonical(event.layout.hyperedge_positions), canonical(events[i].positions.events))
  }
  console.log({ layouts, networks: home.length, hypergraphs: events.length })
}
