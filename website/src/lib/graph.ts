export type Points = number[][]
export type Graph = {
  root?: number
  orders?: Record<string, string>
  id: string
  name: string
  edges: Points
  labels: string[]
  groups: number[]
  scores: Points
  positions: Record<string, Points>
}
export const palette = ['teal', 'amber', 'rust', 'blue', 'violet', 'accent']
export const ink = (i: number) => 'var(--' + palette[i % palette.length] + ')'
export const indices = (g: Graph) => g.labels.map((_, i) => i)
export const rank = (g: Graph, m: number) => indices(g).sort((a, b) => g.scores[m][b] - g.scores[m][a])
export const readGraphs = (): Graph[] => JSON.parse(document.querySelector('#graphs')!.textContent!)
export const neighbours = (g: Graph) =>
  indices(g).map((i) =>
    g.edges
      .filter((e) => e.includes(i))
      .map(([a, b]) => (i === a ? b : a))
      .sort((a, b) => a - b),
  )
export function fit(p: Points, w = 580, h = 350, pad = 34, angle = 0) {
  const xy = p.map(([x, y, z]) => {
    if (z !== undefined) {
      const t = 0.55 + angle
      return [x * Math.cos(t) + z * Math.sin(t), 0.92 * y + 0.392 * (z * Math.cos(t) - x * Math.sin(t))]
    }
    return [x * Math.cos(angle) - y * Math.sin(angle), x * Math.sin(angle) + y * Math.cos(angle)]
  })
  const ext = [0, 1].map((k) => {
    const v = xy.map((a) => a[k])
    return [Math.min(...v), Math.max(...v)]
  })
  const scale = Math.min(...ext.map(([a, b], k) => ((k ? h : w) - 2 * pad) / Math.max(b - a, 1e-10)))
  return xy.map((a) => a.map((v, k) => (v - (ext[k][0] + ext[k][1]) / 2) * scale + (k ? h : w) / 2))
}
export function triangles(g: Graph) {
  const n = neighbours(g)
  return g.edges.flatMap(([i, j]) =>
    n[i].filter((k) => k > j && n[j].includes(k)).map((k) => [i, j, k]),
  )
}
// Level sets of a Gaussian kernel at node positions. These describe the drawing only.
function contours(p: Points, w: number, h: number) {
  const step = 5,
    n = Math.ceil(w / step) + 1,
    m = Math.ceil(h / step) + 1
  const values = Array.from({ length: m }, (_, j) =>
    Array.from({ length: n }, (_, i) =>
      p.reduce((s, [x, y]) => s + Math.exp(-((x - i * step) ** 2 + (y - j * step) ** 2) / 4600), 0),
    ),
  )
  let path = ''
  for (let j = 1; j < m; j++)
    for (let i = 1; i < n; i++) {
      const v = [values[j - 1][i - 1], values[j - 1][i], values[j][i], values[j][i - 1]]
      const xy = [
        [i - 1, j - 1],
        [i, j - 1],
        [i, j],
        [i - 1, j],
      ]
      const top = Math.max(...v)
      for (let level = 0.32 * Math.ceil(Math.min(...v) / 0.32); level < top; level += 0.32) {
        let start = true
        v.forEach((a, k) => {
          const b = v[(k + 1) % 4]
          if (a > level === b > level) return
          path +=
            (start ? 'M' : 'L') +
            xy[k]
              .map((x, d) =>
                ((x + ((xy[(k + 1) % 4][d] - x) * (level - a)) / (b - a)) * step).toFixed(2),
              )
              .join(',')
          start = !start
        })
      }
    }
  return '<path d="' + path + '" stroke="var(--teal)" fill="none" stroke-width=".76" opacity=".19"/>'
}
interface Drawing {
  w?: number
  h?: number
  size?: number
  score?: number[]
  colors?: number[]
  labels?: number[]
  isolines?: boolean
  hyper?: boolean
  arc?: number
  active?: number
}
export function draw(g: Graph, p: Points, o: Drawing = {}) {
  const {
    w = 580,
    h = 350,
    size = 1,
    score = g.scores[0],
    colors = g.groups,
    labels = [],
    isolines = false,
    hyper = false,
    arc = 0,
    active = -1,
  } = o
  const max = Math.max(...score) || 1
  const scale = size * Math.min(1, Math.sqrt(40 / p.length))
  const related = active >= 0 ? new Set([active, ...neighbours(g)[active]]) : null
  const groups = hyper ? triangles(g) : []
  const hulls = groups
    .map(
      (t, i) =>
        '<polygon points="' +
        t.map((j) => p[j].join(',')).join(' ') +
        '" fill="' +
        ink(i) +
        '" stroke="' +
        ink(i) +
        '" opacity=".21" stroke-width="16" stroke-linejoin="round"/>',
    )
    .join('')
  const edges = g.edges
    .map(([a, b]) => {
      const [x, y] = p[a],
        [u, v] = p[b],
        strong = active === a || active === b
      const d = arc
        ? 'Q' + [(x + u) / 2, (y + v) / 2 - Math.abs(x - u) * 0.8 * arc] + ' ' + [u, v]
        : 'L' + [u, v]
      return (
        '<path class="edge" d="M' +
        [x, y] +
        d +
        '" stroke-width="' +
        (strong ? 3 : 1.55) * Math.sqrt(scale) +
        '" style="' +
        (strong
          ? 'stroke:var(--ink);stroke-opacity:1'
          : related || hyper
            ? 'stroke-opacity:.15'
            : colors[a] === colors[b]
              ? 'stroke:' + ink(colors[a]) + ';stroke-opacity:.73'
              : '') +
        '"/>'
      )
    })
    .join('')
  const nodes = indices(g)
    .sort((a, b) => score[a] - score[b])
    .map((i) => {
      const [x, y] = p[i],
        r = (4.5 + 11.5 * Math.sqrt(score[i] / max)) * scale
      const label = labels.includes(i) && g.labels[i].length <= 2 && r >= 9
      return (
        '<g opacity="' +
        (related && !related.has(i) ? 0.18 : 1) +
        '"><circle data-node="' +
        i +
        '" class="vertex" cx="' +
        x +
        '" cy="' +
        y +
        '" r="' +
        r +
        '" fill="' +
        ink(colors[i]) +
        '" style="stroke-width:' +
        1.8 * scale +
        '"><title>' +
        g.labels[i] +
        ' — degree ' +
        g.scores[0][i] +
        '</title></circle>' +
        (label
          ? '<text class="badge" style="font-size:' +
            Math.min(14, r) +
            'px" pointer-events="none" x="' +
            x +
            '" y="' +
            (y + Math.min(5, r * 0.35)) +
            '" text-anchor="middle">' +
            g.labels[i] +
            '</text>'
          : '') +
        '</g>'
      )
    })
    .join('')
  return (
    '<svg class="graph" role="img" aria-label="' +
    g.name +
    ', ' +
    g.labels.length +
    ' nodes and ' +
    g.edges.length +
    ' edges" viewBox="0 0 ' +
    w +
    ' ' +
    h +
    '">' +
    (isolines ? contours(p, w, h) : '') +
    hulls +
    edges +
    nodes +
    '</svg>'
  )
}
