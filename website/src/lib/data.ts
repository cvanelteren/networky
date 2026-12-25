import { existsSync, readFileSync } from 'node:fs'
import fixtures from './fixtures.json'
import { indices, neighbours, type Graph, type Points } from './graph'
// The finite atlas uses Rust solutions for iterative methods. Recreate simple
// geometric layouts in TS and check them against the same Rust oracle.
function geometric(g: Graph, key: string): Points {
  const n = g.labels.length
  const polar = (r: number, a: number) => [r * Math.cos(a), r * Math.sin(a)]
  const ids = indices(g),
    degree = g.scores[0],
    tau = 2 * Math.PI
  if (key === 'hive_plot_layout') {
    const byScore = ids.sort((a, b) => degree[a] - degree[b])
    const axes =
      new Set(g.groups).size >= 3
        ? g.groups.map((c) => c % 3)
        : g.groups.map((_, i) => Math.floor((byScore.indexOf(i) * 3) / n))
    const p: Points = []
    for (let a = 0; a < 3; a++) {
      const bucket = byScore.filter((i) => axes[i] === a)
      bucket.forEach((v, i) => {
        p[v] = polar(
          0.22 + 0.78 * (bucket.length === 1 ? 0.5 : i / (bucket.length - 1)),
          (a * tau) / 3 - Math.PI / 2,
        )
      })
    }
    return p
  }
  if (key === 'community_ring_layout') {
    const groups = [...new Set(g.groups)].sort((a, b) => a - b)
    const members = groups.map((c) =>
      ids.filter((i) => g.groups[i] === c).sort((a, b) => degree[b] - degree[a]),
    )
    const links = groups.map(() => groups.map(() => 0))
    for (const [a, b] of g.edges) {
      links[g.groups[a]][g.groups[b]]++
      links[g.groups[b]][g.groups[a]]++
    }
    const gap = groups.length > 1 ? (0.14 * tau) / groups.length : 0,
      step = (tau - gap * groups.length) / n
    const p: Points = []
    let last = -1,
      theta = 0
    while (groups.length) {
      const strength = (c: number) => links[last]?.[c] ?? 0
      groups.sort(
        (a, b) =>
          strength(b) - strength(a) ||
          (strength(a) === 0 ? members[b].length - members[a].length : 0) ||
          a - b,
      )
      last = groups.shift()!
      for (const i of members[last]) {
        p[i] = polar(1, theta)
        theta += step
      }
      theta += gap
    }
    return p
  }
  if (['multipartite_layout', 'bipartite_layout'].includes(key)) {
    const adj = neighbours(g),
      colors: number[] = [0],
      queue = [0]
    for (const i of queue)
      for (const j of adj[i])
        if (colors[j] === undefined) {
          colors[j] = 1 - colors[i]
          queue.push(j)
        }
    const groups =
      key === 'multipartite_layout'
        ? g.groups
        : g.edges.some(([a, b]) => colors[a] === colors[b])
          ? g.groups.map((c) => c % 2)
          : colors
    const cols = [...new Set(groups)]
      .sort((a, b) => a - b)
      .map((c) => ids.filter((i) => groups[i] === c))
    const row: number[] = [],
      p: Points = []
    const update = (col: number[]) => col.forEach((u, i) => (row[u] = (i + 0.5) / col.length))
    cols.forEach(update)
    for (let sweep = 0; sweep < 14; sweep++)
      for (const col of sweep % 2 ? [...cols].reverse() : cols) {
        const mean = (u: number) => {
          const a = adj[u].filter((j) => groups[u] !== groups[j])
          return a.length ? a.reduce((s, j) => s + row[j], 0) / a.length : row[u]
        }
        col.sort((a, b) => mean(a) - mean(b) || a - b)
        update(col)
      }
    const height = Math.max(1, ...cols.map((c) => c.length - 1))
    cols.forEach((col, k) =>
      col.forEach(
        (u, i) =>
          (p[u] = [
            (k - (cols.length - 1) / 2) * 2.2,
            col.length === 1 ? 0 : height * (0.5 - i / (col.length - 1)),
          ]),
      ),
    )
    return p
  }
  if (key === 'radial_tree_layout' || key === 'hyperbolic_poincare_layout') {
    const disk = key.startsWith('hyperbolic')
    const adj = neighbours(g),
      children = adj.map(() => [] as number[]),
      order = [0],
      seen = new Set(order),
      depth = [0]
    for (const i of order)
      for (const j of adj[i])
        if (!seen.has(j)) {
          seen.add(j)
          order.push(j)
          children[i].push(j)
          depth[j] = depth[i] + 1
        }
    const weight: number[] = [],
      p: Points = [],
      step = Math.min(0.85, Math.max(0.28, 3.2 / Math.max(...depth)))
    for (const i of [...order].reverse())
      weight[i] = children[i].reduce((s, c) => s + weight[c], disk ? 1 : 0) || 1
    function place(i: number, start: number, span: number, r: number) {
      p[i] = polar(disk ? Math.min(0.96, Math.tanh(0.5 * step * r)) : r, start + span / 2)
      for (const j of children[i]) {
        const angle = (span * weight[j]) / (weight[i] - (disk ? 1 : 0))
        place(j, start, angle, r + 1)
        start += angle
      }
    }
    place(0, 0, tau, 0)
    return p
  }
  return g.labels.map((_, i) =>
    key === 'arc_layout'
      ? [-1 + (2 * i) / (n - 1), 0]
      : key === 'spiral_layout'
        ? polar(Math.sqrt((i + 1) / n), i * Math.PI * (3 - Math.sqrt(5)))
        : polar(1, (2 * Math.PI * i) / n),
  )
}
export const graphs = fixtures as Graph[]
for (const g of graphs)
  for (const key of [
    'arc_layout',
    'circular_layout',
    'spiral_layout',
    'radial_tree_layout',
    'hyperbolic_poincare_layout',
    'hive_plot_layout',
    'community_ring_layout',
    'bipartite_layout',
    'multipartite_layout',
  ]) {
    const p = geometric(g, key)
    if (p.some((a, i) => a.some((x, k) => Math.abs(x - g.positions[key][i][k]) > 1e-8)))
      throw Error('Layout mismatch ' + g.id + ' ' + key)
    g.positions[key] = p
  }
export interface Hypergraph {
  id: string
  name: string
  node_count: number
  hyperedge_count: number
  labels: string[] | null
  hyperedges: number[][]
  node_scores: { degree: number[] }
  communities: { membership: number[] }
  clique_expansion: { edges: Points }
  layout: { node_positions: Points; hyperedge_positions: Points }
}
export const hypergraphs: Hypergraph[] = []
interface Showcase {
  id: string
  node_count: number
  labels?: string[]
  edges: Points
  layout_root: number
  communities: { membership: number[] }
  node_scores: Record<string, number[]>
  layouts: Record<string, { positions: Points; options: string }>
}
const source = process.env.NETWORKY_SHOWCASE ?? '../data/showcase_graphs.json'
if (existsSync(source)) {
  const file = JSON.parse(readFileSync(source, 'utf8'))
  const lookup: Record<string, string> = {
    karate_club: 'karate',
    florentine_families: 'florence',
    modular_sbm: 'sbm',
    watts_strogatz: 'small',
    barabasi_albert: 'scale',
    lattice: 'grid',
    binary_tree: 'tree',
    erdos_renyi: 'random',
    layered_dag: 'dag',
  }
  for (const h of file.hypergraphs as Hypergraph[]) {
    const valid = (p: Points, n: number) =>
      p.length === n && p.every((a) => a.length === 2 && a.every(Number.isFinite))
    if (
      !valid(h.layout.node_positions, h.node_count) ||
      !valid(h.layout.hyperedge_positions, h.hyperedge_count) ||
      h.hyperedges.length !== h.hyperedge_count ||
      h.hyperedges.some((edge) => edge.some((i) => i < 0 || i >= h.node_count))
    )
      throw Error('Invalid incidence data ' + h.id)
    hypergraphs.push(h)
  }
  for (const item of file.networks as Showcase[]) {
    const id = lookup[item.id]
    if (!id) continue
    const target = graphs.find((g) => g.id === id)
    const positions: Graph['positions'] = {},
      orders: Record<string, string> = {}
    for (const key of Object.keys(fixtures[1].positions)) {
      const alias = key.replace('spectral_layout_2d', 'spectral').replace('_layout', '')
      const { positions: p, options } = item.layouts[alias]
      if (
        p.length !== item.node_count ||
        !p.every((a) => a.length === (key.endsWith('_3d') ? 3 : 2) && a.every(Number.isFinite))
      )
        throw Error('Invalid showcase coordinates ' + id + ' ' + key)
      positions[key] = p
      if (['Degree', 'Spectral'].includes(options)) orders[key] = options
    }
    const next: Graph = {
      id,
      name: target?.name ?? 'Layered DAG',
      positions,
      orders,
      root: item.layout_root,
      edges: item.edges,
      labels: item.labels ?? Array.from({ length: item.node_count }, (_, i) => String(i)),
      groups: item.communities.membership,
      scores: ['degree', 'betweenness', 'closeness', 'eigenvector', 'pagerank'].map(
        (s) => item.node_scores[s],
      ),
    }
    if (target?.positions.seed7) positions.seed7 = target.positions.seed7
    if (target) Object.assign(target, next)
    else graphs.push(next)
  }
}
export function payload(ids: string[], keys?: string[]) {
  return JSON.stringify(
    ids.map((id) => {
      const g = graphs.find((g) => g.id === id)!
      return {
        ...g,
        positions: keys ? Object.fromEntries(keys.map((k) => [k, g.positions[k]])) : g.positions,
      }
    }),
    (_k, v) => (typeof v === 'number' ? +v.toPrecision(10) : v),
  ).replaceAll('<', '\\u003c')
}
