import { neighbours, type Graph, type Points } from './graph'
export function evaluate(g: Graph) {
  const adj = neighbours(g)
  const distance = adj.map((_, i) => {
    const d = adj.map(() => Infinity),
      q = [i]
    d[i] = 0
    for (const u of q)
      for (const v of adj[u])
        if (!Number.isFinite(d[v])) {
          d[v] = d[u] + 1
          q.push(v)
        }
    return d
  })
  return (p: Points, arc = false) => {
    let sum = 0,
      squares = 0,
      count = 0,
      angle = 360,
      cross = 0
    const side = (a: number, b: number, c: number) =>
      (p[b][0] - p[a][0]) * (p[c][1] - p[a][1]) - (p[b][1] - p[a][1]) * (p[c][0] - p[a][0])
    // Oriented areas scale quadratically. Tie the tolerance to the drawing
    // extent so changing units cannot create crossings on collinear tracks.
    const span = Math.max(
      ...[0, 1].map((k) => {
        const values = p.map((point) => point[k])
        return Math.max(...values) - Math.min(...values)
      }),
    )
    const epsilon = 1e-12 * span ** 2
    const split = (a: number, b: number, c: number, d: number) => {
      const left = side(a, b, c)
      const right = side(a, b, d)
      return (left < -epsilon && right > epsilon) || (left > epsilon && right < -epsilon)
    }
    for (let i = 0; i < p.length; i++) {
      for (let j = 0; j < i; j++) {
        const ratio = Math.hypot(p[i][0] - p[j][0], p[i][1] - p[j][1]) / distance[i][j]
        sum += ratio
        squares += ratio * ratio
        count++
      }
      if (adj[i].length < 2) continue
      const a = adj[i]
        .map((j) => {
          const dx = p[j][0] - p[i][0],
            dy = p[j][1] - p[i][1]
          if (Math.hypot(dx, dy) <= span * 1e-12) angle = 0
          return (Math.atan2(arc ? -1.6 * Math.abs(dx) : dy, dx) * 180) / Math.PI
        })
        .sort((a, b) => a - b)
      angle = Math.min(angle, 360 + a[0] - a[a.length - 1], ...a.slice(1).map((x, i) => x - a[i]))
    }
    for (const [k, [a, b]] of g.edges.entries())
      for (let j = 0; j < k; j++) {
        const [c, d] = g.edges[j]
        if (a === c || a === d || b === c || b === d) continue
        const inside = (i: number) => (p[i][0] - p[a][0]) * (p[i][0] - p[b][0]) < 0
        if (arc ? inside(c) !== inside(d) : split(a, b, c, d) && split(c, d, a, b)) cross++
      }
    const stress = Math.sqrt(Math.max(0, 1 - sum ** 2 / (count * squares || 1)))
    return [stress.toFixed(3), String(cross), angle.toFixed(1) + '°']
  }
}
