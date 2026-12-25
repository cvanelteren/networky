import model from '../data/hero.json'

const $ = (q) => document.querySelector(q),
  all = (q) => [...document.querySelectorAll(q)]
const metricNames = ['Degree', 'Betweenness', 'Closeness', 'Eigenvector', 'PageRank']
const layoutNames = ['Force', 'Stress', 'Spectral', 'Community', 'Circular']
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
const css = (name) =>
  getComputedStyle(document.documentElement)
    .getPropertyValue('--' + name)
    .trim()
const clamp = (v, a, b) => Math.max(a, Math.min(v, b))
// Plotato's plot palette
const colors = ['#5ec2b0', '#ebb04d', '#8ab4f8', '#e87d4b', '#9ec165', '#b98ad6', '#d4d7d4', '#e0829d']
for (const [id, names] of [
  ['layouts', layoutNames],
  ['metrics', metricNames],
]) {
  $('#' + id).innerHTML = names
    .map(
      (n, k) =>
        '<button type="button" class="plt-stage-pill" data-' +
        (id === 'layouts' ? 'layout' : 'metric') +
        '="' +
        k +
        '">' +
        n +
        '</button>',
    )
    .join('')
}

const canvas = $('#graph'),
  ctx = canvas.getContext('2d'),
  notes = all('.note')
const { edges, groups, scores, layouts } = model
const ranks = scores.map((s) => s.map((x) => 1 + s.reduce((a, b) => a + (b > x), 0)))
const leaders = ranks.map((r) => r.indexOf(1))
const sizes = scores.map((s, k) => {
  const min = Math.min(...s),
    range = Math.max(...s) - min
  return s.map((x) => 2.45 + 12 * ((x - min) / range) ** [0.78, 0.65, 1.8, 0.5, 0.75][k])
})
const batches = Array.from({ length: 9 }, () => [])
for (const [a, b] of edges) batches[groups[a] === groups[b] ? groups[a] : 8].push([a, b])
let layout = 1,
  metric = 0,
  selected = -1,
  hover = -1,
  w,
  h,
  frame = 0,
  points,
  labels,
  targets
const ink = css('dim'),
  outline = css('stage'),
  halo = [css('teal'), css('accent')]
function coordinates() {
  const small = w < 520,
    pad = small ? 18 : 32
  let W = w - pad * 2,
    H = h - (small ? 64 : 76)
  if (layout === 4) W = H = Math.min(W, H)
  const factor = Math.min(1.25, w / 720, h / 434) * (layout === 4 ? 0.64 : 1)
  return layouts[layout].map(([x, y], i) => [
    w / 2 + (x - 0.5) * W,
    h / 2 + (y - 0.5) * H,
    sizes[metric][i] * factor,
  ])
}
// Reject crossing leaders when a clear alternative is available.
function crosses(a, b, c, d) {
  const side = (p, q, r) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
  return side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0
}
// Prefer nearby free space and keep both labels clear of nodes and one another.
function place(P, k, other) {
  const [x, y, r] = P[targets[k]],
    W = notes[k].offsetWidth,
    H = notes[k].offsetHeight
  let best = Infinity,
    position
  for (let d = 40; d < Math.max(w, h); d += 24) {
    if (d > best + W + H) break
    for (let i = 0; i < 24; i++) {
      const X = clamp(x + d * Math.cos((i * Math.PI) / 12) - W / 2, 7, w - W - 7)
      const Y = clamp(y + d * Math.sin((i * Math.PI) / 12) - H / 2, 7, h - H - 7)
      const dx = clamp(x, X, X + W) - x,
        dy = clamp(y, Y, Y + H) - y
      let cost = Math.hypot(dx, dy)
      if (cost < r + (w < 520 ? 14 : 28)) continue
      if (other && Math.abs(X - other[0]) < W + 12 && Math.abs(Y - other[1]) < H + 12) continue
      if (k === 0 ? Y > y : Y < y) cost += 16
      if (other) {
        const p = P[targets[0]]
        const to = [
          clamp(p[0], other[0] + 5, other[0] + notes[0].offsetWidth - 5),
          clamp(p[1], other[1] + 5, other[1] + notes[0].offsetHeight - 5),
        ]
        if (crosses(p, to, [x, y], [x + dx, y + dy])) cost += 1300
      }
      for (const [a, b, R] of P) {
        const gap = R + 4
        if (a > X - gap && a < X + W + gap && b > Y - gap && b < Y + H + gap) cost += 190
        const t = ((a - x) * dx + (b - y) * dy) / (dx * dx + dy * dy)
        if (t > 0.06 && t < 1 && Math.abs((a - x) * dy - (b - y) * dx) < gap * Math.hypot(dx, dy))
          cost += 14
        if (cost >= best) break
      }
      if (cost < best) {
        best = cost
        position = [X, Y]
      }
    }
  }
  return position || [7, k ? h - H - 7 : 7]
}
function disk(x, y, r, fill, border, line) {
  ctx.beginPath()
  ctx.arc(x, y, r, 0, Math.PI * 2)
  if (fill) {
    ctx.fillStyle = fill
    ctx.fill()
  }
  if (border) {
    ctx.lineWidth = line
    ctx.strokeStyle = border
    ctx.stroke()
  }
}
function paint() {
  ctx.clearRect(0, 0, w, h)
  const mobile = w < 520
  batches.forEach((batch, j) => {
    ctx.strokeStyle = j === 8 ? ink : colors[j]
    ctx.globalAlpha = j === 8 ? 0.35 : 0.4
    ctx.lineWidth = mobile ? 0.55 : 0.86
    ctx.beginPath()
    for (const [a, b] of batch) {
      ctx.moveTo(points[a][0], points[a][1])
      ctx.lineTo(points[b][0], points[b][1])
    }
    ctx.stroke()
  })
  ctx.globalAlpha = 1
  for (let i = points.length - 1; i >= 0; i--)
    disk(...points[i], colors[groups[i]], outline, mobile ? 0.5 : 0.95)
  targets.forEach((id, k) => {
    const note = notes[k],
      [X, Y] = labels[k],
      [x, y, r] = points[id],
      W = note.offsetWidth,
      H = note.offsetHeight
    const ax = clamp(x, X + 5, X + W - 5),
      ay = clamp(y, Y + 5, Y + H - 5)
    note.style.transform = 'translate(' + Math.round(X) + 'px,' + Math.round(Y) + 'px)'
    ctx.beginPath()
    ctx.moveTo(x, y)
    ctx.lineTo(ax, ay)
    ctx.strokeStyle = outline
    ctx.lineWidth = mobile ? 2.4 : 3.6
    ctx.stroke()
    ctx.strokeStyle = halo[k]
    ctx.lineWidth = mobile ? 0.95 : 1.45
    ctx.stroke()
    disk(x, y, r + (mobile ? 2.2 : 3.6), outline, halo[k], mobile ? 1.2 : 1.7)
    disk(x, y, r, colors[groups[id]])
  })
  if (hover >= 0) {
    const [x, y, r] = points[hover]
    disk(x, y, r + 3, null, ink, 1.5)
  }
}
function scoreText(n) {
  return metric ? scores[metric][n].toFixed(4) : scores[0][n] + ' links'
}
function show(animate = true) {
  cancelAnimationFrame(frame)
  hover = -1
  $('.hint').hidden = true
  all('[data-layout]').forEach((el, k) => el.setAttribute('aria-pressed', k === layout))
  all('[data-metric]').forEach((el, k) => el.setAttribute('aria-pressed', k === metric))
  const leader = leaders[metric]
  targets = [leader, selected >= 0 && selected !== leader ? selected : leader === 181 ? 0 : 181]
  notes.forEach((note, k) => {
    const id = targets[k]
    note.innerHTML =
      '<b>Node ' + id + ' &mdash; #' + ranks[metric][id] + '</b><span>' + scoreText(id) + '</span>'
    note.setAttribute(
      'aria-label',
      'Node ' + id + ', ' + metricNames[metric] + ' rank ' + ranks[metric][id] + ', ' + scoreText(id),
    )
  })
  const P = coordinates(),
    L = [place(P, 0)]
  L.push(place(P, 1, L[0]))
  if (!animate || reduced.matches || !points) {
    points = P
    labels = L
    paint()
    return
  }
  const from = points,
    prior = labels,
    start = performance.now()
  function tick(now) {
    const u = clamp((now - start) / 650, 0, 1),
      t = u * u * (3 - 2 * u)
    points = P.map(([x, y, r], i) => [
      from[i][0] + (x - from[i][0]) * t,
      from[i][1] + (y - from[i][1]) * t,
      from[i][2] + (r - from[i][2]) * t,
    ])
    labels = L.map(([x, y], i) => [
      prior[i][0] + (x - prior[i][0]) * t,
      prior[i][1] + (y - prior[i][1]) * t,
    ])
    paint()
    if (u < 1) frame = requestAnimationFrame(tick)
  }
  frame = requestAnimationFrame(tick)
}
function resize() {
  const box = canvas.getBoundingClientRect()
  w = box.width
  h = box.height
  const d = Math.min(devicePixelRatio, 2)
  canvas.width = Math.round(w * d)
  canvas.height = Math.round(h * d)
  ctx.setTransform(d, 0, 0, d, 0, 0)
  show(false)
}
function nearest(e) {
  const box = canvas.getBoundingClientRect(),
    x = e.clientX - box.left,
    y = e.clientY - box.top
  let best = 8,
    n = -1
  points.forEach(([a, b, r], i) => {
    const d = Math.hypot(x - a, y - b) - r
    if (d < best) {
      best = d
      n = i
    }
  })
  return n
}
canvas.onpointermove = (e) => {
  if (e.pointerType === 'touch') return
  const n = nearest(e)
  if (n === hover) return
  hover = n
  const tip = $('.hint')
  tip.hidden = n < 0 || targets.includes(n)
  if (!tip.hidden) {
    tip.textContent = 'Node ' + n + ' — #' + ranks[metric][n] + ' / ' + scoreText(n)
    tip.style.transform =
      'translate(' +
      clamp(points[n][0] + 10, 4, w - tip.offsetWidth - 5) +
      'px,' +
      Math.max(4, points[n][1] - 44) +
      'px)'
  }
  paint()
}
canvas.onpointerleave = () => {
  hover = -1
  $('.hint').hidden = true
  paint()
}
canvas.onclick = (e) => {
  const n = nearest(e)
  selected = n === selected ? -1 : n
  show(false)
}
canvas.onkeydown = (e) => {
  if (e.key === 'Escape') selected = -1
  else if (['ArrowRight', 'ArrowLeft'].includes(e.key)) {
    e.preventDefault()
    selected = (selected + (e.key === 'ArrowRight' ? 1 : -1) + 400) % 400
  } else return
  show(false)
}
all('[data-layout]').forEach(
  (b, k) =>
    (b.onclick = () => {
      layout = k
      show()
    }),
)
all('[data-metric]').forEach(
  (b, k) =>
    (b.onclick = () => {
      metric = k
      show()
    }),
)
resize()
new ResizeObserver(resize).observe(canvas)
document.fonts.ready.then(resize)

// All 24 panels use the same Rust-exported Karate Club network.
const networks = new Map(JSON.parse($('#graphs').textContent).map((g) => [g.id, g]))
const karate = networks.get('karate')
const galleryLayouts = [
  ['force_atlas2', 'ForceAtlas2'],
  ['community', 'Community'],
  ['circular', 'Circular'],
  ['hive_plot', 'Hive plot'],
  ['fruchterman_reingold', 'Fruchterman-Reingold'],
  ['community_ring', 'Community ring'],
  ['spiral', 'Spiral'],
  ['arc', 'Arc'],
  ['multilevel', 'Multilevel'],
  ['stress_sgd', 'Stress SGD'],
  ['concentric', 'Concentric'],
  ['onion_shell', 'Onion shell'],
  ['pivot_mds', 'PivotMDS'],
  ['spectral', 'Spectral'],
  ['radial_tree', 'Radial tree'],
  ['hyperbolic_poincare', 'Hyperbolic'],
  ['bipartite', 'Bipartite'],
  ['multipartite', 'Multipartite'],
  ['sugiyama', 'Sugiyama'],
  ['force_atlas2_3d', 'ForceAtlas2 3D'],
  ['fruchterman_reingold_3d', 'Fruchterman-Reingold 3D'],
  ['stress_sgd_3d', 'Stress SGD 3D'],
  ['pivot_mds_3d', 'PivotMDS 3D'],
  ['spectral_3d', 'Spectral 3D'],
].map(([id, name]) => ({ id, name, points: karate.positions[id] }))
const communityExamples = [
  ['sbm', 'Block model'],
  ['small', 'Small world'],
  ['scale', 'Scale-free graph'],
  ['grid', 'Square lattice'],
].map(([id, name]) => {
  const g = networks.get(id)
  return { ...g, name, coords: g.positions.stress_sgd }
})
function dot(x, y, r, c) {
  return (
    '<circle cx="' +
    x +
    '" cy="' +
    y +
    '" r="' +
    r +
    '" fill="' +
    c +
    '" stroke="var(--plate)" stroke-width=".8"/>'
  )
}
function network(index, byBetweenness = false) {
  const { id, points: coords } = galleryLayouts[index],
    arc = id === 'arc'
  const p = coords.map(([x, y, z = 0]) => [x - 0.48 * z, y + 0.33 * z])
  const xs = p.map((a) => a[0]),
    ys = p.map((a) => a[1])
  const x0 = Math.min(...xs),
    y0 = Math.min(...ys),
    dx = Math.max(...xs) - x0,
    dy = Math.max(...ys) - y0
  const scale = Math.min(210 / dx, 154 / dy)
  const pos = p.map(([x, y]) => [
    120 + (x - x0 - dx / 2) * scale,
    arc ? 147 : 92 - (y - y0 - dy / 2) * scale,
  ])
  let out = '<svg viewBox="0 0 240 184" aria-hidden="true">'
  karate.edges.forEach(([a, b]) => {
    const [x, y] = pos[a],
      [X, Y] = pos[b]
    out +=
      '<path d="M' +
      [x, y] +
      (arc ? ' Q' + [(x + X) / 2, 145 - Math.abs(X - x) * 1.22] + ' ' : ' L') +
      [X, Y] +
      '" stroke="' +
      (karate.groups[a] === karate.groups[b] ? colors[karate.groups[a]] : 'var(--dim)') +
      '" stroke-opacity=".62" stroke-width=".95" fill="none"/>'
  })
  pos.forEach(
    ([x, y], j) =>
      (out += dot(
        x,
        y,
        byBetweenness
          ? 3.1 + 12 * Math.sqrt(karate.betweenness[j])
          : arc
            ? 2.9
            : 3.25 + karate.degree[j] * 0.27,
        colors[karate.groups[j]],
      )),
  )
  return out + '</svg>'
}
function mini(k) {
  const groups = [
    [
      [77, 52],
      [41, 19],
      [32, 65],
      [85, 14],
      [122, 32],
      [114, 83],
      [71, 92],
      [145, 73],
    ],
    [
      [22, 52],
      [44, 23],
      [48, 80],
      [82, 51],
      [115, 23],
      [119, 79],
      [144, 47],
    ],
    [
      [83, 50],
      [48, 37],
      [17, 54],
      [38, 85],
      [81, 13],
      [117, 35],
      [147, 18],
      [117, 78],
      [147, 90],
      [72, 90],
    ],
    [
      [83, 50],
      [42, 50],
      [18, 26],
      [18, 78],
      [39, 12],
      [44, 89],
      [124, 48],
      [145, 18],
      [152, 68],
      [114, 84],
    ],
    [
      [82, 54],
      [43, 19],
      [19, 60],
      [55, 88],
      [117, 87],
      [145, 51],
      [119, 17],
    ],
    [
      [82, 24],
      [52, 50],
      [82, 80],
      [112, 50],
      [18, 22],
      [22, 86],
      [146, 20],
      [142, 86],
    ],
  ][k]
  const E = [
    '01 02 03 04 05 06 12 34 47 57',
    '01 12 20 23 34 45 56 64',
    '01 12 13 04 05 56 07 78 09',
    '01 12 13 14 15 06 67 68 69',
    '10 20 30 04 50 60 21 32 45 56',
    '01 12 23 30 02 13 14 25 36 37',
  ][k]
  const active = [0, 3, 0, 0, 0, -1][k]
  let out = '<svg viewBox="0 0 164 106" aria-hidden="true">'
  for (const [a, b] of E.split(' ')) {
    const [x, y] = groups[a],
      [X, Y] = groups[b]
    const hot = +a === active || +b === active || k === 2
    out +=
      '<path d="M' +
      [x, y] +
      ' L' +
      [X, Y] +
      '" fill="none" stroke="' +
      (hot ? 'var(--teal)' : 'var(--dim)') +
      '" stroke-width="' +
      (hot ? 1.8 : 1.3) +
      '" opacity=".8"/>'
    if (k === 4) {
      const angle = (Math.atan2(Y - y, X - x) * 180) / Math.PI
      out +=
        '<path d="M-5 -3 0 0 -5 3" fill="none" stroke="var(--teal)" stroke-width="2" transform="translate(' +
        [(x + X) / 2, (y + Y) / 2] +
        ')rotate(' +
        angle +
        ')"/>'
    }
  }
  groups.forEach(
    ([x, y], i) =>
      (out += dot(
        x,
        y,
        i === active ? 9 : (k === 3 && [1, 6].includes(i)) || (k === 5 && i < 4) ? 8 : 4.8,
        i === active
          ? 'var(--amber)'
          : k === 5 && i < 4
            ? 'var(--amber)'
            : k === 2 && [2, 3, 6, 8].includes(i)
            ? 'var(--dim)'
            : 'var(--teal)',
      )),
  )
  return out + '</svg>'
}
// Icons for the centrality cards. The first five cards open the measure on the 400-node graph.
all('[data-measure]').forEach((well) => (well.innerHTML = mini(+well.dataset.measure)))
all('[data-example]').forEach(
  (a) =>
    (a.onclick = () => {
      if (a.hash === location.hash) example()
    }),
)
// Bookmarkable examples share the same interactive canvas.
function example() {
  const k = metricNames.findIndex((name) => '#example-' + name.toLowerCase() === location.hash)
  if (k < 0) return
  metric = k
  selected = -1
  show()
  $('#explorer').scrollIntoView({ block: 'center' })
}
window.addEventListener('hashchange', example)
// The showcase uses exported coordinates, scores, memberships and hyperedges.
const track = $('#showcase'),
  toggle = $('#autoplay')
const svgOpen = '<svg viewBox="0 0 240 184" aria-hidden="true">'
function fit(coords) {
  const xs = coords.map((p) => p[0]),
    ys = coords.map((p) => p[1])
  const x = Math.min(...xs),
    y = Math.min(...ys),
    dx = Math.max(...xs) - x,
    dy = Math.max(...ys) - y
  const factor = Math.min(210 / dx, 154 / dy)
  return coords.map(([u, v]) => [120 + (u - x - dx / 2) * factor, 92 - (v - y - dy / 2) * factor])
}
function segment(a, b, c, opacity = 0.6, width = 1) {
  return (
    '<path d="M' +
    a +
    'L' +
    b +
    '" fill="none" stroke="' +
    c +
    '" stroke-width="' +
    width +
    '" stroke-opacity="' +
    opacity +
    '"/>'
  )
}
function rankCard(metric) {
  const f = networks.get('florence'),
    points = fit(f.positions.stress_sgd),
    score = f.scores[metric.toLowerCase()]
  const rank = score.map((x) => 1 + score.filter((y) => y > x).length)
  const leaders = rank
    .map((r, i) => [r, i])
    .filter(([r]) => r <= 3)
    .sort((a, b) => a[0] - b[0])
  const art =
    svgOpen +
    f.edges.map(([a, b]) => segment(points[a], points[b], ink, 0.6, 1.3)).join('') +
    points
      .map(([x, y], i) => {
        const r = rank[i],
          radius = r <= 3 ? 14 - r : 3.3 + 4 * (1 - r / 15)
        const fill = r <= 3 ? [colors[1], colors[0], colors[2]][r - 1] : '#788f9a'
        return (
          dot(x, y, radius, fill) +
          (r <= 3
            ? '<text x="' +
              x +
              '" y="' +
              (y + 0.6) +
              '" font-family="Inter" font-size="12" font-weight="650" fill="var(--plate)" text-anchor="middle" dominant-baseline="central">' +
              r +
              '</text>'
            : '')
        )
      })
      .join('') +
    '</svg>'
  return {
    name: metric,
    art,
    label: 'Florentine families',
    summary: 'Florentine families — ' + leaders.map(([r, i]) => '#' + r + ' ' + f.names[i]).join(', '),
    detail:
      leaders.map(([r, i]) => '#' + r + ' ' + f.names[i]).join(', ') + '. Equal scores share a rank.',
  }
}
function hyperCards() {
  const {
    positions: { incidence: nodes, events: centres },
    members: triples,
    groups,
    pairs,
  } = JSON.parse($('#events').textContent).find((h) => h.id === 'planted_triples')
  // Adjacent triples share at least one member.
  const line = triples.flatMap((t, i) =>
    triples.flatMap((other, j) => (i < j && other.some((v) => t.includes(v)) ? [[i, j]] : [])),
  )
  const coords = fit(nodes.concat(centres)),
    p = coords.slice(0, nodes.length),
    q = coords.slice(nodes.length)
  const tone = (i) => colors[groups[i]]
  const groupColor = triples.map((t) =>
    t.every((i) => groups[i] === groups[t[0]]) ? tone(t[0]) : colors[3],
  )
  const vertices = p.map(([x, y], i) => dot(x, y, 3.8, tone(i))).join('')
  const faces = triples
    .map(
      (t, i) =>
        '<polygon points="' +
        t.map((j) => p[j].join(',')).join(' ') +
        '" fill="' +
        groupColor[i] +
        '" fill-opacity=".12" stroke="' +
        groupColor[i] +
        '" stroke-opacity=".53" stroke-width=".85"/>',
    )
    .join('')
  const incidence = triples
    .map((t, i) => t.map((v) => segment(p[v], q[i], groupColor[i], 0.6, 0.9)).join(''))
    .join('')
  const diamonds = q
    .map(
      ([x, y], i) =>
        '<path d="M' +
        [x, y - 3.1] +
        'l3.1 3.1-3.1 3.1-3.1-3.1Z" stroke="var(--plate)" fill="' +
        groupColor[i] +
        '"/>',
    )
    .join('')
  const clique = pairs
    .map(([a, b]) => segment(p[a], p[b], groups[a] === groups[b] ? tone(a) : ink))
    .join('')
  const links = line
    .map(([a, b]) =>
      segment(q[a], q[b], groupColor[a] === groupColor[b] ? groupColor[a] : ink, 0.44, 0.9),
    )
    .join('')
  return [
    ['Triples', faces + vertices, 'Each shaded triangle connects three nodes in one interaction.'],
    [
      'Incidence graph',
      incidence + diamonds + vertices,
      'Each diamond represents a triple. Its three links identify the members.',
    ],
    [
      'Clique projection',
      clique + vertices,
      'Two nodes share a link whenever they belong to the same triple.',
    ],
    [
      'Line graph',
      links + q.map(([x, y], i) => dot(x, y, 3.5, groupColor[i])).join(''),
      'Each node represents a triple. Two triples share a link if they have at least one member in common.',
    ],
  ].map(([name, drawing, detail]) => ({
    name,
    art: svgOpen + drawing + '</svg>',
    label: 'Planted triples',
    summary: detail,
    detail,
  }))
}
function communityCard(g) {
  const p = fit(g.coords),
    c = (i) => colors[g.groups[i] % colors.length]
  const art =
    svgOpen +
    g.edges
      .map(([u, v]) =>
        segment(p[u], p[v], c(u) === c(v) ? c(u) : ink, c(u) === c(v) ? 0.54 : 0.32, 0.78),
      )
      .join('') +
    p.map(([x, y], i) => dot(x, y, 2.4 + 0.12 * g.degree[i], c(i))).join('') +
    '</svg>'
  return {
    name: g.name,
    art,
    label: 'Leiden communities',
    summary: 'Leiden found ' + new Set(g.groups).size + ' communities among ' + p.length + ' nodes.',
    detail:
      'Leiden found ' +
      new Set(g.groups).size +
      ' communities among ' +
      p.length +
      ' nodes. Colour indicates community membership.',
  }
}
const sets = [
  galleryLayouts.map((layout, i) => ({
    name: layout.name,
    art: network(i),
    label: 'Zachary’s Karate Club',
    detail: '34 members and 78 ties.',
  })),
  ['Degree', 'Betweenness', 'Eigenvector', 'PageRank'].map(rankCard),
  hyperCards(),
  communityExamples.map(communityCard),
]
const mixed = sets[0].flatMap((card, i) =>
  i < 4 ? [card, sets[1][i], sets[2][i], sets[3][i]] : [card],
)
let items = [],
  step = 0,
  visible = false,
  paused = reduced.matches,
  timer
function openCard(card) {
  $('#detail').textContent = card.name + ' — ' + card.label
  $('#preview').innerHTML = card.art
  $('#description').textContent = card.detail
  $('#card-preview').showModal()
  fitArtwork($('#preview svg'))
  schedule()
}
$('#card-preview button').onclick = () => $('#card-preview').close()
$('#card-preview').onclick = (e) => {
  if (e.target === $('#card-preview')) $('#card-preview').close()
}
$('#card-preview').onclose = () => schedule()
function maxStep() {
  return items.length - 1
}
function count() {
  $('#caption').textContent = step + 1 + ' / ' + items.length
  ;[...track.children].forEach((el, i) => (el.tabIndex = i === step ? 0 : -1))
}
function fitArtwork(svg) {
  const box = svg.getBBox()
  if (box.width && box.height)
    svg.setAttribute('viewBox', [box.x - 7, box.y - 7, box.width + 14, box.height + 14].join(' '))
}
function selectGroup(id) {
  items = id === 'all' ? mixed : sets[+id]
  all('button[data-topic]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.topic === id))
  track.innerHTML = items
    .map(
      (item) =>
        '<button type="button" class="card" aria-label="' +
        item.name +
        ' — ' +
        item.label +
        '" aria-haspopup="dialog"><div class="art">' +
        item.art +
        '</div><div class="slide-copy"><h3>' +
        item.name +
        '</h3><p>' +
        (item.summary || item.label + ' — ' + item.detail) +
        '</p><svg class="icon out" aria-hidden="true" viewBox="0 0 24 24"><path d="M5 19 19 5M6 5h13v13"/></svg></div></button>',
    )
    .join('')
  ;[...track.children].forEach((el, i) => {
    el.onclick = () => openCard(items[i])
    fitArtwork(el.querySelector('.art svg'))
  })
  step = 0
  track.scrollTo({ left: 0, behavior: 'instant' })
  count()
  schedule()
}
function move(direction) {
  const target = step + direction
  step = (target + items.length) % items.length
  track.scrollTo({
    left: track.children[step].offsetLeft,
    behavior: reduced.matches || step !== target ? 'instant' : 'smooth',
  })
  count()
  schedule()
}
function syncPosition() {
  if (!track.children.length) return
  const pitch = track.children[1].offsetLeft
  step = clamp(Math.round(track.scrollLeft / pitch), 0, maxStep())
  count()
  schedule()
}
function schedule() {
  clearTimeout(timer)
  const stopped =
    paused ||
    !visible ||
    document.hidden ||
    $('#card-preview').open ||
    track.matches(':hover,:focus-within') ||
    !maxStep()
  if (!stopped) timer = setTimeout(() => move(1), 5100)
  $('#caption').setAttribute('aria-live', paused ? 'polite' : 'off')
  toggle.textContent = paused ? 'Play' : 'Pause'
  toggle.setAttribute('aria-label', paused ? 'Play gallery' : 'Pause gallery')
}
all('[data-topic]').forEach((b) => (b.onclick = () => selectGroup(b.dataset.topic)))
$('#back').onclick = () => move(-1)
$('#forward').onclick = () => move(1)
toggle.onclick = () => {
  paused = !paused
  schedule()
}
track.addEventListener('keydown', (e) => {
  if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return
  e.preventDefault()
  const i = [...track.children].indexOf(e.target.closest('.card'))
  const target =
    e.key === 'Home'
      ? 0
      : e.key === 'End'
        ? items.length - 1
        : clamp(i + (e.key === 'ArrowRight' ? 1 : -1), 0, items.length - 1)
  track.children[target].focus({ preventScroll: true })
  track.children[target].scrollIntoView({
    block: 'nearest',
    inline: 'nearest',
    behavior: reduced.matches ? 'instant' : 'smooth',
  })
})
track.addEventListener('scrollend', syncPosition)
let scrollTimer
track.addEventListener(
  'scroll',
  () => {
    clearTimeout(timer)
    if (!('onscrollend' in track)) {
      clearTimeout(scrollTimer)
      scrollTimer = setTimeout(syncPosition, 140)
    }
  },
  { passive: true },
)
for (const event of ['pointerenter', 'pointerleave', 'focusin', 'focusout'])
  track.addEventListener(event, () => requestAnimationFrame(schedule))
document.addEventListener('visibilitychange', schedule)
reduced.addEventListener('change', () => {
  paused = reduced.matches
  schedule()
})
new IntersectionObserver(
  ([entry]) => {
    visible = entry.isIntersecting
    schedule()
  },
  { threshold: 0.45 },
).observe(track)
new ResizeObserver(syncPosition).observe(track)
selectGroup('all')
example()
