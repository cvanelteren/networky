const rows = [
  [
    'force_atlas2',
    'ForceAtlas2',
    'Balances edge attraction against degree-weighted repulsion and gravity.',
    'Repulsion can open gaps in random graphs. Check modularity.',
    'O(t (n log n + m)) typical',
  ],
  [
    'fruchterman_reingold',
    'Fruchterman–Reingold',
    'Cools a spring system toward a preferred spacing between linked nodes.',
    'Cooling can trap a tangled chain.',
    'O(t (n² + m)) direct',
  ],
  [
    'stress_sgd',
    'Stress SGD',
    'Moves pairs toward their shortest-path distances with stochastic gradient updates.',
    'Low average error can hide a distorted bridge.',
    'O(n (n + m) + t n²) exact',
  ],
  [
    'pivot_mds',
    'PivotMDS',
    'Builds a low-dimensional distance map from a set of landmark nodes.',
    'Distant landmarks can obscure local structure.',
    'O(p (n + m) + n p² + p³)',
  ],
  [
    'spectral_layout_2d',
    'Spectral',
    'Uses the first nontrivial eigenvectors of the normalized graph Laplacian, including the Fiedler direction.',
    'Symmetric nodes can overlap at bottlenecks.',
    'O(t (n + m))',
  ],
  [
    'multilevel_layout',
    'Multilevel',
    'Contracts matched nodes, solves a coarse stress problem and refines finer levels with ForceAtlas2.',
    'Coarse matches can hide narrow boundaries.',
    'O(t (n log n + m)) per typical refinement level',
  ],
  [
    'community_layout',
    'Community',
    'Lays out a Leiden community backbone, then arranges members locally.',
    'The partition itself creates gaps between groups.',
    'Leiden + O(n (n + m) + t n²) dense stress bound',
  ],
  [
    'community_ring_layout',
    'Community ring',
    'Allocates consecutive arcs to members of each Leiden community.',
    'Neighboring arcs can represent unrelated groups.',
    'Leiden + O((n + m) log n) ordering',
  ],
  [
    'circular_layout',
    'Circular',
    'Spaces nodes uniformly in the selected order around a unit circle.',
    'Changing the order changes the crossings.',
    'O(n + m) by ID, O(t (n + m) + n log n) spectral',
  ],
  [
    'onion_shell_layout',
    'Onion shell',
    'Places successive peeling layers on concentric rings, with the core inside.',
    'An outer node can still broker many paths.',
    'Peeling + O((n + m) log n) ordering',
  ],
  [
    'concentric_layout',
    'Concentric',
    'Ranks by a supplied score, here degree, and aligns rings using inner neighbors.',
    'Similar scores may fall on opposite sides of a ring boundary.',
    'O(n log n + m) for fixed ring count',
  ],
  [
    'radial_tree_layout',
    'Radial tree',
    'Assigns a radius per breadth-first level and angular space proportional to descendant leaves.',
    'Changing the root can change entire branches.',
    'O(n + m)',
  ],
  [
    'hyperbolic_poincare_layout',
    'Poincaré disk',
    'Maps breadth-first depth to a bounded radius using a hyperbolic tangent.',
    'Distances shrink near the rim.',
    'O(n + m)',
  ],
  [
    'hive_plot_layout',
    'Hive plot',
    'Distributes vertices over three axes and orders members by score, here degree.',
    'The axes can suggest artificial categories.',
    'O(n log n + m)',
  ],
  [
    'bipartite_layout',
    'Bipartite',
    'Orders two tracks with barycenter sweeps to reduce crossings.',
    'If two-coloring fails, columns use Leiden labels modulo two.',
    'O(t (m + n log n)) sweeps',
  ],
  [
    'multipartite_layout',
    'Multipartite',
    'Uses supplied group columns and alternates barycenter ordering sweeps. Here groups come from Leiden.',
    'Edges within one column can overlap.',
    'O(t (m + n log n)) sweeps',
  ],
  [
    'spiral_layout',
    'Spiral',
    'Increments a golden angle while increasing radius with the square root of rank.',
    'Neighbors on adjacent turns can have unrelated ranks.',
    'O(n + m) by ID, O(n log n + m) by degree',
  ],
  [
    'arc_layout',
    'Arc',
    'Places ordered nodes on one line. The atlas bends every edge above the line.',
    'Arc height shows rank separation.',
    'O(n + m) by ID, O(t (n + m) + n log n) spectral',
  ],
  [
    'sugiyama_layout',
    'Sugiyama',
    'Assigns layers after breaking cycles and reorders layers to reduce crossings.',
    'Lower IDs point to higher IDs here. Chords omit bends.',
    'O(t (M + N log N)) barycenter phase',
  ],
]
const spatial = rows
  .slice(0, 5)
  .map(([id, title, what, when, cost]) => [
    id.replace('_2d', '') + '_3d',
    title + ' 3D',
    what,
    when + ' Projection can add crossings.',
    cost,
  ])
export const catalog = [...rows, ...spatial].map(([id, title, what, when, cost]) => ({
  id,
  title,
  what,
  when,
  cost,
}))
export function snippet(id: string, root = 0, order?: string) {
  const name = id.replace('spectral_layout_2d', 'spectral').replace('_layout', '')
  const degree = ['concentric', 'hive_plot'].includes(name)
  const multi = name === 'multipartite'
  const args: Record<string, string> = {
    sugiyama: 'g.node_count(), g.endpoints(), Default::default()',
    concentric: '&g, &scores, Default::default()',
    hive_plot: '&g, None, &scores',
    multipartite: '&g, &groups, Default::default()',
  }
  if (order) args[name] = '&g, networky_layout::CircularOrder::' + order
  const rooted = ['hyperbolic_poincare', 'radial_tree'].includes(name)
  if (rooted) args[name] = '&g, ' + root
  const pyargs = degree
    ? ', g.degree()'
    : multi
      ? ', g.leiden().membership'
      : rooted
        ? ', root=' + root
        : order
          ? ', order="' + order.toLowerCase() + '"'
          : ''
  const setup = degree
    ? 'use networky::Centrality;\nlet scores: Vec<f64> = g.degree().iter()\n    .map(|&d| d as f64).collect();\n'
    : multi
      ? 'let groups: Vec<usize> = networky::leiden(&g)\n    .membership.iter().map(|&c| c as usize).collect();\n'
      : ''
  return {
    rust:
      'use networky_layout::' +
      id +
      ';\n' +
      setup +
      'let result = ' +
      id +
      '(\n    ' +
      (args[name] ?? '&g, Default::default()') +
      '\n);',
    python:
      name === 'sugiyama'
        ? 'from networky import DiNetwork, layout\n\ndag = DiNetwork(g.node_count, g.edges)\nxy = layout.sugiyama(dag).positions'
        : 'from networky import layout\n\nxy' +
          (name.endsWith('3d') ? 'z' : '') +
          ' = layout.' +
          name +
          '(g' +
          pyargs +
          ')',
  }
}
