const rows = [
  [
    'force_atlas2',
    'ForceAtlas2',
    'See how repulsion spreads out hubs.',
    'Repulsion can open gaps even in a random graph. Check the partition separately.',
    'O(t (n log n + m)) typical',
  ],
  [
    'fruchterman_reingold',
    'Fruchterman–Reingold',
    'Draw ties at similar lengths.',
    'The springs can settle before a long chain has time to unfold.',
    'O(t (n² + m)) direct',
  ],
  [
    'stress_sgd',
    'Stress SGD',
    'Fit distances on the page to hop counts.',
    'Check the edges between groups. A low average error can hide a long detour.',
    'O(n (n + m) + t n²) exact',
  ],
  [
    'pivot_mds',
    'PivotMDS',
    'Estimate distances from a few landmarks.',
    'Two nodes can lie equally far from the landmarks and still be far apart.',
    'O(p (n + m) + n p² + p³)',
  ],
  [
    'spectral_layout_2d',
    'Spectral',
    'Trace a split along the Fiedler direction.',
    'Symmetric nodes can fall on top of each other.',
    'O(t (n + m))',
  ],
  [
    'multilevel_layout',
    'Multilevel',
    'Trace large branches first, then local ties.',
    'The first pass merges pairs of nodes. Check narrow gaps on the original graph.',
    'O(t (n log n + m)) per typical refinement level',
  ],
  [
    'community_layout',
    'Community',
    'See how Leiden groups connect.',
    'The layout sets the groups apart by design. A gap alone tells you little about the strength of the split.',
    'Leiden + O(n (n + m) + t n²) dense stress bound',
  ],
  [
    'community_ring_layout',
    'Community ring',
    'Give each Leiden group its own arc.',
    'Two groups can sit side by side without a single tie between them.',
    'Leiden + O((n + m) log n) ordering',
  ],
  [
    'circular_layout',
    'Circular',
    'Compare chords in a fixed node order.',
    'The same edges can cross more often in a different order.',
    'O(n + m) by ID, O(t (n + m) + n log n) spectral',
  ],
  [
    'onion_shell_layout',
    'Onion shell',
    'Follow the layers from the rim to the core.',
    'A node on an outer ring can still lie on many shortest paths.',
    'Peeling + O((n + m) log n) ordering',
  ],
  [
    'concentric_layout',
    'Concentric',
    'Place hubs near the center.',
    'A small difference in degree can put two nodes on separate rings.',
    'O(n log n + m) for fixed ring count',
  ],
  [
    'radial_tree_layout',
    'Radial tree',
    'Each ring adds one hop from the root.',
    'A different root can change the shape of an entire branch.',
    'O(n + m)',
  ],
  [
    'hyperbolic_poincare_layout',
    'Poincaré disk',
    'Fit a deep tree inside a disk.',
    'The same step covers less space near the rim.',
    'O(n + m)',
  ],
  [
    'hive_plot_layout',
    'Hive plot',
    'Compare degrees along three axes.',
    'The axes divide the nodes into sets. Check how those sets relate to your data.',
    'O(n log n + m)',
  ],
  [
    'bipartite_layout',
    'Bipartite',
    'Trace edges between two columns.',
    'If the graph has an odd cycle, the columns use the parity of the Leiden labels.',
    'O(t (m + n log n)) sweeps',
  ],
  [
    'multipartite_layout',
    'Multipartite',
    'Compare ties across Leiden groups.',
    'Edges within a column can overlap.',
    'O(t (m + n log n)) sweeps',
  ],
  [
    'spiral_layout',
    'Spiral',
    'Follow node order from the center out.',
    'Nodes on adjacent turns can differ widely in rank.',
    'O(n + m) by ID, O(n log n + m) by degree',
  ],
  [
    'arc_layout',
    'Arc',
    'Read the span of a tie along a line.',
    'A tall arc joins two distant ranks in the chosen order.',
    'O(n + m) by ID, O(t (n + m) + n log n) spectral',
  ],
  [
    'sugiyama_layout',
    'Sugiyama',
    'Follow dependencies across layers.',
    'The club example directs edges from lower to higher IDs. The drawing omits bends.',
    'O(t (M + N log N)) barycenter phase',
  ],
]
const spatial = rows
  .slice(0, 5)
  .map(([id, title, what, when, cost]) => [
    id.replace('_2d', '') + '_3d',
    title + ' 3D',
    what,
    when + ' Two edges can cross in this projection even if they miss each other in space.',
    cost,
  ])
export const catalog = [...rows, ...spatial].map(([id, title, what, when, cost]) => ({
  id,
  title,
  what,
  when,
  cost,
}))
export function snippet(id: string, order?: string) {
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
  if (rooted) args[name] = '&g, 0'
  const pyargs = degree
    ? ', g.degree()'
    : multi
      ? ', g.leiden().membership'
      : rooted
        ? ', root=0'
        : order
          ? ', order="' + order.toLowerCase() + '"'
          : ''
  const setup = degree
    ? 'use networky::Centrality;\nlet scores: Vec<f64> = g.degree().iter()\n    .map(|&d| d as f64).collect();\n'
    : multi
      ? 'let groups: Vec<usize> = networky::leiden(&g)\n    .membership.iter().map(|&c| c as usize).collect();\n'
      : ''
  const coords = name === 'sugiyama' ? 'result.layout.coords' : 'result.coords'
  const variable = name.endsWith('3d') ? 'xyz' : 'xy'
  const call = name === 'sugiyama'
    ? 'dag = ny.DiNetwork(g.node_count, g.edges)\nxy = ny.layout.sugiyama(dag).positions'
    : `${variable} = ny.layout.${name}(g${pyargs})`
  return {
    rust: `use networky::datasets;
use networky_layout::${id};

fn main() {
    let g = datasets::karate_club();
    ${setup.replaceAll('\n', '\n    ')}let result = ${id}(
        ${args[name] ?? '&g, Default::default()'}
    );
    println!("{:?}", ${coords}[0]);
}`,
    python: `import networky as ny

g = ny.karate_club()
${call}
print(${variable}[0])`,
  }
}
