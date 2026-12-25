// Networky programs shown on /migration/ and /how-about/. Each one runs as written.
const rsMain = (uses: string, body: string) => `${uses}

fn main() -> Result<(), Box<dyn std::error::Error>> {
${body.replace(/^(?=.)/gm, '    ')}
    Ok(())
}`

const edges = `[
    (0, 1), (0, 2), (1, 2), (2, 3),
    (3, 4), (3, 5), (4, 5),
]`

export interface Pair {
  python: string
  rust: string
}

export const networky: Record<
  'build' | 'centrality' | 'paths' | 'community' | 'layout' | 'hyper' | 'io',
  Pair
> = {
  build: {
    python: `import networky as ny

edges = ${edges}
g = ny.Network(6, edges)
print(g.node_count, g.edge_count)
print(g.degree())`,
    rust: rsMain(
      'use networky::{Centrality, Network};',
      `let g = Network::from_edges(6, ${edges})?;
println!("{} {}", g.node_count(), g.edge_count());
println!("{:?}", g.degree());`,
    ),
  },
  centrality: {
    python: `import networky as ny

g = ny.karate_club()
between = g.betweenness()
rank = g.pagerank(alpha=0.85)
close = g.closeness()
eigen = g.eigenvector()
print(between[0], rank[33], close[0], eigen[33])`,
    rust: rsMain(
      'use networky::{Centrality, datasets};',
      `let g = datasets::karate_club();
let between = g.betweenness_hops()?;
let rank = g.pagerank()?;
let close = g.closeness();
let eigen = g.eigenvector()?;
println!("{} {} {} {}", between[0], rank[33], close[0], eigen[33]);`,
    ),
  },
  paths: {
    python: `import networky as ny

g = ny.karate_club()
print(len(g.connected_components()))
print(g.diameter())
print(g.average_path_length())`,
    rust: rsMain(
      'use networky::{connected_components, datasets, hop_summary};',
      `let g = datasets::karate_club();
println!("{}", connected_components(&g).len());
let hops = hop_summary(&g)?;
println!("{} {}", hops.diameter, hops.average_path_length);`,
    ),
  },
  community: {
    python: `import networky as ny

g = ny.karate_club()
part = g.leiden(resolution=1.0, seed=0)
print(part.count, part.quality)
print(part.membership)`,
    rust: rsMain(
      'use networky::{datasets, leiden};',
      `let g = datasets::karate_club();
let part = leiden(&g);
println!("{} {}", part.community_count, part.quality);
println!("{:?}", part.membership);`,
    ),
  },
  layout: {
    python: `import networky as ny

g = ny.karate_club()
xy = ny.layout.force_atlas2(g, seed=42)
report = ny.layout.layout_metrics(g, xy)
print(xy.shape, report.edge_length_mean)`,
    rust: rsMain(
      `use networky::datasets;
use networky_layout::{ForceAtlas2Options, force_atlas2, layout_metrics};`,
      `let g = datasets::karate_club();
let options = ForceAtlas2Options {
    seed: 42,
    ..Default::default()
};
let xy = force_atlas2(&g, options);
let report = layout_metrics(&g, &xy);
println!("{} {}", xy.coords.len(), report.edge_length_mean);`,
    ),
  },
  hyper: {
    python: `import networky as ny

h = ny.hyper.Hypergraph(4, [[0, 1, 2], [1, 2, 3]])
print(h.degree())
print(h.s_components(2))
print(h.clique_expansion().edge_count)`,
    rust: rsMain(
      'use networky_hyper::{Hypergraph, edge_s_connected_components};',
      `let h = Hypergraph::from_hyperedges(4, [[0, 1, 2], [1, 2, 3]])?;
println!("{:?}", edge_s_connected_components(&h, 2));
println!("{}", h.clique_expansion().edge_count());`,
    ),
  },
  io: {
    python: `import networky as ny

g = ny.io.read_str("0 1\\n1 2\\n", "edgelist")
for name in ["graphml", "gexf", "json"]:
    text = ny.io.write_str(g, name)
    print(ny.io.read_str(text, name).edge_count)`,
    rust: rsMain(
      'use networky_io::{Format, read_str, write_string};',
      `let data = read_str(Format::EdgeList, "0 1\\n1 2\\n")?;
for format in [Format::GraphMl, Format::Gexf, Format::JsonNodeLink] {
    let text = write_string(format, &data)?;
    println!("{}", read_str(format, &text)?.edges.len());
}`,
    ),
  },
}

export { rsMain }
