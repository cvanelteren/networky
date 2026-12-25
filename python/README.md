# networky

Fast, deterministic graph analysis and layout for Python, backed by Rust.

```sh
pip install networky
```

NumPy is the only dependency. Networks are immutable, nodes are integers, and every score
comes back as an array in node or edge order. The same arguments and seed always give the
same result.

```python
import networky as ny

karate = ny.karate_club()
communities = karate.leiden()
print(communities.count, communities.quality)

betweenness = karate.betweenness()
positions = ny.layout.stress_sgd(karate)
print(ny.layout.layout_metrics(karate, positions))
```

## Build a network

```python
network = ny.Network(4, [(0, 1), (1, 2), (2, 3)], weights=[1.0, 2.0, 0.5])
network.pagerank(weighted=True)

arcs = ny.DiNetwork(3, [(0, 1), (1, 2)])
arcs.trophic_levels()

events = ny.Hypergraph(4, [[0, 1, 2], [2, 3]])
events.clique_expansion()
```

Edges can be a NumPy array of shape `(m, 2)` or any iterable of pairs.
`ny.from_networkx` and `ny.to_networkx` convert to and from NetworkX.

## Contents

| Module | Contents |
| --- | --- |
| `networky` | `Network`, `DiNetwork`, `Hypergraph`, `Partition`, `read`, `write` |
| `networky.generators` | Karate club, Florentine families, Erdos-Renyi, Watts-Strogatz, Barabasi-Albert, stochastic block model, lattices, trees, directed models |
| `networky.layout` | 24 layouts in 2D and 3D, layout quality metrics, overlap removal |
| `networky.io` | Edge list, CSV, TSV, adjacency list, GraphML, GEXF, GML, Pajek, DOT, JSON node-link, Matrix Market |
| `networky.hyper` | Davis Southern Women and random hypergraph models |

`Network` covers these groups of methods:

- Structure: components, clustering, triangles, diameter, density.
- Path centralities: closeness, harmonic, betweenness, load, with optional edge lengths.
- Spectral and walk centralities: eigenvector, PageRank, Katz, non-backtracking, subgraph, current flow.
- Spreading and cores: VoteRank, collective influence, k-core, onion layers.
- Curvature: Forman-Ricci and Ollivier-Ricci.
- Communities: Leiden with modularity or CPM, modularity of any partition.
- Cuts and matchings: minimum cut, maximum matching, maximum-weight matching.

The package includes type stubs. Scores are tested against NetworkX.

## License

Apache-2.0. Redistributions must keep the attribution in `NOTICE`. If networky contributes
to published work, please cite it with the metadata in `CITATION.cff`.
