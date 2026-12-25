# Showcase data schema

`showcase_graphs.json` holds networks, scores and layouts computed by `networky`. Nothing
in it is hand-made. Regenerate it from the repository root:

```sh
cargo run --release -p networky-layout --example export_showcase
```

Every field except `runtime_ms` is identical on each run of the same build. All seeds and
options are recorded in the file.

## Conventions

- Node IDs are integers from `0` to `node_count - 1`. Node arrays follow this order.
- Edge arrays follow the order of `edges`.
- `null` marks a value that is undefined for that network or algorithm.
- Scores are rounded to 9 decimals, positions to 5 and layout metrics to 6.

## Top level

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | Version of this format, now `1.0` |
| `networky_version` | string | Version that computed the data |
| `command` | string | Command that regenerates the file |
| `parallel` | boolean | Whether the `parallel` feature was on. `false` means one thread |
| `runtime_repeats` | integer | Number of timed runs behind each `runtime_ms` |
| `algorithms` | array | Catalogue of the 24 layout algorithms |
| `networks` | array | Pairwise networks |
| `hypergraphs` | array | Higher-order examples |

## `algorithms[]`

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Key into `networks[].layouts` |
| `name` | string | Display name |
| `family` | string | `force`, `multilevel`, `stress`, `spectral`, `community`, `geometric`, `tree` or `layered` |
| `dimensions` | integer | `2` or `3` |
| `basis` | string | Publication or principle behind the algorithm |

The 2D identifiers are `force_atlas2`, `fruchterman_reingold`, `multilevel`, `stress_sgd`,
`pivot_mds`, `spectral`, `community`, `community_ring`, `circular`, `spiral`, `arc`,
`concentric`, `onion_shell`, `hive_plot`, `radial_tree`, `hyperbolic_poincare`,
`bipartite`, `multipartite` and `sugiyama`.

The 3D identifiers are `force_atlas2_3d`, `fruchterman_reingold_3d`, `stress_sgd_3d`,
`pivot_mds_3d` and `spectral_3d`.

## `networks[]`

The identifiers are `karate_club`, `florentine_families`, `modular_sbm`,
`watts_strogatz`, `barabasi_albert`, `erdos_renyi`, `lattice`, `binary_tree` and
`layered_dag`.

| Field | Type | Meaning |
| --- | --- | --- |
| `id`, `name`, `description` | string | Identifier and display text |
| `source` | string | Publication, or generator call with its seed |
| `directed` | boolean | If `true`, each edge is an arc from its first to its second node |
| `node_count`, `edge_count` | integer | Size |
| `labels` | string array or `null` | Node names |
| `edges` | array of `[u, v]` | Edges with `u < v`, sorted |
| `metrics` | object | Whole-network measures, see below |
| `node_scores` | object of arrays | One value per node, see below |
| `edge_scores` | object of arrays | One value per edge, see below |
| `score_parameters` | object | Damping and attenuation used for the scores |
| `communities` | object | Leiden partition: `algorithm`, `resolution`, `seed`, `count`, `modularity`, `membership` |
| `known_groups` | object or `null` | Observed or planted groups: `meaning`, `membership`, `modularity` |
| `layout_root` | integer | Root of the two tree layouts, the node with the highest closeness |
| `layouts` | object | Algorithm identifier to layout, see below |

`layered_dag` is the only directed network. Its scores and layouts use the undirected
projection, except `trophic_level` and `sugiyama`, which use the arcs.

### `metrics`

`density`, `average_clustering`, `transitivity`, `components`, `diameter`,
`average_path_length` and `max_core`. Diameter and average path length are `null` for a
disconnected network.

### `node_scores`

| Field | Meaning |
| --- | --- |
| `degree`, `degree_centrality` | Number of neighbours, and its share of the possible neighbours |
| `closeness`, `harmonic` | Closeness with the Wasserman-Faust correction, and the sum of inverse distances |
| `betweenness` | Normalized shortest-path betweenness |
| `eigenvector` | Eigenvector centrality with unit Euclidean norm |
| `pagerank` | PageRank with damping `score_parameters.pagerank_alpha` |
| `katz` | Katz centrality with attenuation `score_parameters.katz_alpha` and unit Euclidean norm |
| `current_flow_closeness`, `current_flow_betweenness` | Electrical counterparts, `null` if disconnected |
| `clustering` | Local clustering coefficient |
| `core_number`, `onion_layer` | k-core number and onion peeling layer |
| `trophic_level` | Trophic level. Present only for directed networks |

### `edge_scores`

`betweenness` is normalized edge betweenness. `forman_ricci` and `ollivier_ricci` are
discrete curvatures. The idleness of the second is `score_parameters.ollivier_ricci_alpha`.

### `layouts.<id>`

| Field | Type | Meaning |
| --- | --- | --- |
| `options` | string | Rust debug form of the options used |
| `iterations` | integer | Iterations performed. One-shot algorithms report `1` |
| `converged` | boolean | Whether the stopping rule was met before the iteration limit |
| `runtime_ms` | number | Median wall time of one call. Depends on the machine |
| `positions` | array of `[x, y]` or `[x, y, z]` | Bounding box centered on the origin, longest side scaled to `[-1, 1]`. The aspect ratio is preserved |
| `transform` | object | `center` and `scale`. Original coordinates are `position * scale + center` |
| `metrics` | object | Layout quality, computed from the original coordinates |

Quality metrics:

| Field | Meaning |
| --- | --- |
| `stress` | Normalized stress in `[0, 1]`, independent of scale. Lower is better |
| `edge_crossings` | Proper crossings between edges without a shared node. `null` in 3D |
| `edge_length_mean`, `edge_length_cv` | Mean edge length, and standard deviation divided by the mean |
| `min_node_distance` | Smallest distance between two nodes |
| `aspect_ratio` | Longer side of the bounding box divided by the shorter. `null` in 3D and for `arc` |

Collinear edges that overlap do not count as crossings. `arc` places every node on one
line, so its crossing count is always `0`. Edges within a column of `bipartite` or
`multipartite` are not counted against each other either. Do not rank these three by
crossings.

`bipartite` uses the two sides of a bipartite network. Other networks have no such sides,
and the columns then hold Leiden communities with even and odd numbers.

`sugiyama` has three extra fields. Undirected edges are read as arcs from the lower to the
higher node ID.

| Field | Type | Meaning |
| --- | --- | --- |
| `layers` | integer array | Layer of each node |
| `layered_crossings` | integer | Crossings between the routed edges |
| `edge_routes` | array of `[x, y]` arrays | Polyline of each edge, in the same coordinates as `positions` |

## `hypergraphs[]`

The identifiers are `davis_southern_women` and `planted_triples`.

| Field | Type | Meaning |
| --- | --- | --- |
| `id`, `name`, `description`, `source` | string | As for networks |
| `node_count`, `hyperedge_count` | integer | Size |
| `labels`, `hyperedge_labels` | string array or `null` | Names |
| `hyperedges` | array of integer arrays | Members of each hyperedge, ascending |
| `metrics` | object | `uniform_order` (`null` if sizes differ), `mean_edge_size`, `max_edge_size`, `mean_node_degree`, `clustering`, `density` |
| `node_scores` | object of arrays | `degree`, `pagerank`, `s1_betweenness`, `nonlinear`, `clique_eigenvector`, `z_eigenvector`, `h_eigenvector` |
| `hyperedge_scores` | object of arrays | `size`, `s1_betweenness`, `nonlinear`, `forman_curvature` |
| `communities` | object | `algorithm`, `objective`, `count`, `modularity`, `membership` |
| `clique_expansion` | object | `edges` and `weights`, the number of hyperedges shared by each pair |
| `line_graphs` | array | For `s` of 1, 2 and 3: `edges` between hyperedges that share at least `s` nodes, with their `overlap` |
| `layout` | object | Joint layout of nodes and hyperedges |

`h_eigenvector` is `null` unless all hyperedges have the same size.

`layout` places nodes and hyperedges together with `stress_sgd` on the bipartite incidence
graph. `node_positions` and `hyperedge_positions` share one coordinate system, and
`transform` and `runtime_ms` work as in `layouts`. Draw each hyperedge as a hull around its
members, or as spokes from its own position.
