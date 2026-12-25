# networky-rs

Deterministic graph analysis without `unsafe` code. The crate provides undirected networks
(`Network<N, E>`), directed networks (`DiNetwork<N, E>`), capacitated flow networks
(`FlowNetwork`), Leiden communities, exact matchings, discrete curvature, and centrality
measures checked against NetworkX 3.5.

The package is named `networky-rs` and the library is imported as `networky`:

```sh
cargo add networky-rs
```

The default build depends only on the Rust standard library. The `parallel` feature runs
Rayon workers and keeps the output identical.

Related crates:

- [`networky-layout`](https://crates.io/crates/networky-layout): 24 layout algorithms in 2D and 3D.
- [`networky-io`](https://crates.io/crates/networky-io): reading and writing 11 file formats.
- [`networky-hyper`](https://crates.io/crates/networky-hyper): hypergraphs.

## Quick start

```rust
use networky::{Centrality, Network, leiden};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut net = Network::builder(6);
    net.add_edges([(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)])?;
    let g = net.build()?;
    assert_eq!(g.degree(), [2, 2, 3, 3, 2, 2]);

    let paths = g.path_scores()?;
    assert_eq!(paths.betweenness[2], 0.6);
    assert_eq!(g.endpoints()[3], (2, 3));
    assert_eq!(paths.edge_betweenness[3], 0.6);

    let index = g.closeness_index();
    let separated = index.remove_edge(2, 3)?;
    assert_eq!(separated, [0.4; 6]);

    let partition = leiden(&g);
    assert_eq!(partition.membership.len(), 6);
    Ok(())
}
```

The bridge connects nine of the fifteen pairs. Person 2 is an interior node
for six of the ten pairs that exclude person 2. Both scores equal 0.6.

## Undirected centrality and geometry (`Centrality`)

Import the `Centrality` trait once. Every method also has a matching free
function such as `networky::closeness(&g)`. Node vectors use zero-based ID order
and edge vectors follow `g.endpoints()`, with the smaller endpoint first. None
of the calls mutates the graph.

| Question | Rust methods | Interpretation |
| --- | --- | --- |
| Direct contacts & degree | `degree()`, `degree_centrality()`, `strength_by(f)` | Count, fraction of possible neighbours, or sum of nonnegative strengths. A singleton has count zero and normalized degree one. |
| Reachability & distances | `closeness()`, `harmonic_hops()`, `closeness_by_distance(f)`, `harmonic_by_distance(f)` | Closeness uses the Wasserman-Faust correction. Harmonic is the raw sum of inverse distances. Isolates score zero. |
| Exact & certified brokerage | `betweenness_hops()`, `betweenness_with(opts)`, `edge_betweenness_hops()`, `betweenness_kadabra(eps, delta, seed)`, `betweenness_kadabra_with(opts)` | Brandes exact shortest-path betweenness (plus `_by_distance`, `_subset`, `_sampled`) and KADABRA `(epsilon, delta)` certified adaptive sampling. |
| Counterfactual edge edits | `closeness_index()` then `add_edge(u, v)` or `remove_edge(u, v)` | Recomputes only affected sources from the baseline graph without mutating topology. |
| Shared shortest-path pass | `path_scores()`, `path_scores_by_distance(f)` | Closeness, harmonic, node and edge betweenness in one traversal per source. |
| Flow splitting & states | `load_hops()`, `load_by_distance(f)`, `edge_load()`, `percolation(states)`, `percolation_by_distance(states, f)` | Equal-predecessor load and state-weighted percolation brokerage. |
| Local structure & ego holes | `laplacian()`, `laplacian_by(f)`, `dispersion(u, v)`, `dispersions()`, `effective_size()`, `effective_size_by(f)`, `constraint()`, `constraint_by(f)`, `bonacich_power(beta, max_iter, tol)` | Laplacian energy loss, ego dispersion, Burt's structural-hole effective size and constraint, and Bonacich power centrality. |
| Spectral & iterative influence | `eigenvector()`, `katz()`, `pagerank()` (+ `_with`, `_by`), `nonbacktracking()`, `nonbacktracking_with(max_iter, tol)`, `voterank(limit)` | Sparse iterative centralities, Hashimoto non-backtracking spectral centrality, and VoteRank seeding. |
| Dismantling & core shells | `collective_influence(radius)`, `collective_influence_dismantle(radius, limit)`, `dismantling_curve(order)`, `onion_decomposition()`, `core_number()` | Morone-Makse Collective Influence, adaptive network dismantling (LCC curve & Schneider robustness `R`), exact k-core, and onion peeling layers. |
| Discrete Ricci curvature | `forman_ricci()`, `forman_ricci_augmented()`, `forman_ricci_node()`, `forman_ricci_augmented_node()`, `ollivier_ricci(alpha)`, `ollivier_ricci_node(alpha)` | Forman-Ricci (plain and triangle-augmented) and exact optimal-transport Ollivier-Ricci curvature per edge and per node. |
| Group & reaching measures | `local_reaching()`, `global_reaching()`, `group_degree(ids)`, `group_closeness(ids)`, `group_betweenness(ids)`, `prominent_group(k, budget)` | Local/global reach and group centralities (with `_by` / `_by_distance` forms). |
| Electrical & walk measures | `current_flow()`, `current_flow_closeness()` (`information()`), `current_flow_betweenness()`, `edge_current_flow_betweenness()`, `second_order()`, `subgraph()`, `estrada_index()`, `communicability_betweenness()` | Unit or weighted conductance current-flow measures and matrix-exponential walk centrality. |

## Community detection (`community`)

Deterministic Leiden clustering and modularity functions are built in:

- `leiden(&g)`, `leiden_with(&g, LeidenOptions)`, `leiden_by(&g, weight_fn, LeidenOptions)` return `CommunityPartition` (`membership`, `community_count`, `quality`).
- `CommunityObjective::Modularity` (Newman-Girvan) and `CommunityObjective::Cpm` (Constant Potts Model).
- `modularity(&g, &membership, resolution)` and `modularity_by(&g, &membership, resolution, weight_fn)`.

## Directed networks (`directed`)

`DiNetwork<N, E>` stores dual CSR arrays (outgoing and incoming adjacency)
behind an `Arc`. Both arrays stay sorted by neighbour ID and share canonical
arc indices. Builders reject self-loops and duplicate arcs. Reciprocal arcs
`(u, v)` and `(v, u)` remain distinct.

- Construction & generators: `DiNetwork::from_edges`, `DiNetwork::from_parts`, `DiNetworkBuilder`, `generate_directed` (`DiGenerator`: Erdos-Renyi, random DAG, layered DAG, directed ring, directed scale-free), `reversed()`, `to_undirected()`.
- Structure: `strongly_connected_components`, `weakly_connected_components`, `condensation_dag`, `is_strongly_connected`, `is_weakly_connected`, `is_dag`, `topological_sort`, `dag_longest_path`, `ancestors`, `descendants`.
- Directed centralities (`DiCentrality`): `in_degree`, `out_degree`, `in_degree_centrality`, `out_degree_centrality`, `in_strength_by`, `out_strength_by`, `group_in_degree_centrality`, `group_out_degree_centrality`, `directed_pagerank`, `hits` (`HitsScores`), `directed_katz`, `directed_eigenvector`, `directed_betweenness_hops`, `directed_edge_betweenness_hops`, `directed_closeness`, `directed_closeness_outward`, `directed_harmonic_hops`, `directed_harmonic_outward_hops`, and weighted `_by` / `_by_distance` variants.
- Trophic analysis: `trophic_levels`, `trophic_differences`, `trophic_incoherence_parameter` (Johnson et al., PNAS 2014), plus weighted `_by` forms.

## Network flows, cuts, and matchings (`maxflow`, `matching`)

- Flows & cuts (`maxflow`):
  - `FlowNetwork` with `add_edge`, `add_undirected_edge`, `add_cost_edge`, `from_network`, `from_directed`.
  - `dinic_max_flow` (flat-CSR Dinic with exact `i64` fast path and `f64` path) and `edmonds_karp`.
  - `maximum_flow` / `maximum_flow_by` and `minimum_cut` / `minimum_cut_by` directly on `Network`.
  - `global_min_cut` / `global_min_cut_by` (Stoer-Wagner).
  - `gomory_hu_tree` / `gomory_hu_tree_by` return `GomoryHuTree` with `O(log N)` binary-lifting `min_cut_value(u, v)`.
  - Exact integer min-cost flow: `min_cost_max_flow`, `min_cost_flow`, and `min_cost_flow_with_demands`.
- Matchings & covers (`matching`):
  - `is_bipartite`, `bipartite_coloring`.
  - `bipartite_maximum_matching` (Hopcroft-Karp) and `bipartite_max_weight_matching` (primal-dual Hungarian / Jonker-Volgenant).
  - `maximum_cardinality_matching` (Edmonds blossom) and `max_weight_matching` (Galil-Edmonds primal-dual blossom) for general undirected graphs.
  - `greedy_weighted_matching` (deterministic 1/2-approximation) and `min_edge_cover` (Gallai minimum edge cover).

## Structure and datasets (`structure`, `datasets`)

- `connected_components`, `density`, `triangles`, `clustering`, `average_clustering`, `transitivity`, `hop_summary` (diameter and mean path length).
- `datasets::karate_club`, `datasets::karate_club_factions`, `datasets::florentine_families`.

## Mixing and generators (`generators`, `mixing`)

- Random models with real-valued parameters: `erdos_renyi`, `watts_strogatz`, `barabasi_albert`, `stochastic_block_model`.
- Undirected deterministic generators through `generate` and `generate_with_limits` (`Generator`: ring, small-world, random, sparse random, scale-free, hub, complete/all, binary tree, lattice).
- Role assortativity and degree-preserving rewiring: `RoleMixing`, `role_assortativity`, `EdgeRewirer`.

## Keep edge meanings distinct

```rust
use networky::{Centrality, Network, Pairs};

struct Tie { influence: f64, minutes: u32 }
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let g = Network::from_parts(vec![(); 3], [
        (0, 1, Tie { influence: 0.75, minutes: 3 }),
        (1, 2, Tie { influence: 0.25, minutes: 2 }),
        (0, 2, Tie { influence: 0.50, minutes: 15 }),
    ])?;
    let travel = g.path_scores_by_distance(|e| e.minutes)?;
    assert_eq!(travel.betweenness, [0., 1., 0.]);
    let support = g.pagerank_by(|e| e.influence, 0.85, 100, 1e-6)?;
    assert!((support.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    let pairs = Pairs { sources: &[0], targets: &[2], normalized: false };
    let scores = g.betweenness_subset_by_distance(pairs, |e| e.minutes)?;
    assert_eq!(scores, [0., 0.5, 0.]);
    Ok(())
}
```

Distances are positive `u32` costs in a declared unit, so equal costs tie
exactly. Strengths are finite nonnegative `f64` values. Zero-strength edges
still participate in hop-based searches.

## Large networks & parallelism

For repeated iterative solves on a fixed topology, call `g.spectral()` once to
build a cache-tiled `Spectral` snapshot reusable across PageRank, eigenvector,
and Katz solves:

```rust
use networky::{Centrality, Generator, generate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let g = generate(10_000, Generator::SparseRandom { mean_degree: 6, seed: 42 })?;
    let plan = g.spectral();
    let tol = 1e-8 / g.node_count() as f64;
    let pr = plan.pagerank(0.85, 2_000, tol)?;
    let ev = plan.eigenvector(2_000, tol)?;
    assert!(pr.l1_change < 1e-8 && ev.l1_change < 1e-8);
    assert_eq!(pr.scores.len(), g.node_count());
    Ok(())
}
```

With `--features parallel`, import `networky::ParallelCentrality` to call
`g.betweenness_sampled_parallel(&ids, scratch_bytes)`. Each worker uses 24 bytes
per node for traversal, caps worker count to the memory budget, and merges
contributions in source order.

## Convergence and numerical limits

- Eigenvector: starts uniformly, iterates with `A + I`, unit L2 norm, default 100 iterations.
- Katz: starts at zero with `alpha = 0.1`, scalar `beta = 1.0`, default 1,000 iterations. Dense graphs may require `alpha < 1 / lambda_max` (for example `0.8 / d_max`) through `katz_by`.
- PageRank: damping `0.85`, uniform teleportation and dangling redistribution, default 100 iterations.
- Stop rule: L1 step change below `n * tol` (default `tol = 1e-6`). Divide a target total step tolerance by `g.node_count() as f64` to hold total L1 step fixed across sizes. `Error::NoConvergence` and `Error::Overflow` fail cleanly rather than return partial vectors.
- Dense size caps: current flow and second-order allow up to 1,024 nodes, subgraph and Estrada up to 512, and communicability betweenness up to 128.

## License

Apache-2.0. Redistributions must keep the attribution in `NOTICE`. The maximum-weight matching solver
follows an implementation from NetworkX, see `LICENSE-THIRD-PARTY`.
