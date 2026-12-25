# networky-hyper

`networky-hyper` provides deterministic hypergraphs and higher-order network
algorithms in pure Rust (`#![forbid(unsafe_code)]`, `wasm32`-compatible).

`Hypergraph<N, E>` stores dual Compressed Sparse Row (CSR) incidence arrays
behind an `Arc`:
- Hyperedge-to-node adjacency (`edge_members`) with sorted, unique vertex IDs.
- Node-to-hyperedge adjacency (`incident_edges`) with sorted, unique hyperedge IDs.

Clones share immutable CSR topology and own typed node and hyperedge attributes
independently, just like [`networky::Network`](https://crates.io/crates/networky-rs). Add
`--features parallel` for Rayon parallelism with bit-exact serial parity.

## Quick start

```rust
use networky_hyper::{
    HyperCommunityOptions, Hypergraph, edge_s_connected_components, hec_centrality,
    hyper_communities,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let hg = Hypergraph::from_hyperedges(4, [[0, 1, 2], [1, 2, 3]])?;
    assert_eq!(hg.uniform_order(), Some(3));
    assert_eq!(edge_s_connected_components(&hg, 2), vec![vec![0, 1]]);

    let hec = hec_centrality(&hg)?;
    assert!(hec.residual < 1e-10);

    let part = hyper_communities(&hg, HyperCommunityOptions::default());
    assert_eq!(part.membership.len(), hg.node_count());
    Ok(())
}
```

## Capabilities

### Construction & incidence queries
- `Hypergraph::from_hyperedges`, `from_parts`, `builder` (`HypergraphBuilder`), `with_attributes`, `from_network` (2-uniform), `from_triangles` (3-uniform).
- `node_count`, `edge_count`, `edge_members`, `incident_edges`, `edge_rows`, `node_rows`, `node_degree`, `edge_size`, `max_edge_size`, `uniform_order`, `neighbors`, `s_neighbors_edge` (pigeonhole-filtered sorted intersection), `sorted_intersection_len`.

### Projections & structural transforms (`projections`)
- `dual()`: exact CSR-transpose dual hypergraph (involution when no isolated vertices exist).
- `clique_expansion()`, `weighted_clique_expansion(CliqueWeightMode::{Count, InverseOrderMinusOne})`.
- `s_line_graph(s)`, `bipartite_incidence_graph()`.
- `antichain_reduction()`, `subhypergraph(keep_nodes)`, `restricted_subhypergraph(...)`.

### Higher-order s-walks (`swalks`)
- `edge_s_connected_components`, `node_s_connected_components`, `edge_s_shortest_paths`.
- `edge_s_betweenness`, `node_s_betweenness`.
- `edge_s_closeness`, `node_s_closeness`.
- `edge_s_harmonic`, `edge_s_harmonic_normalized`, `node_s_harmonic`, `node_s_harmonic_normalized`.

### Spectral, tensor & random-walk centralities (`spectral`)
- Benson (2019) tensor eigenvector centralities: `cec_centrality`, `zec_centrality`, `hec_centrality` (and `*_with` forms returning `EigenCentrality`).
- Tudisco-Higham (2021) coupled nonlinear node-edge centralities: `nonlinear_centrality`, `nonlinear_centrality_weighted`, `nonlinear_centrality_custom` (`NonlinearRegime`, `NonlinearOptions`, `NonlinearCentrality`).
- Random-walk PageRank: `hyper_pagerank`, `hyper_pagerank_with`, `hyper_pagerank_weighted` (`HyperPageRankOptions`).

### Communities, curvature & generators (`community`, `curvature`, `generators`)
- Kaminski et al. (2019) hypergraph modularity & clustering: `hyper_modularity`, `hyper_communities` (`HyperModularityMode`, `HyperCommunityOptions`, `HyperPartition`).
- Discrete curvature: `hyper_forman_curvature`, `augmented_hyper_forman_curvature`, `node_hyper_forman_curvature`, `node_augmented_hyper_forman_curvature`.
- Deterministic generators & summaries: `generate_hypergraph` (`HyperGenerator`), `hyper_summary` (`HyperSummary`).

## License

Apache-2.0. Redistributions must keep the attribution in `NOTICE`.
