<div align="center">
  <p>
    <a href="https://github.com/cvanelteren/networky">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="brand/lockup-horizontal-dark.svg" />
        <source media="(prefers-color-scheme: light)" srcset="brand/lockup-horizontal-light.svg" />
        <img src="brand/lockup-horizontal-light.svg" width="400" height="75" alt="networky" />
      </picture>
    </a>
  </p>
  <p><strong>Fast, deterministic graph analysis, higher-order networks, and 24 layouts in Rust and Python.</strong></p>
  <p>
    <a href="https://crates.io/crates/networky-rs"><img src="https://img.shields.io/crates/v/networky-rs?color=1D8A7E&amp;label=networky-rs" alt="networky-rs on crates.io" /></a>
    <a href="https://crates.io/crates/networky-layout"><img src="https://img.shields.io/crates/v/networky-layout?color=E59520&amp;label=networky-layout" alt="networky-layout on crates.io" /></a>
    <a href="https://crates.io/crates/networky-hyper"><img src="https://img.shields.io/crates/v/networky-hyper?color=C85A32&amp;label=networky-hyper" alt="networky-hyper on crates.io" /></a>
    <a href="https://crates.io/crates/networky-io"><img src="https://img.shields.io/crates/v/networky-io?color=1B2A38&amp;label=networky-io" alt="networky-io on crates.io" /></a>
    <a href="https://docs.rs/networky-rs"><img src="https://img.shields.io/docsrs/networky-rs?color=1D8A7E&amp;label=docs.rs" alt="Rust API docs" /></a>
    <a href="https://github.com/cvanelteren/networky/pulls"><img src="https://img.shields.io/badge/PRs-welcome-1D8A7E" alt="PRs Welcome" /></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-4A5E70" alt="License Apache-2.0" /></a>
    <a href="https://github.com/sponsors/cvanelteren"><img src="https://img.shields.io/badge/Sponsor-%E2%99%A5-C85A32" alt="Sponsor" /></a>
  </p>
</div>

<p align="center">
  <a href="./data/SCHEMA.md">
    <img src="brand/fig_layout_atlas.png" width="880" alt="Layout choice reveals or hides community structure across Zachary karate club and a 3-block stochastic block model" />
  </a>
  <br />
  <sub>24 deterministic 2D and 3D layouts, zero <code>unsafe</code> Rust, identical output across runs and thread counts.</sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="brand/fig_centrality_disagreement.png" alt="Florentine marriage ties and rank divergence across degree, betweenness, eigenvector, and PageRank centralities" />
      <br />
      <sub>Compare path, spectral, walk, and electrical centralities on one immutable CSR graph.</sub>
    </td>
    <td align="center" width="50%">
      <img src="brand/fig_hypergraph_vs_clique.png" alt="Distinct 3-uniform hypergraphs that share identical pairwise clique projections" />
      <br />
      <sub>Native hypergraphs (<code>networky-hyper</code>) preserve higher-order structure lost by clique projection.</sub>
    </td>
  </tr>
</table>

### Quickstart

| Language | Install |
| --- | --- |
| Rust | `cargo add networky-rs networky-layout` *(also `networky-hyper`, `networky-io`)* |
| Python | `pip install "git+https://github.com/cvanelteren/networky.git"` *(PyPI package pending)* |

**Rust**

```rust
use networky::{Centrality, datasets, leiden};
use networky_layout::{StressSgdOptions, layout_metrics, stress_sgd};

let karate = datasets::karate_club();
let communities = leiden(&karate);
let betweenness = karate.betweenness_hops()?;
let layout = stress_sgd(&karate, StressSgdOptions::default());
let metrics = layout_metrics(&karate, &layout);
println!("{} communities, stress {:.3}", communities.community_count, metrics.normalized_stress);
```

**Python** *(see [python/README.md](./python/README.md) for the full Python guide)*

```python
import networky as ny

karate = ny.karate_club()
communities = karate.leiden()
betweenness = karate.betweenness()
positions = ny.layout.stress_sgd(karate)
metrics = ny.layout.layout_metrics(karate, positions)
print(communities.count, round(metrics.normalized_stress, 3))
```

### Workspace crates

| Crate | Version | Scope |
| --- | --- | --- |
| [`networky-rs`](./crates/networky-rs) | [`crates.io`](https://crates.io/crates/networky-rs) / [`docs.rs`](https://docs.rs/networky-rs) | Immutable CSR `Network` and `DiNetwork`, centralities, Leiden communities, Ricci curvature, flows, matchings (imported as `networky`) |
| [`networky-layout`](./crates/networky-layout) | [`crates.io`](https://crates.io/crates/networky-layout) / [`docs.rs`](https://docs.rs/networky-layout) | 24 deterministic 2D and 3D layouts, quantitative layout quality metrics, overlap removal |
| [`networky-hyper`](./crates/networky-hyper) | [`crates.io`](https://crates.io/crates/networky-hyper) / [`docs.rs`](https://docs.rs/networky-hyper) | Higher-order hypergraphs, s-walks, nonlinear and tensor eigenvectors, hypergraph communities and curvature |
| [`networky-io`](./crates/networky-io) | [`crates.io`](https://crates.io/crates/networky-io) / [`docs.rs`](https://docs.rs/networky-io) | Readers and writers for 11 graph file formats (GraphML, GEXF, GML, Pajek, DOT, JSON, Matrix Market, CSV/TSV, edge/adjacency lists) |
| [`networky-py`](./crates/networky-py) | [Python guide](./python/README.md) | PyO3 bindings backing `import networky` with NumPy zero-copy arrays and `.pyi` type stubs |

### 24 deterministic layouts

| Family | Algorithms |
| --- | --- |
| Force | ForceAtlas2 (2D, 3D), Fruchterman-Reingold (2D, 3D) |
| Stress | Stress SGD (2D, 3D), PivotMDS (2D, 3D) |
| Spectral | Normalized Laplacian eigenvectors (2D, 3D) |
| Multilevel | Coarsening with level-by-level refinement |
| Community | Leiden backbone, community ring |
| Geometric | Circular, spiral, arc, concentric, onion shell, hive plot |
| Tree | Radial tree, hyperbolic Poincare disk |
| Layered | Sugiyama, bipartite, multipartite |

[`data/showcase_graphs.json`](./data/showcase_graphs.json) bundles all 24 layouts, node/edge scores, and layout quality metrics across nine benchmark networks (see [`data/SCHEMA.md`](./data/SCHEMA.md)).

### Development

```sh
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p networky-layout --example export_showcase

maturin develop --release --extras test
pytest
```

### Citation and license

If `networky` contributes to published work, please cite it (see [CITATION.cff](./CITATION.cff)):

```bibtex
@software{van_elteren_networky,
  author  = {van Elteren, Casper},
  title   = {networky: fast, deterministic graph analysis and layout},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/cvanelteren/networky}
}
```

Licensed under **Apache-2.0** (see [LICENSE](./LICENSE)). Redistributions and derivative works must retain the attribution notice in [NOTICE](./NOTICE). Third-party portions are listed in [LICENSE-THIRD-PARTY](./LICENSE-THIRD-PARTY).

<p align="center">
  <a href="https://docs.rs/networky-rs">Rust Docs</a> | <a href="./python/README.md">Python Guide</a> | <a href="./data/SCHEMA.md">Showcase Schema</a> | <a href="./brand/BRAND.md">Brand Kit</a> | <a href="./CITATION.cff">Cite</a> | <a href="./LICENSE">License</a> | <a href="https://github.com/sponsors/cvanelteren">Support the dev ♥</a>
</p>
