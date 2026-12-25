<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.svg">
    <img src="brand/logo-light.svg" alt="networky" width="64" height="64">
  </picture>
</p>

# networky

Fast, deterministic graph analysis and layout, written in Rust with a Python package.

networky covers centralities, Leiden communities, flows, matchings, hypergraphs, 11 file
formats, and 24 layout algorithms. The Rust crates forbid `unsafe`. The same input and seed
always give the same output, with or without parallel workers.

## Python

```sh
pip install networky
```

```python
import networky as ny

karate = ny.karate_club()
communities = karate.leiden()
positions = ny.layout.force_atlas2(karate)
print(communities.count, ny.layout.layout_metrics(karate, positions))
```

See the [Python guide](python/README.md).

## Rust

```sh
cargo add networky-rs networky-layout
```

```rust
use networky::{Centrality, datasets, leiden};
use networky_layout::{StressSgdOptions, layout_metrics, stress_sgd};

let karate = datasets::karate_club();
let communities = leiden(&karate);
let betweenness = karate.betweenness_hops()?;
let layout = stress_sgd(&karate, StressSgdOptions::default());
println!("{}", layout_metrics(&karate, &layout).normalized_stress);
```

| Crate | Contents |
| --- | --- |
| [`networky-rs`](crates/networky-rs) | Networks, centralities, communities, flows and matchings. Imported as `networky` |
| [`networky-layout`](crates/networky-layout) | Layouts in 2D and 3D, quality metrics, overlap removal |
| [`networky-io`](crates/networky-io) | Reading and writing 11 file formats |
| [`networky-hyper`](crates/networky-hyper) | Hypergraphs and higher-order measures |
| [`networky-py`](crates/networky-py) | Bindings behind the Python package, not published on crates.io |

## Layouts

| Family | Algorithms |
| --- | --- |
| Force | ForceAtlas2 and Fruchterman-Reingold, each in 2D and 3D |
| Stress | Stress SGD and PivotMDS, each in 2D and 3D |
| Spectral | Laplacian eigenvectors in 2D and 3D |
| Multilevel | Coarsening with level-by-level refinement |
| Community | Leiden backbone, community ring |
| Geometric | Circular, spiral, arc, concentric, onion shell, hive plot |
| Tree | Radial tree, hyperbolic tree in the Poincare disk |
| Layered | Sugiyama, bipartite, multipartite |

[`data/showcase_graphs.json`](data/showcase_graphs.json) holds all 24 layouts for nine
networks, with scores and quality metrics. The [schema](data/SCHEMA.md) describes it.

## Development

```sh
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p networky-layout --example export_showcase

maturin develop --release --extras test
pytest
```

Release artifacts for PyPI. The flags select a widely compatible Linux wheel and keep local
paths out of the binary:

```sh
pip install "maturin[zig]" twine
RUSTFLAGS="--remap-path-prefix=$HOME=/build" \
  maturin build --zig --compatibility manylinux_2_17 --sdist -o target/wheels
twine check --strict target/wheels/*
```

The crates depend on each other, so publish them in this order: `networky-rs`,
`networky-hyper`, `networky-io`, `networky-layout`.

## Citation

If networky contributes to published work, please cite it with the metadata in
[CITATION.cff](CITATION.cff).

## License

Apache-2.0, see [LICENSE](LICENSE). Redistributions and derivative works must keep the
attribution in [NOTICE](NOTICE). Third-party portions are listed in
[LICENSE-THIRD-PARTY](LICENSE-THIRD-PARTY).
