<div align="center">
  <p><a href="https://github.com/cvanelteren/networky"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.svg" /><source media="(prefers-color-scheme: light)" srcset="brand/logo-light.svg" /><img src="brand/logo-light.svg" width="136" height="136" alt="networky NY monogram" /></picture></a>&nbsp;&nbsp;&nbsp;&nbsp;<a href="https://github.com/cvanelteren/networky"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/readme_wordmark_dark.svg" /><source media="(prefers-color-scheme: light)" srcset="brand/readme_wordmark_light.svg" /><img src="brand/readme_wordmark_light.svg" width="430" height="136" alt="networky - Fast, deterministic graph analysis and layout." /></picture></a></p>
  <p>
    <a href="https://crates.io/crates/networky-rs"><img src="https://img.shields.io/crates/v/networky-rs?color=1D8A7E&amp;label=crates.io" alt="crates.io" /></a>
    <a href="https://docs.rs/networky-rs"><img src="https://img.shields.io/docsrs/networky-rs?color=1D8A7E&amp;label=docs.rs" alt="Rust API docs" /></a>
    <a href="https://github.com/cvanelteren/networky/pulls"><img src="https://img.shields.io/badge/PRs-welcome-1D8A7E" alt="PRs Welcome" /></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-4A5E70" alt="License Apache-2.0" /></a>
    <a href="https://github.com/sponsors/cvanelteren"><img src="https://img.shields.io/badge/Sponsor-%E2%99%A5-C85A32" alt="Sponsor" /></a>
  </p>
</div>

<p align="center">
  <a href="./data/SCHEMA.md">
    <img src="brand/readme_showcase.svg" width="900" alt="networky showcase: ForceAtlas2 communities, radial tree, Sugiyama layers, centrality disagreement, a hypergraph and its clique projection" />
  </a>
</p>

### Quickstart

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

| Language | Install |
| --- | --- |
| Rust | `cargo add networky-rs networky-layout` *(also `networky-hyper`, `networky-io`)* |
| Python | `pip install "git+https://github.com/cvanelteren/networky.git"` *(PyPI package pending)* |

### Using networky in your research?

If you use `networky` in your research, please cite it (kept in sync with [CITATION.cff](./CITATION.cff)):

```bibtex
@software{van_elteren_networky,
  author  = {van Elteren, Casper},
  title   = {networky: fast, deterministic graph analysis and layout},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/cvanelteren/networky}
}
```

<p align="center">
  <a href="https://docs.rs/networky-rs">Docs</a> | <a href="./python/README.md">Python Guide</a> | <a href="./CITATION.cff">Cite</a> | <a href="./LICENSE">Apache-2.0</a> | <a href="./NOTICE">NOTICE</a> | <a href="./LICENSE-THIRD-PARTY">Third-party licenses</a> | <a href="https://github.com/sponsors/cvanelteren">Support the dev ♥</a>
</p>
