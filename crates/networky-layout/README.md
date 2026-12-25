# networky-layout

`networky-layout` provides 2D and 3D graph layout algorithms, Barnes-Hut
spatial trees, component packing, overlap removal, and layout quality metrics
for [`networky::Network`](https://crates.io/crates/networky-rs) and
[`networky::DiNetwork`](https://crates.io/crates/networky-rs). The crate forbids `unsafe`
(`#![forbid(unsafe_code)]`).

Every layout is deterministic for fixed inputs and seeds using built-in
`SplitMix64` and `Mulberry32` PRNGs. Add `--features parallel` for Rayon
parallelism with identical output.

## Quick start

```rust
use networky::{Generator, generate};
use networky_layout::{
    ForceAtlas2Options, force_atlas2, layout_metrics, remove_overlaps,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let net = generate(64, Generator::SmallWorld { degree: 4, rewire_pct: 15.0, seed: 42 })?;
    let mut layout = force_atlas2(&net, ForceAtlas2Options::default());
    let radii = vec![0.05; net.node_count()];
    remove_overlaps(&mut layout.coords, &radii, 0.01, 100);

    let metrics = layout_metrics(&net, &layout);
    assert!(metrics.edge_length_mean > 0.0);
    Ok(())
}
```

## Algorithms

### Force-directed (`force`, `barnes_hut`)
- `force_atlas2`, `force_atlas2_with_callback`, `force_atlas2_3d`, `force_atlas2_3d_warm` (`ForceAtlas2Options`): Jacomy et al. (2014) ForceAtlas2 accelerated with flat-array Barnes-Hut `QuadTree` (2D) and `OctTree` (3D).
- `fruchterman_reingold`, `fruchterman_reingold_with_callback`, `fruchterman_reingold_3d` (`FruchtermanReingoldOptions`): spring-embedder with Barnes-Hut threshold and automatic component packing.

### Multilevel, stress & MDS (`mds`, `extra`)
- `multilevel_layout`, `multilevel_layout_with_callback` (`MultilevelOptions`): coarsen hierarchy, solve coarse stress layout, and uncoarsen with multilevel ForceAtlas2.
- `stress_sgd`, `stress_sgd_with_callback`, `stress_sgd_3d` (`StressSgdOptions`): exact and sparse-pivot stress majorization with stochastic gradient descent.
- `pivot_mds`, `pivot_mds_3d` (`PivotMdsOptions`): landmark multidimensional scaling.

### Spectral (`spectral`)
- `spectral_layout_2d`, `spectral_layout_3d` (`SpectralOptions`): normalized Laplacian eigenvector embeddings.

### Community, geometric & structured (`structured`, `extra`)
- `community_layout` (`CommunityLayoutOptions`): Leiden community-backbone clustered layout.
- `community_ring_layout` (`CommunityRingOptions`): Circos/Chord-style Leiden community ring.
- `circular_layout` (`CircularOrder`), `spiral_layout`, `arc_layout`: circular, Fermat/Archimedean spiral, and 1D arc axis embeddings.
- `concentric_layout` (`ConcentricOptions`), `onion_shell_layout` (`OnionShellOptions`): score-ranked and k-core onion-shell concentric rings.
- `radial_tree_layout`, `hyperbolic_poincare_layout`: BFS radial tree and hyperbolic Poincare disk embeddings.
- `hive_plot_layout`: 3-axis Krzywinski Hive Plot.
- `bipartite_layout`, `multipartite_layout` (`MultipartiteOptions`): multi-column layouts with barycenter edge-crossing minimization.

### Hierarchical DAG (`sugiyama`)
- `sugiyama_layout`, `sugiyama_layout_directed` (`SugiyamaOptions`, `LayerAssignment`): returns `SugiyamaLayout` after 4-phase cycle removal, layer assignment, edge-crossing reduction, and horizontal coordinate assignment with routed edge polylines.

## Geometry, post-processing & quality metrics (`geometry`, `metrics`)

- Types: `Point2`, `Point3`, `Layout2D`, `Layout3D` (with `bounds()`, `normalize(...)`, and `as_flat_f64()`).
- Component packing: `pack_components` (2D) and `pack_components_3d` (3D).
- Overlap removal: `remove_overlaps(&mut layout.coords, &radii, padding, max_iter)`.
- Quality evaluation: `layout_metrics(&net, &layout)` returns `LayoutMetrics` (`normalized_stress`, `edge_length_mean`, `edge_length_cv`, `edge_crossings`, `min_node_distance`, `aspect_ratio`).

## License

Apache-2.0. Redistributions must keep the attribution in `NOTICE`.
