//! High-performance, zero-unsafe 2D and 3D graph layout algorithms for [`networky::Network`]
//! and directed acyclic graphs.
//!
//! # Algorithms
//! - **Force-directed** ([`force`]): [`force_atlas2`], [`force_atlas2_3d`],
//!   [`fruchterman_reingold`], [`fruchterman_reingold_3d`] backed by a flat-array
//!   Barnes–Hut [`QuadTree`] / [`OctTree`] ([`barnes_hut`]).
//! - **Stress & MDS** ([`mds`]): [`pivot_mds`], [`pivot_mds_3d`], [`stress_sgd`],
//!   [`stress_sgd_3d`].
//! - **Spectral** ([`spectral`]): [`spectral_layout_2d`], [`spectral_layout_3d`].
//! - **Community & Geometric** ([`structured`]): [`community_layout`] (Leiden backbone),
//!   [`circular_layout`], [`onion_shell_layout`], [`radial_tree_layout`].
//! - **Hierarchical DAG** ([`sugiyama`]): 4-phase [`sugiyama_layout`] with cycle removal,
//!   layering, crossing reduction, and routed edge polylines.
//! - **Post-processing & Quality** ([`metrics`]): [`remove_overlaps`], [`layout_metrics`],
//!   and [`pack_components`] / [`pack_components_3d`].
#![forbid(unsafe_code)]

pub mod barnes_hut;
pub mod extra;
pub mod force;
pub mod geometry;
pub mod mds;
pub mod metrics;
pub mod rng;
pub mod spectral;
pub mod structured;
pub mod sugiyama;

pub use barnes_hut::{OctTree, QuadTree};
pub use extra::{
    CommunityRingOptions, ConcentricOptions, MultilevelOptions, MultipartiteOptions, arc_layout,
    bipartite_layout, community_ring_layout, concentric_layout, hive_plot_layout,
    hyperbolic_poincare_layout, multilevel_layout, multilevel_layout_with_callback,
    multipartite_layout, spiral_layout,
};
pub use force::{
    ForceAtlas2Options, FruchtermanReingoldOptions, force_atlas2, force_atlas2_3d,
    force_atlas2_3d_warm, force_atlas2_with_callback, fruchterman_reingold,
    fruchterman_reingold_3d, fruchterman_reingold_with_callback,
};
pub use geometry::{
    Layout2D, Layout3D, Point2, Point3, pack_components, pack_components_3d,
};
pub use mds::{
    PivotMdsOptions, StressSgdOptions, pivot_mds, pivot_mds_3d, stress_sgd, stress_sgd_3d,
    stress_sgd_with_callback,
};
pub use metrics::{LayoutMetrics, layout_metrics, remove_overlaps};
pub use rng::{Mulberry32, SplitMix64};
pub use spectral::{SpectralOptions, spectral_layout_2d, spectral_layout_3d};
pub use structured::{
    CircularOrder, CommunityLayoutOptions, OnionShellOptions, circular_layout, community_layout,
    onion_shell_layout, radial_tree_layout,
};
pub use sugiyama::{
    LayerAssignment, SugiyamaLayout, SugiyamaOptions, sugiyama_layout, sugiyama_layout_directed,
};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;
