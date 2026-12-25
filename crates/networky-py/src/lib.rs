//! Python bindings for the `networky` crate family.
//!
//! The extension module is private (`networky._networky`). The Python package re-exports
//! its contents under `networky`, `networky.generators`, `networky.layout`, `networky.io`
//! and `networky.hyper`.

mod convert;
mod directed;
mod generators;
mod hyper;
mod io;
mod layout;
mod network;

use pyo3::prelude::*;

#[pymodule]
mod _networky {
    use super::*;

    #[pymodule_export]
    use directed::DiNetwork;
    #[pymodule_export]
    use generators::{
        barabasi_albert, binary_tree, complete_graph, directed_scale_free, erdos_renyi,
        florentine_families, karate_club, karate_club_factions, layered_dag, random_dag,
        ring_lattice, square_lattice, star_graph, stochastic_block_model, watts_strogatz,
    };
    #[pymodule_export]
    use hyper::{
        Hypergraph, davis_southern_women, planted_hypergraph, random_simplicial_complex,
        random_uniform_hypergraph,
    };
    #[pymodule_export]
    use io::{read, read_str, write, write_str};
    #[pymodule_export]
    use layout::{
        LayoutMetrics, SugiyamaLayout, arc, bipartite, circular, community, community_ring,
        concentric, force_atlas2, force_atlas2_3d, fruchterman_reingold, fruchterman_reingold_3d,
        hive_plot, hyperbolic_poincare, layout_metrics, multilevel, multipartite, onion_shell,
        pivot_mds, pivot_mds_3d, radial_tree, remove_overlaps, spectral, spectral_3d, spiral,
        stress_sgd, stress_sgd_3d, sugiyama,
    };
    #[pymodule_export]
    use network::{Network, Partition};

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))
    }
}
