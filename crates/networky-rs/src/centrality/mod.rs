//! Centrality on NetworkY graphs. Node scores follow node IDs. Edge scores
//! follow the canonical order of [`Network::endpoints`].
//! A weight is used only when the caller provides an explicit interpretation.
//!
//! Call centrality methods directly on [`Network`] (or via the [`Centrality`]
//! trait). Use [`path_scores`] to compute four measures in one traversal per
//! source and [`current_flow`] to share an electrical solve. Shortest path
//! distances are positive integer costs. Influence, conductance and transition
//! strength are separate quantities. Every algorithm is deterministic for fixed
//! inputs. Sampling routines take the chosen IDs or pairs explicitly.
//!
//! ```
//! use networky::{Network, degree, strength_by, betweenness_hops};
//! let g = Network::from_parts(vec![(); 3], [(0, 1, 0.25), (1, 2, 0.75)])?;
//! assert_eq!(degree(&g), [1, 2, 1]);
//! assert_eq!(strength_by(&g, |&w| w)?, [0.25, 1.0, 0.75]);
//! assert_eq!(betweenness_hops(&g)?, [0.0, 1.0, 0.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::Network;
use std::fmt;

mod distance;
mod forest;
pub use distance::*;

mod paths;
pub use paths::*;
mod kadabra;
pub use kadabra::*;
mod sampled;

#[cfg(feature = "parallel")]
mod parallel_paths;
#[cfg(feature = "parallel")]
pub use parallel_paths::{ParallelCentrality, betweenness_sampled_parallel};

mod iterative;
pub use iterative::*;

mod spectral;
pub use spectral::*;

mod incremental;
pub use incremental::*;

mod reaching;
pub use reaching::*;

mod group;
pub use group::*;

mod walks;
pub use walks::*;

mod flow;
/// Alias for [current_flow_closeness] in the electrical definition of information centrality.
pub use flow::current_flow_closeness as information;
pub use flow::*;

mod local;
pub use local::*;

mod influence;
pub use influence::*;

mod nonbacktracking;
pub use nonbacktracking::*;

mod curvature;
pub use curvature::*;

mod social;
pub use social::*;

// Keep the method and free-function signatures in sync. The implementation
// of each algorithm lives in the free function linked in the method docs.
macro_rules! methods {
    ($(fn $method:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty;)*) => {
        /// Import this trait to call centralities directly on a network.
        ///
        /// ```
        /// use networky::Network;
        /// use networky::Centrality;
        ///
        /// let mut net = Network::builder(4);
        /// net.add_edge(0, 1)?;
        /// net.add_edges([(1, 2), (2, 3)])?;
        /// let g = net.build()?;
        /// assert_eq!(g.degree(), [1, 2, 2, 1]);
        /// assert_eq!(g.closeness(), [0.5, 0.75, 0.75, 0.5]);
        /// # Ok::<(), networky::NetworkError>(())
        /// ```
        pub trait Centrality {
            type Node;
            type Edge;
            $(
                #[doc = concat!("See [`", stringify!($method), "`].")]
                fn $method(&self, $($arg: $ty),*) -> $ret;
            )*
        }
        impl<N,E> Centrality for Network<N,E> {
            type Node = N;
            type Edge = E;
            $(
                fn $method(&self, $($arg: $ty),*) -> $ret {
                    $method(self, $($arg),*)
                }
            )*
        }
    };
}

methods! {
    fn degree() -> Vec<u32>;
    fn degree_centrality() -> Vec<f64>;
    fn strength_by(strength: impl Fn(&Self::Edge) -> f64) -> Result<Vec<f64>, Error>;
    fn laplacian() -> Result<Vec<f64>, Error>;
    fn laplacian_by(strength: impl Fn(&Self::Edge) -> f64) -> Result<Vec<f64>, Error>;
    fn dispersion(u: u32, v: u32) -> Result<f64, Error>;
    fn dispersions() -> Vec<[f64; 2]>;
    fn voterank(limit: usize) -> Vec<u32>;

    fn closeness() -> Vec<f64>;
    fn closeness_by_distance(cost: impl Fn(&Self::Edge) -> u32) -> Result<Vec<f64>, Error>;
    fn closeness_index() -> ClosenessIndex<'_, Self::Node, Self::Edge>;
    fn harmonic_hops() -> Vec<f64>;
    fn harmonic_by_distance(cost: impl Fn(&Self::Edge) -> u32) -> Result<Vec<f64>, Error>;
    fn path_scores() -> Result<PathScores, Error>;
    fn path_scores_by_distance(cost: impl Fn(&Self::Edge) -> u32) -> Result<PathScores, Error>;

    fn betweenness_hops() -> Result<Vec<f64>, Error>;
    fn betweenness_with(options: BetweennessOptions) -> Result<Vec<f64>, Error>;
    fn betweenness_by_distance(cost: impl Fn(&Self::Edge) -> u32) -> Result<Vec<f64>, Error>;
    fn betweenness_by_distance_with(
        cost: impl Fn(&Self::Edge) -> u32,
        options: BetweennessOptions,
    ) -> Result<Vec<f64>, Error>;
    fn edge_betweenness_hops() -> Result<Vec<f64>, Error>;
    fn edge_betweenness_by_distance(cost: impl Fn(&Self::Edge) -> u32) -> Result<Vec<f64>, Error>;
    fn betweenness_sampled(sources: &[u32]) -> Result<Vec<f64>, Error>;
    fn betweenness_sampled_by_distance(
        sources: &[u32],
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<Vec<f64>, Error>;
    fn betweenness_kadabra(epsilon: f64, delta: f64, seed: u64) -> Result<KadabraResult, Error>;
    fn betweenness_kadabra_with(options: KadabraOptions) -> Result<KadabraResult, Error>;
    fn betweenness_subset(pairs: Pairs<'_>) -> Result<Vec<f64>, Error>;
    fn betweenness_subset_by_distance(
        pairs: Pairs<'_>,
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<Vec<f64>, Error>;
    fn edge_betweenness_subset(pairs: Pairs<'_>) -> Result<Vec<f64>, Error>;
    fn edge_betweenness_subset_by_distance(
        pairs: Pairs<'_>,
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<Vec<f64>, Error>;

    fn load_hops() -> Result<Vec<f64>, Error>;
    fn load_by_distance(cost: impl Fn(&Self::Edge) -> u32) -> Result<Vec<f64>, Error>;
    fn edge_load() -> Result<Vec<f64>, Error>;
    fn percolation(states: &[f64]) -> Result<Vec<f64>, Error>;
    fn percolation_by_distance(
        states: &[f64],
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<Vec<f64>, Error>;

    fn spectral() -> Spectral;
    fn eigenvector() -> Result<Vec<f64>, Error>;
    fn eigenvector_with(max_iter: usize, tol: f64) -> Result<Vec<f64>, Error>;
    fn eigenvector_by(
        strength: impl Fn(&Self::Edge) -> f64,
        max_iter: usize,
        tol: f64,
    ) -> Result<Vec<f64>, Error>;
    fn katz() -> Result<Vec<f64>, Error>;
    fn katz_by(
        strength: impl Fn(&Self::Edge) -> f64,
        alpha: f64,
        beta: f64,
        max_iter: usize,
        tol: f64,
    ) -> Result<Vec<f64>, Error>;
    fn pagerank() -> Result<Vec<f64>, Error>;
    fn pagerank_with(alpha: f64, max_iter: usize, tol: f64) -> Result<Vec<f64>, Error>;
    fn pagerank_by(
        strength: impl Fn(&Self::Edge) -> f64,
        alpha: f64,
        max_iter: usize,
        tol: f64,
    ) -> Result<Vec<f64>, Error>;

    fn current_flow() -> Result<CurrentFlow<'_>, Error>;
    fn current_flow_by(strength: impl Fn(&Self::Edge) -> f64) -> Result<CurrentFlow<'_>, Error>;
    fn current_flow_closeness() -> Result<Vec<f64>, Error>;
    fn information() -> Result<Vec<f64>, Error>;
    fn current_flow_betweenness() -> Result<Vec<f64>, Error>;
    fn edge_current_flow_betweenness() -> Result<Vec<f64>, Error>;
    fn second_order() -> Result<Vec<f64>, Error>;

    fn subgraph() -> Result<Vec<f64>, Error>;
    fn estrada_index() -> Result<f64, Error>;
    fn communicability_betweenness() -> Result<Vec<f64>, Error>;

    fn local_reaching() -> Result<Vec<f64>, Error>;
    fn local_reaching_by(strength: impl Fn(&Self::Edge) -> f64) -> Result<Vec<f64>, Error>;
    fn global_reaching() -> Result<f64, Error>;
    fn global_reaching_by(strength: impl Fn(&Self::Edge) -> f64) -> Result<f64, Error>;

    fn group_degree(group: &[u32]) -> Result<f64, Error>;
    fn group_closeness(group: &[u32]) -> Result<f64, Error>;
    fn group_closeness_by_distance(
        group: &[u32],
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<f64, Error>;
    fn group_betweenness(group: &[u32]) -> Result<f64, Error>;
    fn group_betweenness_by_distance(
        group: &[u32],
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<f64, Error>;
    fn prominent_group(size: usize, max_candidates: usize) -> Result<ProminentGroup, Error>;

    fn collective_influence(radius: usize) -> Result<Vec<u64>, Error>;
    fn collective_influence_dismantle(radius: usize, limit: usize) -> Result<Vec<u32>, Error>;
    fn dismantling_curve(removal_order: &[u32]) -> Result<DismantlingCurve, Error>;
    fn onion_decomposition() -> OnionDecomposition;
    fn core_number() -> Vec<u32>;

    fn nonbacktracking() -> Result<NonBacktrackingResult, Error>;
    fn nonbacktracking_with(max_iter: usize, tol: f64) -> Result<NonBacktrackingResult, Error>;

    fn forman_ricci() -> Vec<f64>;
    fn forman_ricci_augmented() -> Vec<f64>;
    fn forman_ricci_node() -> Vec<f64>;
    fn forman_ricci_augmented_node() -> Vec<f64>;
    fn ollivier_ricci(alpha: f64) -> Result<Vec<f64>, Error>;
    fn ollivier_ricci_node(alpha: f64) -> Result<Vec<f64>, Error>;

    fn bonacich_power(beta: f64, max_iter: usize, tol: f64) -> Result<Vec<f64>, Error>;
    fn effective_size() -> Vec<f64>;
    fn effective_size_by(strength: impl Fn(&Self::Edge) -> f64) -> Result<Vec<f64>, Error>;
    fn constraint() -> Vec<f64>;
    fn constraint_by(strength: impl Fn(&Self::Edge) -> f64) -> Result<Vec<f64>, Error>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidStrength(u32),
    ZeroDistance(u32),
    Overflow,
    InvalidScores,
    EmptyGraph,
    Disconnected,
    IllConditioned,
    InvalidParameter(&'static str),
    NoConvergence { iterations: usize },
    TooLarge { nodes: usize, limit: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidStrength(id) => {
                write!(f, "edge {id} has an invalid strength for this measure")
            }
            Self::ZeroDistance(id) => write!(f, "edge {id} needs positive distance"),
            Self::Overflow => write!(f, "centrality computation exceeded numeric range"),
            Self::InvalidScores => write!(f, "ranking needs finite scores indexed by u32 node IDs"),
            Self::EmptyGraph => write!(f, "this metric needs at least one node"),
            Self::Disconnected => write!(f, "this metric needs a connected network"),
            Self::IllConditioned => {
                write!(f, "conductances exceed the stable range of this solver")
            }
            Self::InvalidParameter(message) => f.write_str(message),
            Self::NoConvergence { iterations } => {
                write!(f, "no convergence in {iterations} iterations")
            }
            Self::TooLarge { nodes, limit } => {
                write!(f, "dense computation limited to {limit} nodes, got {nodes}")
            }
        }
    }
}

impl std::error::Error for Error {}

/// Number of incident edges, including zero for isolated nodes.
pub fn degree<N, E>(g: &Network<N, E>) -> Vec<u32> {
    g.rows().map(|row| row.len() as u32).collect()
}

/// Degree divided by the number of possible neighbours. A singleton scores one,
/// matching the convention used by NetworkX.
pub fn degree_centrality<N, E>(g: &Network<N, E>) -> Vec<f64> {
    if g.node_count() <= 1 {
        return vec![1.0; g.node_count()];
    }
    let denominator = (g.node_count() - 1) as f64;
    g.rows().map(|row| row.len() as f64 / denominator).collect()
}

fn collect_strengths<E>(edges: &[E], strength: impl Fn(&E) -> f64) -> Result<Vec<f64>, Error> {
    let mut weights = Vec::with_capacity(edges.len());
    for (id, data) in edges.iter().enumerate() {
        let w = strength(data);
        if !w.is_finite() || w < 0.0 {
            return Err(Error::InvalidStrength(id as u32));
        }
        weights.push(w);
    }
    Ok(weights)
}

/// Sum of incident strengths. Read each undirected edge once.
pub fn strength_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, Error> {
    let mut scores = vec![0.0; g.node_count()];
    for (id, (&(a, b), data)) in g.endpoints().iter().zip(g.edges()).enumerate() {
        let w = strength(data);
        if !w.is_finite() || w < 0.0 {
            return Err(Error::InvalidStrength(id as u32));
        }
        for u in [a, b] {
            let value = &mut scores[u as usize];
            *value += w;
            if !value.is_finite() {
                return Err(Error::Overflow);
            }
        }
    }
    Ok(scores)
}

/// Return node IDs from highest to lowest score. Equal scores use ascending IDs.
pub fn rank(scores: &[f64]) -> Result<Vec<u32>, Error> {
    let n = u32::try_from(scores.len()).map_err(|_| Error::InvalidScores)?;
    if scores.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidScores);
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        scores[b as usize]
            .partial_cmp(&scores[a as usize])
            .unwrap()
            .then(a.cmp(&b))
    });
    Ok(order)
}
