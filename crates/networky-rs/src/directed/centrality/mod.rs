//! Directed centrality measures matching NetworkX 3.5 definitions and
//! numerical values.
//!
//! All iterative solvers operate directly over [`DiNetwork`] dual-CSR rows with
//! preallocated scratch vectors (zero heap allocations inside iteration loops).
//! Multi-source shortest-path metrics use 64-lane bit-parallel MS-BFS
//! (closeness/harmonic) and predecessor-free dual-CSR Brandes (betweenness),
//! parallelized under `#[cfg(feature = "parallel")]` with bit-exact serial/parallel
//! parity across all thread counts.

use crate::CentralityError;
use crate::directed::structure::tarjan_raw_sccs;
use crate::directed::{CompactDiAdj, DiNetwork, DiTopology};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fmt;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

mod degree;
mod trophic;
mod spectral;
mod betweenness;
mod closeness;

pub use degree::{
    in_degree,
    out_degree,
    in_degree_centrality,
    out_degree_centrality,
    in_strength_by,
    out_strength_by,
    group_in_degree_centrality,
    group_out_degree_centrality,
};
pub use trophic::{
    trophic_levels,
    trophic_levels_by,
    trophic_differences,
    trophic_differences_by,
    trophic_incoherence_parameter,
    trophic_incoherence_parameter_by,
};
pub use spectral::{
    directed_pagerank,
    directed_pagerank_by,
    hits,
    hits_by,
    directed_katz,
    directed_katz_by,
    directed_eigenvector,
    directed_eigenvector_by,
};
pub use betweenness::{
    directed_betweenness_hops,
    directed_betweenness_by_distance,
    directed_edge_betweenness_hops,
    directed_edge_betweenness_by_distance,
};
pub use closeness::{
    directed_closeness,
    directed_closeness_outward,
    directed_harmonic_hops,
    directed_harmonic_outward_hops,
};

/// Errors returned by trophic structure calculations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrophicError {
    /// The graph has zero nodes.
    EmptyGraph,
    /// The graph has no basal nodes (nodes with in-degree 0).
    NoBasalNodes,
    /// At least one node is not reachable via directed paths from any basal node.
    UnreachableFromBasal,
    /// An edge weight was non-finite or non-positive.
    InvalidWeight(u32),
    /// Trophic incoherence requires at least one edge.
    NoEdges,
    /// The linear system for a strongly connected component failed to solve cleanly.
    SingularSystem,
    /// Intermediate values overflowed finite `f64` range.
    Overflow,
}

impl fmt::Display for TrophicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => write!(f, "trophic levels require a non-empty directed graph"),
            Self::NoBasalNodes => {
                write!(
                    f,
                    "graph has no basal nodes (nodes with no incoming edges)"
                )
            }
            Self::UnreachableFromBasal => write!(
                f,
                "trophic levels require every node to be reachable from a basal node"
            ),
            Self::InvalidWeight(id) => {
                write!(f, "edge {id} has a non-finite or non-positive trophic weight")
            }
            Self::NoEdges => {
                write!(f, "trophic incoherence parameter requires at least one edge")
            }
            Self::SingularSystem => write!(f, "trophic linear system is singular or ill-conditioned"),
            Self::Overflow => write!(f, "trophic computation exceeded finite numeric range"),
        }
    }
}

impl std::error::Error for TrophicError {}

impl From<TrophicError> for CentralityError {
    fn from(err: TrophicError) -> Self {
        match err {
            TrophicError::EmptyGraph => Self::EmptyGraph,
            TrophicError::NoBasalNodes => {
                Self::InvalidParameter("graph has no basal nodes (nodes with in-degree 0)")
            }
            TrophicError::UnreachableFromBasal => Self::InvalidParameter(
                "trophic levels require every node to be reachable from a basal node",
            ),
            TrophicError::InvalidWeight(id) => Self::InvalidStrength(id),
            TrophicError::NoEdges => {
                Self::InvalidParameter("trophic incoherence requires at least one edge")
            }
            TrophicError::SingularSystem => Self::IllConditioned,
            TrophicError::Overflow => Self::Overflow,
        }
    }
}

/// L1-normalized hub and authority scores returned by [`hits`] and [`hits_by`].
#[derive(Clone, Debug, PartialEq)]
pub struct HitsScores {
    pub hubs: Vec<f64>,
    pub authorities: Vec<f64>,
}

// ============================================================================
// 7. DiCentrality Trait
// ============================================================================

/// Ergonomic centrality methods for [`DiNetwork`].
///
/// Note: per-node degree queries live directly on [`DiNetwork`] as `in_degree(u)`
/// and `out_degree(u)`; the whole-graph degree vectors are exposed here as
/// [`DiCentrality::in_degrees`] and [`DiCentrality::out_degrees`] (or via the
/// free functions [`in_degree`] and [`out_degree`]).
pub trait DiCentrality {
    type Node;
    type Edge;

    fn in_degrees(&self) -> Vec<u32>;
    fn out_degrees(&self) -> Vec<u32>;
    fn in_degree_centrality(&self) -> Vec<f64>;
    fn out_degree_centrality(&self) -> Vec<f64>;
    fn in_strength_by(&self, weight: impl Fn(&Self::Edge) -> f64)
        -> Result<Vec<f64>, CentralityError>;
    fn out_strength_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
    ) -> Result<Vec<f64>, CentralityError>;

    fn group_in_degree_centrality(&self, group: &[u32]) -> Result<f64, CentralityError>;
    fn group_out_degree_centrality(&self, group: &[u32]) -> Result<f64, CentralityError>;

    fn trophic_levels(&self) -> Result<Vec<f64>, TrophicError>;
    fn trophic_levels_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
    ) -> Result<Vec<f64>, TrophicError>;
    fn trophic_differences(&self) -> Result<Vec<f64>, TrophicError>;
    fn trophic_differences_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
    ) -> Result<Vec<f64>, TrophicError>;
    fn trophic_incoherence_parameter(&self, cannibalism: bool) -> Result<f64, TrophicError>;
    fn trophic_incoherence_parameter_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        cannibalism: bool,
    ) -> Result<f64, TrophicError>;

    fn directed_pagerank(
        &self,
        alpha: f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError>;
    fn directed_pagerank_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        alpha: f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError>;
    fn hits(&self, tol: f64, max_iter: usize) -> Result<HitsScores, CentralityError>;
    fn hits_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<HitsScores, CentralityError>;

    fn directed_katz(
        &self,
        alpha: f64,
        beta: f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError>;
    fn directed_katz_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        alpha: f64,
        beta: f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError>;
    fn directed_eigenvector(&self, tol: f64, max_iter: usize) -> Result<Vec<f64>, CentralityError>;
    fn directed_eigenvector_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError>;

    fn directed_betweenness_hops(&self) -> Result<Vec<f64>, CentralityError>;
    fn directed_betweenness_by_distance(
        &self,
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<Vec<f64>, CentralityError>;
    fn directed_edge_betweenness_hops(&self) -> Result<Vec<f64>, CentralityError>;
    fn directed_edge_betweenness_by_distance(
        &self,
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<Vec<f64>, CentralityError>;

    fn directed_closeness(&self) -> Vec<f64>;
    fn directed_closeness_outward(&self) -> Vec<f64>;
    fn directed_harmonic_hops(&self) -> Vec<f64>;
    fn directed_harmonic_outward_hops(&self) -> Vec<f64>;
}

impl<N, E> DiCentrality for DiNetwork<N, E> {
    type Node = N;
    type Edge = E;

    fn in_degrees(&self) -> Vec<u32> {
        in_degree(self)
    }
    fn out_degrees(&self) -> Vec<u32> {
        out_degree(self)
    }
    fn in_degree_centrality(&self) -> Vec<f64> {
        in_degree_centrality(self)
    }
    fn out_degree_centrality(&self) -> Vec<f64> {
        out_degree_centrality(self)
    }
    fn in_strength_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
    ) -> Result<Vec<f64>, CentralityError> {
        in_strength_by(self, weight)
    }
    fn out_strength_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
    ) -> Result<Vec<f64>, CentralityError> {
        out_strength_by(self, weight)
    }

    fn group_in_degree_centrality(&self, group: &[u32]) -> Result<f64, CentralityError> {
        group_in_degree_centrality(self, group)
    }
    fn group_out_degree_centrality(&self, group: &[u32]) -> Result<f64, CentralityError> {
        group_out_degree_centrality(self, group)
    }

    fn trophic_levels(&self) -> Result<Vec<f64>, TrophicError> {
        trophic_levels(self)
    }
    fn trophic_levels_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
    ) -> Result<Vec<f64>, TrophicError> {
        trophic_levels_by(self, weight)
    }
    fn trophic_differences(&self) -> Result<Vec<f64>, TrophicError> {
        trophic_differences(self)
    }
    fn trophic_differences_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
    ) -> Result<Vec<f64>, TrophicError> {
        trophic_differences_by(self, weight)
    }
    fn trophic_incoherence_parameter(&self, cannibalism: bool) -> Result<f64, TrophicError> {
        trophic_incoherence_parameter(self, cannibalism)
    }
    fn trophic_incoherence_parameter_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        cannibalism: bool,
    ) -> Result<f64, TrophicError> {
        trophic_incoherence_parameter_by(self, weight, cannibalism)
    }

    fn directed_pagerank(
        &self,
        alpha: f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError> {
        directed_pagerank(self, alpha, tol, max_iter)
    }
    fn directed_pagerank_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        alpha: f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError> {
        directed_pagerank_by(self, weight, alpha, tol, max_iter)
    }
    fn hits(&self, tol: f64, max_iter: usize) -> Result<HitsScores, CentralityError> {
        hits(self, tol, max_iter)
    }
    fn hits_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<HitsScores, CentralityError> {
        hits_by(self, weight, tol, max_iter)
    }

    fn directed_katz(
        &self,
        alpha: f64,
        beta: f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError> {
        directed_katz(self, alpha, beta, tol, max_iter)
    }
    fn directed_katz_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        alpha: f64,
        beta: f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError> {
        directed_katz_by(self, weight, alpha, beta, tol, max_iter)
    }
    fn directed_eigenvector(&self, tol: f64, max_iter: usize) -> Result<Vec<f64>, CentralityError> {
        directed_eigenvector(self, tol, max_iter)
    }
    fn directed_eigenvector_by(
        &self,
        weight: impl Fn(&Self::Edge) -> f64,
        tol: f64,
        max_iter: usize,
    ) -> Result<Vec<f64>, CentralityError> {
        directed_eigenvector_by(self, weight, tol, max_iter)
    }

    fn directed_betweenness_hops(&self) -> Result<Vec<f64>, CentralityError> {
        directed_betweenness_hops(self)
    }
    fn directed_betweenness_by_distance(
        &self,
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<Vec<f64>, CentralityError> {
        directed_betweenness_by_distance(self, cost)
    }
    fn directed_edge_betweenness_hops(&self) -> Result<Vec<f64>, CentralityError> {
        directed_edge_betweenness_hops(self)
    }
    fn directed_edge_betweenness_by_distance(
        &self,
        cost: impl Fn(&Self::Edge) -> u32,
    ) -> Result<Vec<f64>, CentralityError> {
        directed_edge_betweenness_by_distance(self, cost)
    }

    fn directed_closeness(&self) -> Vec<f64> {
        directed_closeness(self)
    }
    fn directed_closeness_outward(&self) -> Vec<f64> {
        directed_closeness_outward(self)
    }
    fn directed_harmonic_hops(&self) -> Vec<f64> {
        directed_harmonic_hops(self)
    }
    fn directed_harmonic_outward_hops(&self) -> Vec<f64> {
        directed_harmonic_outward_hops(self)
    }
}

// ============================================================================
// Validation & numeric helpers
// ============================================================================

fn collect_nonneg_weights<E>(
    edges: &[E],
    weight: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, CentralityError> {
    let mut weights = Vec::with_capacity(edges.len());
    for (id, data) in edges.iter().enumerate() {
        let w = weight(data);
        if !w.is_finite() || w < 0.0 {
            return Err(CentralityError::InvalidStrength(id as u32));
        }
        weights.push(w);
    }
    Ok(weights)
}

fn collect_positive_costs<E>(
    edges: &[E],
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<u32>, CentralityError> {
    edges
        .iter()
        .enumerate()
        .map(|(id, data)| match cost(data) {
            0 => Err(CentralityError::ZeroDistance(id as u32)),
            c => Ok(c),
        })
        .collect()
}

fn validate_iter_tol(tol: f64, max_iter: usize) -> Result<(), CentralityError> {
    if max_iter == 0 {
        return Err(CentralityError::InvalidParameter(
            "max_iter must be at least 1",
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(CentralityError::InvalidParameter(
            "tol must be finite and positive",
        ));
    }
    Ok(())
}

fn validate_pagerank_params(
    alpha: f64,
    tol: f64,
    max_iter: usize,
) -> Result<(), CentralityError> {
    validate_iter_tol(tol, max_iter)?;
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(CentralityError::InvalidParameter(
            "alpha must be finite in 0..=1",
        ));
    }
    Ok(())
}

fn validate_katz_params(
    alpha: f64,
    beta: f64,
    tol: f64,
    max_iter: usize,
) -> Result<(), CentralityError> {
    validate_iter_tol(tol, max_iter)?;
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(CentralityError::InvalidParameter(
            "alpha must be finite and non-negative",
        ));
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(CentralityError::InvalidParameter(
            "beta must be finite and non-negative",
        ));
    }
    Ok(())
}

fn normalize_l2(values: &mut [f64]) -> Result<(), CentralityError> {
    let mut max_abs = 0.0f64;
    for &v in values.iter() {
        if !v.is_finite() {
            return Err(CentralityError::Overflow);
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return Ok(());
    }
    let sum_sq: f64 = values
        .iter()
        .map(|&v| {
            let s = v / max_abs;
            s * s
        })
        .sum();
    let norm = max_abs * sum_sq.sqrt();
    if !norm.is_finite() {
        return Err(CentralityError::Overflow);
    }
    let inv = 1.0 / norm;
    if inv.is_finite() {
        for v in values.iter_mut() {
            *v *= inv;
        }
    } else {
        for v in values.iter_mut() {
            *v /= norm;
        }
    }
    Ok(())
}
