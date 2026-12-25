//! Exact, deterministic graph matching algorithms for bipartite and general undirected graphs.
//!
//! Includes:
//! - [`bipartite_coloring`] and [`is_bipartite`]
//! - [`bipartite_maximum_matching`] (iterative Hopcroft–Karp, `O(E sqrt(V))`)
//! - [`bipartite_max_weight_matching`] (sparse primal-dual Hungarian / Jonker–Volgenant with
//!   lexicographic duals — zero big-M precision loss, handles arbitrary finite/negative `f64` weights)
//! - [`maximum_cardinality_matching`] (Edmonds' Blossom algorithm for general graphs)
//! - [`max_weight_matching`] (Edmonds / Galil primal-dual Blossom algorithm for general weighted graphs)
//! - [`greedy_weighted_matching`] (`O(M log M)` deterministic 1/2-approximation)
//! - [`min_edge_cover`] (Gallai minimum edge cover via maximum cardinality matching)

use crate::Network;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;

mod bipartite;
mod blossom_card;
mod blossom_weight;

pub use bipartite::{
    bipartite_coloring,
    is_bipartite,
    bipartite_maximum_matching,
    bipartite_max_weight_matching,
};
pub use blossom_card::maximum_cardinality_matching;
pub use blossom_weight::max_weight_matching;

const NONE_USIZE: usize = usize::MAX;
const NONE_U32: u32 = u32::MAX;

/// Errors returned by graph matching algorithms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatchingError {
    /// A bipartite-only matching algorithm was called on a graph containing an odd cycle.
    NotBipartite,
    /// An edge weight is NaN or infinite, or a matching edge is missing from the graph.
    InvalidWeight,
}

impl fmt::Display for MatchingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotBipartite => write!(f, "graph is not bipartite"),
            Self::InvalidWeight => write!(f, "invalid edge weight"),
        }
    }
}

impl std::error::Error for MatchingError {}

/// Canonical matching representation on an undirected [`Network`].
///
/// `pairs` contains each matched pair `(a, b)` with `a < b` sorted ascending by `a`.
/// `mate[u]` is `Some(v)` iff `u` is matched to `v`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matching {
    pub pairs: Vec<(u32, u32)>,
    pub mate: Vec<Option<u32>>,
}

impl Matching {
    fn from_mate_usize(mate_raw: &[usize]) -> Self {
        let n = mate_raw.len();
        let mut mate = vec![None; n];
        let mut pairs = Vec::new();
        for (u, &mv) in mate_raw.iter().enumerate() {
            if mv != NONE_USIZE {
                mate[u] = Some(mv as u32);
                if u < mv {
                    pairs.push((u as u32, mv as u32));
                }
            }
        }
        Self { pairs, mate }
    }

    /// Number of matched edges.
    #[inline]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Returns `true` if no edges are matched.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Total weight of the matching under `weight_fn`.
    pub fn weight_by<N, E>(
        &self,
        net: &Network<N, E>,
        mut weight_fn: impl FnMut(&E) -> f64,
    ) -> Result<f64, MatchingError> {
        let edges = net.edges();
        let mut total = 0.0;
        for &(a, b) in &self.pairs {
            let nbrs = net.neighbors(a).ok_or(MatchingError::InvalidWeight)?;
            let pos = nbrs
                .binary_search_by_key(&b, |nbr| nbr.node)
                .map_err(|_| MatchingError::InvalidWeight)?;
            let w = weight_fn(&edges[nbrs[pos].edge as usize]);
            if !w.is_finite() {
                return Err(MatchingError::InvalidWeight);
            }
            total += w;
        }
        Ok(total)
    }

    /// Check that `mate` and `pairs` form a valid, self-consistent matching of `net`.
    pub fn is_valid<N, E>(&self, net: &Network<N, E>) -> bool {
        let n = net.node_count();
        if self.mate.len() != n {
            return false;
        }
        let mut expected_pairs = Vec::with_capacity(self.pairs.len());
        for (u, &m) in self.mate.iter().enumerate() {
            if let Some(v) = m {
                let vi = v as usize;
                if vi >= n || vi == u || self.mate[vi] != Some(u as u32) {
                    return false;
                }
                if u < vi {
                    let Some(nbrs) = net.neighbors(u as u32) else {
                        return false;
                    };
                    if nbrs.binary_search_by_key(&v, |nbr| nbr.node).is_err() {
                        return false;
                    }
                    expected_pairs.push((u as u32, v));
                }
            }
        }
        expected_pairs == self.pairs
    }

    /// Check that the matching is valid and no edge can be added to enlarge it.
    pub fn is_maximal<N, E>(&self, net: &Network<N, E>) -> bool {
        if !self.is_valid(net) {
            return false;
        }
        for &(u, v) in net.endpoints() {
            if self.mate[u as usize].is_none() && self.mate[v as usize].is_none() {
                return false;
            }
        }
        true
    }

    /// Check that the matching is valid and covers every vertex of `net`.
    pub fn is_perfect<N, E>(&self, net: &Network<N, E>) -> bool {
        self.is_valid(net) && self.mate.iter().all(Option::is_some)
    }
}

// ============================================================================
// 6. Greedy Weighted Matching (O(M log M) 1/2-Approximation) & Min Edge Cover
// ============================================================================

/// Compute a deterministic `O(M log M)` greedy 1/2-approximation maximum-weight matching.
///
/// Positive-weight edges are considered in descending weight order (tie-broken by ascending
/// `(u, v)` endpoints). Non-positive edges are skipped.
pub fn greedy_weighted_matching<N, E>(
    net: &Network<N, E>,
    mut weight_fn: impl FnMut(&E) -> f64,
) -> Result<(Matching, f64), MatchingError> {
    let n = net.node_count();
    let m = net.edge_count();
    let mut candidates = Vec::with_capacity(m);
    for (&(u, v), data) in net.endpoints().iter().zip(net.edges().iter()) {
        let w = weight_fn(data);
        if !w.is_finite() {
            return Err(MatchingError::InvalidWeight);
        }
        if w > 0.0 {
            candidates.push((u, v, w));
        }
    }

    candidates.sort_unstable_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut mate = vec![NONE_USIZE; n];
    let mut total_weight = 0.0;
    for (u, v, w) in candidates {
        let ui = u as usize;
        let vi = v as usize;
        if mate[ui] == NONE_USIZE && mate[vi] == NONE_USIZE {
            mate[ui] = vi;
            mate[vi] = ui;
            total_weight += w;
        }
    }

    Ok((Matching::from_mate_usize(&mate), total_weight))
}

/// Compute a minimum-cardinality edge cover of `net` (matching `nx.min_edge_cover`).
///
/// Returns `None` if any vertex is isolated (degree 0), and `Some(edges)` with canonical
/// `(a < b)` pairs sorted ascending otherwise.
pub fn min_edge_cover<N, E>(net: &Network<N, E>) -> Option<Vec<(u32, u32)>> {
    let n = net.node_count();
    if n == 0 {
        return Some(Vec::new());
    }
    for u in 0..n as u32 {
        if net.degree_of(u).unwrap_or(0) == 0 {
            return None;
        }
    }

    let matching = maximum_cardinality_matching(net);
    let mut cover = matching.pairs;
    for (u, mate_opt) in matching.mate.iter().enumerate() {
        if mate_opt.is_none() {
            let nbr = net.neighbors(u as u32).unwrap()[0].node;
            let a = (u as u32).min(nbr);
            let b = (u as u32).max(nbr);
            cover.push((a, b));
        }
    }
    cover.sort_unstable();
    Some(cover)
}
