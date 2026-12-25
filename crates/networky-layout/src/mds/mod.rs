//! Multidimensional scaling and stress-minimization graph layouts:
//! PivotMDS (Brandes & Pich 2007) and Stress Majorization via SGD (Zheng, Pawar & Goodman 2019).

mod pivot_mds;
mod stress_pairs;
mod stress_sgd;

pub use pivot_mds::{pivot_mds, pivot_mds_3d};
pub(crate) use pivot_mds::{
    jacobi_symmetric_eigen, pivot_mds_2d_graph, pivot_mds_3d_graph, select_maxmin_pivots,
};
pub use stress_sgd::{stress_sgd, stress_sgd_3d, stress_sgd_with_callback};
pub(crate) use stress_sgd::stress_sgd_2d_graph;

use crate::geometry::Point2;

/// Configuration for [`pivot_mds`] and [`pivot_mds_3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PivotMdsOptions {
    /// Number of landmark pivots (`min(n, pivots)` used per component).
    pub pivots: usize,
    /// Deterministic seed for initial peripheral pivot selection.
    pub seed: u64,
    /// Padding between packed disconnected components.
    pub component_padding: f64,
}

impl Default for PivotMdsOptions {
    fn default() -> Self {
        Self {
            pivots: 50,
            seed: 42,
            component_padding: 1.5,
        }
    }
}

/// Configuration for [`stress_sgd`] and [`stress_sgd_3d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StressSgdOptions<'a> {
    /// Number of SGD epochs (default `30`).
    pub iterations: usize,
    /// Final step-size ratio `eps` in the exponential cooling schedule (default `0.1`).
    pub eps: f64,
    /// Use exact all-pairs BFS distances when `N <= exact_threshold`; switch to
    /// pivot-sparse landmark stress for larger components (default `2_000`).
    pub exact_threshold: usize,
    /// Number of maxmin landmark pivots used when `N > exact_threshold` (default `50`).
    pub sparse_pivots: usize,
    /// Deterministic PRNG seed for constraint shuffling and PivotMDS initialization.
    pub seed: u64,
    /// Padding between packed disconnected components.
    pub component_padding: f64,
    /// Optional 2D warm-start coordinates (defaults to PivotMDS when `None`).
    pub initial: Option<&'a [Point2]>,
}

impl Default for StressSgdOptions<'_> {
    fn default() -> Self {
        Self {
            iterations: 30,
            eps: 0.1,
            exact_threshold: 2_000,
            sparse_pivots: 50,
            seed: 42,
            component_padding: 1.5,
            initial: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::stress_pairs::build_stress_pairs;
    use super::*;
    use crate::geometry::CompactGraph;
    use networky::Network;
    use std::collections::HashSet;

    #[test]
    fn sparse_stress_pairs_deduplicated_on_c4() {
        let net = Network::from_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
        let graph = CompactGraph::from_network(&net);

        for k in [2usize, 4] {
            let (pairs, is_sparse) = build_stress_pairs(
                &graph,
                StressSgdOptions {
                    exact_threshold: 0,
                    sparse_pivots: k,
                    ..Default::default()
                },
            );
            assert!(is_sparse);
            // C4 has 6 total unordered pairs (4 edges + 2 diagonals); none may repeat.
            assert_eq!(
                pairs.len(),
                6,
                "expected 6 unique pairs on C4 for k={k}, got {pairs:?}"
            );
            let mut seen = HashSet::new();
            for p in &pairs {
                assert!(p.u < p.v, "pair not canonicalized: {p:?}");
                assert!(seen.insert((p.u, p.v)), "duplicate pair: {p:?}");
                assert!(p.u_ratio > 0.0 && p.u_ratio <= 0.5);
                assert!(p.v_ratio > 0.0 && p.v_ratio <= 0.5);
            }
            if k == 4 {
                for p in &pairs {
                    assert_eq!(p.u_ratio, 0.5);
                    assert_eq!(p.v_ratio, 0.5);
                }
            }
        }
    }
}
