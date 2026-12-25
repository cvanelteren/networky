//! Higher-order spectral, tensor eigenvector, nonlinear coupled node–edge, and random-walk
//! PageRank centralities on hypergraphs.
//!
//! Includes:
//! - **CEC, ZEC, HEC** (*Benson, SIAM Review 2019*): clique-expansion, Z-eigenvector
//!   (adaptive SS-HOPM, *Kolda & Mayo 2011*), and H-eigenvector (shifted Ng–Qi–Zhou).
//! - **Nonlinear coupled node–edge centrality** (*Tudisco & Higham, Nature Communications 2021*).
//! - **Hypergraph PageRank** (*Zhou–Huang–Schölkopf 2006 / Chitra–Raphael 2019*).
//!
//! Every solver operates directly on the dual CSR incidence arrays in `O(nnz)` per iteration
//! with zero heap allocations inside the iteration loop.

use crate::{HyperError, HyperTopology, Hypergraph};

mod tensor;
mod zec;
mod nonlinear;
mod pagerank;

use nonlinear::validate_weights;
use tensor::{tensor_contract_general_scaled, tensor_contract_uniform_scaled};

pub use tensor::{cec_centrality, cec_centrality_with, hec_centrality, hec_centrality_with};
pub use zec::{zec_centrality, zec_centrality_with};
pub use nonlinear::{
    nonlinear_centrality,
    nonlinear_centrality_weighted,
    nonlinear_centrality_custom,
};
pub use pagerank::{hyper_pagerank, hyper_pagerank_with, hyper_pagerank_weighted};

const DEFAULT_EIGEN_MAX_ITER: usize = 5_000;
const DEFAULT_EIGEN_TOL: f64 = 1e-11;
const DEFAULT_PAGERANK_ALPHA: f64 = 0.85;
const DEFAULT_PAGERANK_MAX_ITER: usize = 100;
const DEFAULT_PAGERANK_TOL: f64 = 1e-6;

/// Result of an eigenvector centrality computation (CEC, ZEC, or HEC).
#[derive(Clone, Debug, PartialEq)]
pub struct EigenCentrality {
    /// Non-negative vertex centrality scores normalized to `||scores||_1 = 1`
    /// (empty when `node_count() == 0`).
    pub scores: Vec<f64>,
    /// Associated eigenvalue `lambda` under L1-normalized `scores`.
    pub eigenvalue: f64,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Fixed-point equation residual at termination.
    pub residual: f64,
}

/// Built-in nonlinear regimes for Tudisco & Higham (2021) coupled node–edge centrality.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NonlinearRegime {
    /// Linear HITS-style centrality: `f(y)=y, g(z)=z, phi(x)=x, psi(z)=z`.
    Linear,
    /// Multiplicative log-exp centrality: `f(y)=y, g(z)=z^(1/(alpha+1)), phi(x)=ln(x), psi(z)=exp(z)`.
    /// On a `k`-uniform hypergraph with `alpha = k - 1`, matches HEC.
    LogExp { alpha: f64 },
    /// Soft-max (`L_p` norm) centrality: `f(y)=y, g(z)=z, phi(x)=x^p, psi(z)=z^(1/p)`.
    Max { p: f64 },
    /// Homogeneous power exponents: `f(y)=y^p, g(z)=z^q, phi(x)=x^r, psi(z)=z^s`.
    Power { p: f64, q: f64, r: f64, s: f64 },
}

/// Convergence options for [`nonlinear_centrality`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonlinearOptions {
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for NonlinearOptions {
    fn default() -> Self {
        Self {
            max_iter: DEFAULT_EIGEN_MAX_ITER,
            tol: DEFAULT_EIGEN_TOL,
        }
    }
}

/// Result of Tudisco & Higham (2021) coupled nonlinear node–edge centrality.
#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearCentrality {
    /// Vertex centrality scores normalized to `||node_scores||_1 = 1`.
    pub node_scores: Vec<f64>,
    /// Hyperedge centrality scores normalized to `||edge_scores||_1 = 1`.
    pub edge_scores: Vec<f64>,
    /// Number of coupled iterations executed.
    pub iterations: usize,
    /// Maximum L1 fixed-point residual across the coupled node and hyperedge equations.
    pub residual: f64,
}

/// Configuration options for [`hyper_pagerank_with`] and [`hyper_pagerank_weighted`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperPageRankOptions {
    /// Damping factor in `[0, 1)`. Default `0.85`.
    pub alpha: f64,
    /// Maximum number of power iterations. Default `100`.
    pub max_iter: usize,
    /// Per-node L1 convergence tolerance (`L1_diff < n * tol`). Default `1e-6`.
    pub tol: f64,
    /// When `false` (default), transitions pick `v ∈ e \ {u}` uniformly (matching standard
    /// graph PageRank on 2-uniform hypergraphs). When `true`, transitions pick `v ∈ e`
    /// uniformly including self-return `v = u`.
    pub allow_self_return: bool,
}

impl Default for HyperPageRankOptions {
    fn default() -> Self {
        Self {
            alpha: DEFAULT_PAGERANK_ALPHA,
            max_iter: DEFAULT_PAGERANK_MAX_ITER,
            tol: DEFAULT_PAGERANK_TOL,
            allow_self_return: false,
        }
    }
}

fn validate_iter_tol(max_iter: usize, tol: f64) -> Result<(), HyperError> {
    if max_iter == 0 {
        return Err(HyperError::InvalidParameter {
            field: "max_iter",
            reason: "must be at least 1",
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(HyperError::InvalidParameter {
            field: "tol",
            reason: "must be finite and positive",
        });
    }
    Ok(())
}
