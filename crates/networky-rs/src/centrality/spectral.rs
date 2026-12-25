//! A compact unweighted snapshot for repeated sparse power iterations.
//! A prepared solve reads only neighbour IDs, never edge payloads or edge IDs.

use crate::centrality::{
    Error,
    iterative::{normalize_l2, validate_iter_tol, validate_katz_params, validate_pagerank_params},
};
use crate::Network;

mod matrix;
use matrix::{Matrix, Shape};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// A converged vector, its iteration count and the last L1 change.
/// For Katz the change is measured before final L2 normalization.
#[derive(Clone, Debug, PartialEq)]
pub struct PowerResult {
    pub scores: Vec<f64>,
    pub iterations: usize,
    pub l1_change: f64,
}

/// Reusable, independent snapshot of the unweighted topology.
/// Construct with [spectral]. A topology change requires a new snapshot.
/// The optional `parallel` feature distributes fixed row blocks across
/// the current Rayon pool. Each reduction follows the same order at any
/// thread count. The plan stores one 32-bit entry per directed adjacency,
/// one inverse degree per node and a table of row or tile offsets. Use the
/// direct methods for a one-off calculation that cannot afford this copy.
#[derive(Debug)]
pub struct Spectral {
    matrix: Matrix,
    inv_degree: Vec<f64>,
    dangling: Vec<u32>,
}

/// Prepare repeated unweighted PageRank, eigenvector or Katz calculations.
/// Each call stops once the L1 change is below `n * tol`, like NetworkX.
/// For a fixed step target use `target / n`. The last step size is not a
/// guarantee on the distance from the exact solution.
///
/// ```
/// use networky::Network;
/// use networky::Centrality;
/// let g = Network::from_edges(4, [(0, 1), (1, 2)])?;
/// let plan = g.spectral();
/// let target = 1e-10;
/// let report = plan.pagerank(0.85, 500, target / g.node_count() as f64)?;
/// assert!(report.l1_change < target);
/// assert!((report.scores.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn spectral<N, E>(g: &Network<N, E>) -> Spectral {
    let n = g.node_count();
    let mut max_degree = 0;
    let (mut local, mut seen) = (0usize, 0usize);
    let mut inv_degree = Vec::with_capacity(n);
    let mut dangling = Vec::new();
    for (u, row) in g.rows().enumerate() {
        max_degree = max_degree.max(row.len());
        if u % 64 == 0 {
            seen += row.len();
            local += row
                .iter()
                .filter(|l| u.abs_diff(l.node as usize) < 512)
                .count();
        }
        inv_degree.push(if row.is_empty() {
            dangling.push(u as u32);
            0.0
        } else {
            1.0 / row.len() as f64
        });
    }
    // Sampling every 64th row estimates locality without a separate traversal.
    // Small graphs, dominant hubs and mostly short edges already have good
    // locality with ordinary compressed rows. The choice only affects speed.
    let matrix =
        if n < 8 * BLOCK || g.edge_count() == 0 || max_degree >= n / 4 || local > seen - seen / 4 {
            Matrix::rows(g)
        } else {
            Matrix::tiles(
                g,
                if n >= 1 << 19 {
                    Shape::Square
                } else {
                    Shape::Wide
                },
            )
        };
    Spectral {
        matrix,
        inv_degree,
        dangling,
    }
}

// Block boundaries and the order in which partial sums are combined do not
// depend on how Rayon schedules the work. The scratch array is allocated once.
const BLOCK: usize = 1024;

fn blocks(
    output: &mut [f64],
    partial: &mut [f64],
    fill: impl Fn(usize, &mut [f64]) -> f64 + Sync,
) -> f64 {
    #[cfg(feature = "parallel")]
    if output.len() >= 16 * BLOCK && rayon::current_num_threads() > 1 {
        output
            .par_chunks_mut(BLOCK)
            .zip(partial.par_iter_mut())
            .enumerate()
            .for_each(|(i, (chunk, sum))| *sum = fill(i * BLOCK, chunk));
        return partial.iter().sum();
    }
    for (i, (chunk, sum)) in output.chunks_mut(BLOCK).zip(partial.iter_mut()).enumerate() {
        *sum = fill(i * BLOCK, chunk);
    }
    partial.iter().sum()
}

#[derive(Clone, Copy)]
enum Update {
    PageRank(f64),
    Eigenvector,
    Katz(f64, f64),
}

impl Spectral {
    /// Uniform PageRank. Isolates redistribute their mass uniformly.
    pub fn pagerank(&self, alpha: f64, max_iter: usize, tol: f64) -> Result<PowerResult, Error> {
        validate_pagerank_params(alpha, max_iter, tol)?;
        self.solve(Update::PageRank(alpha), max_iter, tol)
    }

    /// Shifted (A + I) power iteration with unit L2 norm.
    pub fn eigenvector(&self, max_iter: usize, tol: f64) -> Result<PowerResult, Error> {
        validate_iter_tol(max_iter, tol)?;
        self.solve(Update::Eigenvector, max_iter, tol)
    }

    /// Katz iteration from zero with scalar bias and a final L2 normalization.
    pub fn katz(
        &self,
        alpha: f64,
        beta: f64,
        max_iter: usize,
        tol: f64,
    ) -> Result<PowerResult, Error> {
        validate_katz_params(alpha, beta, max_iter, tol)?;
        self.solve(Update::Katz(alpha, beta), max_iter, tol)
    }

    fn solve(&self, method: Update, max_iter: usize, tol: f64) -> Result<PowerResult, Error> {
        let n = self.inv_degree.len();
        if n == 0 {
            return if matches!(method, Update::Eigenvector) {
                Err(Error::EmptyGraph)
            } else {
                Ok(PowerResult {
                    scores: vec![],
                    iterations: 0,
                    l1_change: 0.0,
                })
            };
        }
        let threshold = n as f64 * tol;
        let uniform = 1. / n as f64;
        let mut x = vec![
            if matches!(method, Update::Katz(..)) {
                0.
            } else {
                uniform
            };
            n
        ];
        let mut next = vec![0.; n];
        let mut partial = vec![0.; n.div_ceil(BLOCK)];
        // PageRank stores the unscaled scores separately so that the L1 test
        // does not round-trip the previous score through degree division.
        let mut raw = if matches!(method, Update::PageRank(_)) {
            for (a, b) in x.iter_mut().zip(&self.inv_degree) {
                *a *= *b;
            }
            vec![uniform; n]
        } else {
            vec![]
        };
        for iterations in 1..=max_iter {
            let change = match method {
                Update::PageRank(alpha) => {
                    let lost: f64 = self.dangling.iter().map(|&u| raw[u as usize]).sum();
                    let base = (alpha * lost + (1. - alpha)) * uniform;
                    self.matrix.apply::<false>(
                        &x,
                        &mut next,
                        &mut partial,
                        Some(&mut raw),
                        |start, out, scores| {
                            let mut delta = 0.;
                            let previous = scores.unwrap();
                            let inv = &self.inv_degree[start..start + out.len()];
                            for ((y, p), d) in out.iter_mut().zip(previous).zip(inv) {
                                let value = alpha * *y + base;
                                delta += (value - *p).abs();
                                *p = value;
                                *y = value * d;
                            }
                            delta
                        },
                    )
                }
                Update::Katz(alpha, beta) => self.matrix.apply::<false>(
                    &x,
                    &mut next,
                    &mut partial,
                    None,
                    |start, out, _| {
                        let mut delta = 0.;
                        for (y, old) in out.iter_mut().zip(&x[start..]) {
                            *y = alpha * *y + beta;
                            delta += (*y - old).abs();
                        }
                        delta
                    },
                ),
                Update::Eigenvector => {
                    // With unweighted A, n <= u32::MAX and ||x||₂ <= 1,
                    // ||(A + I)x||₂ <= n. Squared entries cannot overflow.
                    let squared = self.matrix.apply::<true>(
                        &x,
                        &mut next,
                        &mut partial,
                        None,
                        |_, row, _| row.iter().map(|&v| v * v).sum(),
                    );
                    let inv = squared.sqrt().recip();
                    blocks(&mut next, &mut partial, |start, out| {
                        let mut delta = 0.;
                        // Vectorize independent differences while retaining the
                        // scalar order for the sum within each reduction block.
                        let (before, before_tail) = x[start..start + out.len()].as_chunks::<4>();
                        let (groups, tail) = out.as_chunks_mut::<4>();
                        for (v, old) in groups.iter_mut().zip(before) {
                            let mut terms = [0.; 4];
                            for i in 0..4 {
                                v[i] *= inv;
                                terms[i] = (v[i] - old[i]).abs();
                            }
                            for t in terms {
                                delta += t;
                            }
                        }
                        for (v, old) in tail.iter_mut().zip(before_tail) {
                            *v *= inv;
                            delta += (*v - old).abs();
                        }
                        delta
                    })
                }
            };
            if !change.is_finite() {
                return Err(Error::Overflow);
            }
            if change < threshold {
                if matches!(method, Update::Katz(..)) {
                    normalize_l2(&mut next)?;
                }
                return Ok(PowerResult {
                    scores: if matches!(method, Update::PageRank(_)) {
                        raw
                    } else {
                        next
                    },
                    iterations,
                    l1_change: change,
                });
            }
            std::mem::swap(&mut x, &mut next);
        }
        Err(Error::NoConvergence {
            iterations: max_iter,
        })
    }
}
