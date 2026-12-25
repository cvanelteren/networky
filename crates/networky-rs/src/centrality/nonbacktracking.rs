//! Non-backtracking (Hashimoto) spectral centrality (Martin, Zhang & Newman, *PRE* 2014).
//!
//! Runs exact `O(n + m)`-per-iteration Perron–Frobenius power iteration over the `2m`
//! directed half-edges of an undirected [`Network`]. Shifting by the identity (`B + I`)
//! guarantees convergence on bipartite and periodic graphs without altering the dominant
//! eigenvector, while graphs with an empty 2-core (forests and edgeless graphs) are
//! detected in `O(n + m)` time and return exact zeros.
//!
//! Under `--features parallel`, per-node and per-edge passes execute over fixed blocks
//! with sequential partial-sum reductions so results are bit-exact with serial builds
//! at any Rayon thread count.

use crate::Network;
use crate::centrality::{Error, iterative::validate_iter_tol};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const DEFAULT_MAX_ITER: usize = 500;
const DEFAULT_TOL: f64 = 1.0e-8;
const BLOCK: usize = 1024;

/// Converged non-backtracking centrality vector, Hashimoto spectral radius, and
/// solver convergence metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct NonBacktrackingResult {
    /// Unit-L2-normalized non-backtracking centrality score per node (or all `0.0`
    /// when the 2-core is empty).
    pub scores: Vec<f64>,
    /// Leading eigenvalue (spectral radius) of the Hashimoto non-backtracking matrix
    /// (`0.0` when the 2-core is empty).
    pub spectral_radius: f64,
    /// Number of power iterations executed (`0` when the 2-core is empty).
    pub iterations: usize,
    /// L1 norm of the final half-edge eigenvector step (`0.0` when the 2-core is empty).
    pub l1_change: f64,
}

/// Non-backtracking (Hashimoto) centrality with defaults (`max_iter = 500`, `tol = 1e-8`).
///
/// See [`nonbacktracking_with`] for details on the iteration, normalization, and edge cases.
pub fn nonbacktracking<N, E>(g: &Network<N, E>) -> Result<NonBacktrackingResult, Error> {
    nonbacktracking_with(g, DEFAULT_MAX_ITER, DEFAULT_TOL)
}

/// Non-backtracking (Hashimoto) centrality with explicit iteration budget and per-half-edge
/// L1 convergence tolerance.
///
/// Computes the dominant right eigenvector `x` of the `2m x 2m` Hashimoto matrix `B` via
/// shifted power iteration `(B + I) x`:
/// `next[u -> v] = (sum_{w in N(v)} x[v -> w]) - x[v -> u] + x[u -> v]`
/// in `O(n + m)` time per step, stopping when the L1 change across the `2m` directed
/// half-edges falls below `(2m) * tol`.
///
/// Node centrality follows Martin, Zhang & Newman (*Phys. Rev. E* 90, 052808, 2014, Eq. 6):
/// `scores[u] = sum_{w in N(u)} v_{w -> u} = sum_{w in N(u)} x_{u -> w}` (using undirected
/// edge-reversal symmetry `v_{w -> u} = x_{u -> w}`), L2-normalized to unit norm.
///
/// Returns [`Error::EmptyGraph`] for an empty graph, [`Error::InvalidParameter`] for
/// invalid `max_iter` or `tol`, and [`Error::NoConvergence`] if convergence is not reached
/// within `max_iter` iterations. Graphs with an empty 2-core (edgeless graphs, trees, and
/// forests) return `scores = vec![0.0; n]`, `spectral_radius = 0.0`, `iterations = 0`,
/// and `l1_change = 0.0`.
pub fn nonbacktracking_with<N, E>(
    g: &Network<N, E>,
    max_iter: usize,
    tol: f64,
) -> Result<NonBacktrackingResult, Error> {
    validate_iter_tol(max_iter, tol)?;
    let n = g.node_count();
    if n == 0 {
        return Err(Error::EmptyGraph);
    }

    let m = g.edge_count();
    if m == 0 || !has_nonempty_two_core(g) {
        return Ok(NonBacktrackingResult {
            scores: vec![0.0; n],
            spectral_radius: 0.0,
            iterations: 0,
            l1_change: 0.0,
        });
    }

    let m2 = m * 2;
    let offsets = g.csr_offsets();
    let mut dst = Vec::with_capacity(m2);
    let mut rev = vec![0usize; m2];
    let mut first_slot = vec![usize::MAX; m];
    let mut slot = 0usize;
    for row in g.rows() {
        for link in row {
            dst.push(link.node);
            let eid = link.edge as usize;
            if first_slot[eid] == usize::MAX {
                first_slot[eid] = slot;
            } else {
                let other = first_slot[eid];
                rev[slot] = other;
                rev[other] = slot;
            }
            slot += 1;
        }
    }

    let init = 1.0 / (m2 as f64).sqrt();
    let mut x = vec![init; m2];
    let mut next = vec![0.0_f64; m2];
    let mut out_sum = vec![0.0_f64; n];

    let edge_blocks = m2.div_ceil(BLOCK);
    let mut block_y_sq = vec![0.0_f64; edge_blocks];
    let mut block_ray = vec![0.0_f64; edge_blocks];
    let mut block_l1 = vec![0.0_f64; edge_blocks];

    let threshold = (m2 as f64) * tol;

    for iter in 1..=max_iter {
        compute_node_out_sums(offsets, &x, &mut out_sum);

        let (total_y_sq, total_ray) = hashimoto_step(
            &dst,
            &rev,
            &out_sum,
            &x,
            &mut next,
            &mut block_y_sq,
            &mut block_ray,
        );

        let norm_y = total_y_sq.sqrt();
        if !norm_y.is_finite() || norm_y == 0.0 || !total_ray.is_finite() {
            return Err(Error::Overflow);
        }
        let inv_norm = 1.0 / norm_y;
        let l1_change = normalize_and_l1(&mut next, &x, inv_norm, &mut block_l1);
        if !l1_change.is_finite() {
            return Err(Error::Overflow);
        }

        std::mem::swap(&mut x, &mut next);

        if l1_change < threshold {
            compute_node_out_sums(offsets, &x, &mut out_sum);
            normalize_l2_blocks(&mut out_sum)?;
            return Ok(NonBacktrackingResult {
                scores: out_sum,
                spectral_radius: total_ray,
                iterations: iter,
                l1_change,
            });
        }
    }

    Err(Error::NoConvergence {
        iterations: max_iter,
    })
}

/// Returns `true` iff the graph contains at least one cycle (non-empty 2-core).
fn has_nonempty_two_core<N, E>(g: &Network<N, E>) -> bool {
    let n = g.node_count();
    let mut deg = Vec::with_capacity(n);
    let mut queue = Vec::new();
    let mut remaining = 0usize;

    for (u, row) in g.rows().enumerate() {
        let d = row.len() as u32;
        deg.push(d);
        if d >= 1 {
            remaining += 1;
            if d == 1 {
                queue.push(u as u32);
            }
        }
    }

    while let Some(u) = queue.pop() {
        remaining -= 1;
        for link in g.neighbors(u).unwrap() {
            let v = link.node as usize;
            if deg[v] > 1 {
                deg[v] -= 1;
                if deg[v] == 1 {
                    queue.push(v as u32);
                }
            }
        }
    }

    remaining > 0
}

fn compute_node_out_sums(offsets: &[usize], x: &[f64], out_sum: &mut [f64]) {
    #[cfg(feature = "parallel")]
    if out_sum.len() >= 4 * BLOCK && rayon::current_num_threads() > 1 {
        out_sum
            .par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(blk, chunk)| {
                let base = blk * BLOCK;
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let u = base + offset;
                    let mut sum = 0.0_f64;
                    for &val in &x[offsets[u]..offsets[u + 1]] {
                        sum += val;
                    }
                    *slot = sum;
                }
            });
        return;
    }

    for (blk, chunk) in out_sum.chunks_mut(BLOCK).enumerate() {
        let base = blk * BLOCK;
        for (offset, slot) in chunk.iter_mut().enumerate() {
            let u = base + offset;
            let mut sum = 0.0_f64;
            for &val in &x[offsets[u]..offsets[u + 1]] {
                sum += val;
            }
            *slot = sum;
        }
    }
}

fn hashimoto_step(
    dst: &[u32],
    rev: &[usize],
    out_sum: &[f64],
    x: &[f64],
    next: &mut [f64],
    block_y_sq: &mut [f64],
    block_ray: &mut [f64],
) -> (f64, f64) {
    #[cfg(feature = "parallel")]
    if next.len() >= 4 * BLOCK && rayon::current_num_threads() > 1 {
        next.par_chunks_mut(BLOCK)
            .zip(block_y_sq.par_iter_mut())
            .zip(block_ray.par_iter_mut())
            .enumerate()
            .for_each(|(blk, ((chunk, y_sq_out), ray_out))| {
                let start = blk * BLOCK;
                let mut y_sq = 0.0_f64;
                let mut ray = 0.0_f64;
                for (k, out_slot) in chunk.iter_mut().enumerate() {
                    let e = start + k;
                    let xe = x[e];
                    let bx = (out_sum[dst[e] as usize] - x[rev[e]]).max(0.0);
                    let y = bx + xe;
                    *out_slot = y;
                    y_sq += y * y;
                    ray += xe * bx;
                }
                *y_sq_out = y_sq;
                *ray_out = ray;
            });
        return (block_y_sq.iter().sum(), block_ray.iter().sum());
    }

    for (blk, ((chunk, y_sq_out), ray_out)) in next
        .chunks_mut(BLOCK)
        .zip(block_y_sq.iter_mut())
        .zip(block_ray.iter_mut())
        .enumerate()
    {
        let start = blk * BLOCK;
        let mut y_sq = 0.0_f64;
        let mut ray = 0.0_f64;
        for (k, out_slot) in chunk.iter_mut().enumerate() {
            let e = start + k;
            let xe = x[e];
            let bx = (out_sum[dst[e] as usize] - x[rev[e]]).max(0.0);
            let y = bx + xe;
            *out_slot = y;
            y_sq += y * y;
            ray += xe * bx;
        }
        *y_sq_out = y_sq;
        *ray_out = ray;
    }

    (block_y_sq.iter().sum(), block_ray.iter().sum())
}

fn normalize_and_l1(next: &mut [f64], x: &[f64], inv_norm: f64, block_l1: &mut [f64]) -> f64 {
    #[cfg(feature = "parallel")]
    if next.len() >= 4 * BLOCK && rayon::current_num_threads() > 1 {
        next.par_chunks_mut(BLOCK)
            .zip(block_l1.par_iter_mut())
            .enumerate()
            .for_each(|(blk, (chunk, l1_out))| {
                let start = blk * BLOCK;
                let end = start + chunk.len();
                let mut l1 = 0.0_f64;
                for (slot, &old) in chunk.iter_mut().zip(&x[start..end]) {
                    *slot *= inv_norm;
                    l1 += (*slot - old).abs();
                }
                *l1_out = l1;
            });
        return block_l1.iter().sum();
    }

    for (blk, (chunk, l1_out)) in next.chunks_mut(BLOCK).zip(block_l1.iter_mut()).enumerate() {
        let start = blk * BLOCK;
        let end = start + chunk.len();
        let mut l1 = 0.0_f64;
        for (slot, &old) in chunk.iter_mut().zip(&x[start..end]) {
            *slot *= inv_norm;
            l1 += (*slot - old).abs();
        }
        *l1_out = l1;
    }
    block_l1.iter().sum()
}

fn normalize_l2_blocks(values: &mut [f64]) -> Result<(), Error> {
    let mut partial = vec![0.0_f64; values.len().div_ceil(BLOCK)];
    #[cfg(feature = "parallel")]
    if values.len() >= 4 * BLOCK && rayon::current_num_threads() > 1 {
        values
            .par_chunks(BLOCK)
            .zip(partial.par_iter_mut())
            .for_each(|(chunk, sum_out)| {
                let mut s = 0.0_f64;
                for &v in chunk {
                    s += v * v;
                }
                *sum_out = s;
            });
    } else {
        for (chunk, sum_out) in values.chunks(BLOCK).zip(partial.iter_mut()) {
            let mut s = 0.0_f64;
            for &v in chunk {
                s += v * v;
            }
            *sum_out = s;
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (chunk, sum_out) in values.chunks(BLOCK).zip(partial.iter_mut()) {
        let mut s = 0.0_f64;
        for &v in chunk {
            s += v * v;
        }
        *sum_out = s;
    }

    let sum_sq: f64 = partial.iter().sum();
    let norm = sum_sq.sqrt();
    if !norm.is_finite() {
        return Err(Error::Overflow);
    }
    if norm == 0.0 {
        return Ok(());
    }
    let inv = 1.0 / norm;
    for v in values.iter_mut() {
        *v *= inv;
    }
    Ok(())
}
