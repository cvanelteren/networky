//! Sparse iterative spectral and link-analysis centralities matching NetworkX 3.5.
//!
//! All solvers operate directly over [`networky::Network`] CSR rows and reuse preallocated
//! working vectors with zero heap allocations per iteration.

use crate::centrality::{Error, collect_strengths};
use crate::Network;

const EIGENVECTOR_MAX_ITER: usize = 100;
const KATZ_MAX_ITER: usize = 1_000;
const PAGERANK_MAX_ITER: usize = 100;
const DEFAULT_TOL: f64 = 1.0e-6;
const KATZ_ALPHA: f64 = 0.1;
const KATZ_BETA: f64 = 1.0;
const PAGERANK_ALPHA: f64 = 0.85;

/// Dominant eigenvector centrality with NetworkX 3.5 defaults (`max_iter = 100`, `tol = 1e-6`).
///
/// Uses `(A + I)` power iteration with uniform start, unit L2 normalization, and an
/// `L1 < n * tol` stopping test so bipartite graphs converge with non-negative orientation.
/// Returns [`Error::EmptyGraph`] when the network has zero nodes.
pub fn eigenvector<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    eigenvector_impl(g, None, EIGENVECTOR_MAX_ITER, DEFAULT_TOL)
}

/// Unweighted eigenvector centrality with explicit iteration budget and
/// per-node tolerance. See [eigenvector] for the convergence criterion.
pub fn eigenvector_with<N, E>(
    g: &Network<N, E>,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    eigenvector_impl(g, None, max_iter, tol)
}

/// Weighted eigenvector centrality using explicit non-negative edge strengths.
///
/// Matches NetworkX 3.5 `eigenvector_centrality(G, max_iter=max_iter, tol=tol, weight=...)`.
pub fn eigenvector_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    validate_iter_tol(max_iter, tol)?;
    if g.node_count() == 0 {
        return Err(Error::EmptyGraph);
    }
    let weights = collect_strengths(g.edges(), strength)?;
    eigenvector_impl(g, Some(&weights), max_iter, tol)
}

/// Katz centrality with NetworkX 3.5 defaults (`alpha = 0.1`, `beta = 1.0`, `max_iter = 1000`,
/// `tol = 1e-6`, unit L2 normalized).
///
/// Returns an empty vector for an empty graph.
pub fn katz<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    katz_impl(g, None, KATZ_ALPHA, KATZ_BETA, KATZ_MAX_ITER, DEFAULT_TOL)
}

/// Weighted Katz centrality using explicit non-negative edge strengths.
///
/// Matches NetworkX 3.5 `katz_centrality(G, alpha, beta, max_iter, tol, normalized=True, weight=...)`.
pub fn katz_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
    alpha: f64,
    beta: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    validate_katz_params(alpha, beta, max_iter, tol)?;
    if g.node_count() == 0 {
        return Ok(Vec::new());
    }
    let weights = collect_strengths(g.edges(), strength)?;
    katz_impl(g, Some(&weights), alpha, beta, max_iter, tol)
}

/// PageRank with NetworkX 3.5 defaults (`alpha = 0.85`, `max_iter = 100`, `tol = 1e-6`).
///
/// Undirected edges contribute symmetrically to each endpoint's out-strength; isolated and
/// zero-strength nodes act as dangling nodes redistributing their mass uniformly.
/// Returns an empty vector for an empty graph.
pub fn pagerank<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    pagerank_impl(g, None, PAGERANK_ALPHA, PAGERANK_MAX_ITER, DEFAULT_TOL)
}

/// Unweighted PageRank with explicit damping and convergence settings.
/// The test is L1 change less than `n * tol`. For a fixed graph-wide
/// tolerance, pass the desired total divided by the node count.
pub fn pagerank_with<N, E>(
    g: &Network<N, E>,
    alpha: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    pagerank_impl(g, None, alpha, max_iter, tol)
}

/// Weighted PageRank using explicit non-negative edge strengths.
///
/// Matches NetworkX 3.5 `pagerank(G, alpha=alpha, max_iter=max_iter, tol=tol, weight=...)`.
pub fn pagerank_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
    alpha: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    validate_pagerank_params(alpha, max_iter, tol)?;
    if g.node_count() == 0 {
        return Ok(Vec::new());
    }
    let weights = collect_strengths(g.edges(), strength)?;
    pagerank_impl(g, Some(&weights), alpha, max_iter, tol)
}

fn eigenvector_impl<N, E>(
    g: &Network<N, E>,
    weights: Option<&[f64]>,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    validate_iter_tol(max_iter, tol)?;
    let n = g.node_count();
    if n == 0 {
        return Err(Error::EmptyGraph);
    }
    let threshold = (n as f64) * tol;
    let mut x = vec![1.0 / n as f64; n];
    let mut next = vec![0.0; n];

    for _ in 0..max_iter {
        if let Some(ws) = weights {
            for (u, row) in g.rows().enumerate() {
                let mut sum = x[u];
                for link in row {
                    sum += x[link.node as usize] * ws[link.edge as usize];
                }
                if !sum.is_finite() {
                    return Err(Error::Overflow);
                }
                next[u] = sum;
            }
        } else {
            for (u, row) in g.rows().enumerate() {
                let mut sum = x[u];
                for link in row {
                    sum += x[link.node as usize];
                }
                if !sum.is_finite() {
                    return Err(Error::Overflow);
                }
                next[u] = sum;
            }
        }

        normalize_l2(&mut next)?;

        let mut err = 0.0;
        for (a, b) in next.iter().zip(&x) {
            err += (a - b).abs();
        }
        if !err.is_finite() {
            return Err(Error::Overflow);
        }
        if err < threshold {
            return Ok(next);
        }
        std::mem::swap(&mut x, &mut next);
    }

    Err(Error::NoConvergence {
        iterations: max_iter,
    })
}

fn katz_impl<N, E>(
    g: &Network<N, E>,
    weights: Option<&[f64]>,
    alpha: f64,
    beta: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    validate_katz_params(alpha, beta, max_iter, tol)?;
    let n = g.node_count();
    if n == 0 {
        return Ok(Vec::new());
    }
    let threshold = (n as f64) * tol;
    let mut x = vec![0.0; n];
    let mut next = vec![0.0; n];

    for _ in 0..max_iter {
        let mut err = 0.0;
        if let Some(ws) = weights {
            for (u, row) in g.rows().enumerate() {
                let mut sum = 0.0;
                for link in row {
                    sum += x[link.node as usize] * ws[link.edge as usize];
                }
                let val = alpha * sum + beta;
                if !val.is_finite() {
                    return Err(Error::Overflow);
                }
                next[u] = val;
                err += (val - x[u]).abs();
            }
        } else {
            for (u, row) in g.rows().enumerate() {
                let mut sum = 0.0;
                for link in row {
                    sum += x[link.node as usize];
                }
                let val = alpha * sum + beta;
                if !val.is_finite() {
                    return Err(Error::Overflow);
                }
                next[u] = val;
                err += (val - x[u]).abs();
            }
        }
        if !err.is_finite() {
            return Err(Error::Overflow);
        }
        if err < threshold {
            normalize_l2(&mut next)?;
            return Ok(next);
        }
        std::mem::swap(&mut x, &mut next);
    }

    Err(Error::NoConvergence {
        iterations: max_iter,
    })
}

fn pagerank_impl<N, E>(
    g: &Network<N, E>,
    weights: Option<&[f64]>,
    alpha: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    validate_pagerank_params(alpha, max_iter, tol)?;
    let n = g.node_count();
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut inv_out = vec![0.0; n];
    let mut dangling = Vec::new();
    let mut has_subnormal = false;
    if let Some(ws) = weights {
        for (u, row) in g.rows().enumerate() {
            let mut s = 0.0;
            for link in row {
                s += ws[link.edge as usize];
            }
            if !s.is_finite() {
                return Err(Error::Overflow);
            }
            if s == 0.0 {
                dangling.push(u);
            } else {
                let inv = 1.0 / s;
                if inv.is_finite() {
                    inv_out[u] = inv;
                } else {
                    has_subnormal = true;
                }
            }
        }
    } else {
        for (u, row) in g.rows().enumerate() {
            if row.is_empty() {
                dangling.push(u);
            } else {
                inv_out[u] = 1.0 / row.len() as f64;
            }
        }
    }

    let subnormal_strength = if has_subnormal {
        let ws = weights.unwrap();
        let mut out = vec![0.0; n];
        for (u, row) in g.rows().enumerate() {
            out[u] = row.iter().map(|link| ws[link.edge as usize]).sum();
        }
        Some(out)
    } else {
        None
    };

    let inv_n = 1.0 / n as f64;
    let threshold = (n as f64) * tol;
    let mut x = vec![inv_n; n];
    let mut next = vec![0.0; n];
    let mut scaled = vec![0.0; n];

    for _ in 0..max_iter {
        let mut dangle_sum = 0.0;
        for &u in &dangling {
            dangle_sum += x[u];
        }
        let base = (alpha * dangle_sum + (1.0 - alpha)) * inv_n;

        let mut err = 0.0;
        if let Some(ws) = weights {
            if let Some(out_strength) = &subnormal_strength {
                for (u, row) in g.rows().enumerate() {
                    let mut sum = 0.0;
                    for link in row {
                        let v = link.node as usize;
                        let s = out_strength[v];
                        if s > 0.0 {
                            sum += x[v] * (ws[link.edge as usize] / s);
                        }
                    }
                    let val = alpha * sum + base;
                    if !val.is_finite() {
                        return Err(Error::Overflow);
                    }
                    next[u] = val;
                    err += (val - x[u]).abs();
                }
            } else {
                for i in 0..n {
                    scaled[i] = x[i] * inv_out[i];
                }
                for (u, row) in g.rows().enumerate() {
                    let mut sum = 0.0;
                    for link in row {
                        sum += scaled[link.node as usize] * ws[link.edge as usize];
                    }
                    let val = alpha * sum + base;
                    if !val.is_finite() {
                        return Err(Error::Overflow);
                    }
                    next[u] = val;
                    err += (val - x[u]).abs();
                }
            }
        } else {
            for i in 0..n {
                scaled[i] = x[i] * inv_out[i];
            }
            for (u, row) in g.rows().enumerate() {
                let mut sum = 0.0;
                for link in row {
                    sum += scaled[link.node as usize];
                }
                let val = alpha * sum + base;
                if !val.is_finite() {
                    return Err(Error::Overflow);
                }
                next[u] = val;
                err += (val - x[u]).abs();
            }
        }

        if !err.is_finite() {
            return Err(Error::Overflow);
        }
        if err < threshold {
            return Ok(next);
        }
        std::mem::swap(&mut x, &mut next);
    }

    Err(Error::NoConvergence {
        iterations: max_iter,
    })
}

pub(crate) fn validate_iter_tol(max_iter: usize, tol: f64) -> Result<(), Error> {
    if max_iter == 0 {
        return Err(Error::InvalidParameter("max_iter must be at least 1"));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(Error::InvalidParameter("tol must be finite and positive"));
    }
    Ok(())
}

pub(crate) fn validate_katz_params(
    alpha: f64,
    beta: f64,
    max_iter: usize,
    tol: f64,
) -> Result<(), Error> {
    validate_iter_tol(max_iter, tol)?;
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(Error::InvalidParameter(
            "alpha must be finite and non-negative",
        ));
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(Error::InvalidParameter(
            "beta must be finite and non-negative",
        ));
    }
    Ok(())
}

pub(crate) fn validate_pagerank_params(alpha: f64, max_iter: usize, tol: f64) -> Result<(), Error> {
    validate_iter_tol(max_iter, tol)?;
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(Error::InvalidParameter("alpha must be finite in 0..=1"));
    }
    Ok(())
}

pub(crate) fn normalize_l2(values: &mut [f64]) -> Result<(), Error> {
    let mut max_abs = 0.0_f64;
    for &v in values.iter() {
        if !v.is_finite() {
            return Err(Error::Overflow);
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
        return Err(Error::Overflow);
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
