//! Directed spectral centralities: PageRank, HITS, Katz, and eigenvector.

use super::*;

// ============================================================================
// 4. Directed PageRank & HITS
// ============================================================================

/// Directed PageRank matching NetworkX 3.5 `nx.pagerank` with uniform
/// personalization and exact dangling-node mass redistribution.
pub fn directed_pagerank<N, E>(
    g: &DiNetwork<N, E>,
    alpha: f64,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CentralityError> {
    directed_pagerank_impl(g, None, alpha, tol, max_iter)
}

/// Weighted directed PageRank matching NetworkX 3.5 `nx.pagerank(..., weight=...)`.
pub fn directed_pagerank_by<N, E>(
    g: &DiNetwork<N, E>,
    weight: impl Fn(&E) -> f64,
    alpha: f64,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CentralityError> {
    validate_pagerank_params(alpha, tol, max_iter)?;
    if g.node_count() == 0 {
        return Ok(Vec::new());
    }
    let weights = collect_nonneg_weights(g.edges(), weight)?;
    directed_pagerank_impl(g, Some(&weights), alpha, tol, max_iter)
}

fn directed_pagerank_impl<N, E>(
    g: &DiNetwork<N, E>,
    weights: Option<&[f64]>,
    alpha: f64,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CentralityError> {
    validate_pagerank_params(alpha, tol, max_iter)?;
    let n = g.node_count();
    if n == 0 {
        return Ok(Vec::new());
    }

    let topo = g.topology();
    let mut inv_out = vec![0.0f64; n];
    let mut dangling = Vec::new();
    let mut has_subnormal = false;

    if let Some(ws) = weights {
        for (u, slot) in inv_out.iter_mut().enumerate() {
            let mut s = 0.0;
            for link in topo.out_neighbors(u) {
                s += ws[link.edge as usize];
            }
            if !s.is_finite() {
                return Err(CentralityError::Overflow);
            }
            if s == 0.0 {
                dangling.push(u);
            } else {
                let inv = 1.0 / s;
                if inv.is_finite() {
                    *slot = inv;
                } else {
                    has_subnormal = true;
                }
            }
        }
    } else {
        for (u, slot) in inv_out.iter_mut().enumerate() {
            let deg = topo.out_degree(u);
            if deg == 0 {
                dangling.push(u);
            } else {
                *slot = 1.0 / deg as f64;
            }
        }
    }

    let subnormal_out = if has_subnormal {
        let ws = weights.unwrap();
        let mut out = vec![0.0; n];
        for (u, slot) in out.iter_mut().enumerate() {
            *slot = topo
                .out_neighbors(u)
                .iter()
                .map(|link| ws[link.edge as usize])
                .sum();
        }
        Some(out)
    } else {
        None
    };

    let inv_n = 1.0 / n as f64;
    let threshold = (n as f64) * tol;
    let mut x = vec![inv_n; n];
    let mut next = vec![0.0f64; n];
    let mut scaled = vec![0.0f64; n];

    for _ in 0..max_iter {
        let mut dangle_sum = 0.0;
        for &u in &dangling {
            dangle_sum += x[u];
        }
        let base = (alpha * dangle_sum + (1.0 - alpha)) * inv_n;

        let mut err = 0.0;
        if let Some(ws) = weights {
            if let Some(out_strength) = &subnormal_out {
                for (v, next_v) in next.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for link in topo.in_neighbors(v) {
                        let u = link.node as usize;
                        let s = out_strength[u];
                        if s > 0.0 {
                            sum += x[u] * (ws[link.edge as usize] / s);
                        }
                    }
                    let val = alpha * sum + base;
                    if !val.is_finite() {
                        return Err(CentralityError::Overflow);
                    }
                    *next_v = val;
                    err += (val - x[v]).abs();
                }
            } else {
                for i in 0..n {
                    scaled[i] = x[i] * inv_out[i];
                }
                for (v, next_v) in next.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for link in topo.in_neighbors(v) {
                        sum += scaled[link.node as usize] * ws[link.edge as usize];
                    }
                    let val = alpha * sum + base;
                    if !val.is_finite() {
                        return Err(CentralityError::Overflow);
                    }
                    *next_v = val;
                    err += (val - x[v]).abs();
                }
            }
        } else {
            for i in 0..n {
                scaled[i] = x[i] * inv_out[i];
            }
            for (v, next_v) in next.iter_mut().enumerate() {
                let mut sum = 0.0;
                for link in topo.in_neighbors(v) {
                    sum += scaled[link.node as usize];
                }
                let val = alpha * sum + base;
                if !val.is_finite() {
                    return Err(CentralityError::Overflow);
                }
                *next_v = val;
                err += (val - x[v]).abs();
            }
        }

        if !err.is_finite() {
            return Err(CentralityError::Overflow);
        }
        if err < threshold {
            return Ok(next);
        }
        std::mem::swap(&mut x, &mut next);
    }

    Err(CentralityError::NoConvergence {
        iterations: max_iter,
    })
}

/// Unweighted HITS (Hubs and Authorities) with L1 normalization matching
/// NetworkX 3.5 `nx.hits(..., normalized=True)`.
pub fn hits<N, E>(
    g: &DiNetwork<N, E>,
    tol: f64,
    max_iter: usize,
) -> Result<HitsScores, CentralityError> {
    hits_impl(g, None, tol, max_iter)
}

/// Weighted HITS (Hubs and Authorities) with L1 normalization matching
/// NetworkX 3.5 `nx.hits(..., normalized=True)` on weighted graphs.
pub fn hits_by<N, E>(
    g: &DiNetwork<N, E>,
    weight: impl Fn(&E) -> f64,
    tol: f64,
    max_iter: usize,
) -> Result<HitsScores, CentralityError> {
    validate_iter_tol(tol, max_iter)?;
    if g.node_count() == 0 {
        return Ok(HitsScores {
            hubs: Vec::new(),
            authorities: Vec::new(),
        });
    }
    let weights = collect_nonneg_weights(g.edges(), weight)?;
    hits_impl(g, Some(&weights), tol, max_iter)
}

fn hits_impl<N, E>(
    g: &DiNetwork<N, E>,
    weights: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<HitsScores, CentralityError> {
    validate_iter_tol(tol, max_iter)?;
    let n = g.node_count();
    if n == 0 {
        return Ok(HitsScores {
            hubs: Vec::new(),
            authorities: Vec::new(),
        });
    }
    if g.edge_count() == 0 {
        return Ok(HitsScores {
            hubs: vec![0.0; n],
            authorities: vec![0.0; n],
        });
    }

    let topo = g.topology();
    let mut h = vec![1.0 / n as f64; n];
    let mut h_next = vec![0.0f64; n];
    let mut a = vec![0.0f64; n];

    for _ in 0..max_iter {
        // a = A^T * h (pull over in_neighbors)
        let mut max_a = 0.0f64;
        if let Some(ws) = weights {
            for (v, a_v) in a.iter_mut().enumerate() {
                let mut sum = 0.0;
                for link in topo.in_neighbors(v) {
                    sum += h[link.node as usize] * ws[link.edge as usize];
                }
                if !sum.is_finite() {
                    return Err(CentralityError::Overflow);
                }
                *a_v = sum;
                if sum > max_a {
                    max_a = sum;
                }
            }
        } else {
            for (v, a_v) in a.iter_mut().enumerate() {
                let mut sum = 0.0;
                for link in topo.in_neighbors(v) {
                    sum += h[link.node as usize];
                }
                if !sum.is_finite() {
                    return Err(CentralityError::Overflow);
                }
                *a_v = sum;
                if sum > max_a {
                    max_a = sum;
                }
            }
        }
        if max_a == 0.0 {
            return Ok(HitsScores {
                hubs: vec![0.0; n],
                authorities: vec![0.0; n],
            });
        }
        let inv_a = 1.0 / max_a;
        for val in &mut a {
            *val *= inv_a;
        }

        // h_next = A * a (pull over out_neighbors)
        let mut max_h = 0.0f64;
        if let Some(ws) = weights {
            for (u, h_u) in h_next.iter_mut().enumerate() {
                let mut sum = 0.0;
                for link in topo.out_neighbors(u) {
                    sum += a[link.node as usize] * ws[link.edge as usize];
                }
                if !sum.is_finite() {
                    return Err(CentralityError::Overflow);
                }
                *h_u = sum;
                if sum > max_h {
                    max_h = sum;
                }
            }
        } else {
            for (u, h_u) in h_next.iter_mut().enumerate() {
                let mut sum = 0.0;
                for link in topo.out_neighbors(u) {
                    sum += a[link.node as usize];
                }
                if !sum.is_finite() {
                    return Err(CentralityError::Overflow);
                }
                *h_u = sum;
                if sum > max_h {
                    max_h = sum;
                }
            }
        }
        if max_h == 0.0 {
            return Ok(HitsScores {
                hubs: vec![0.0; n],
                authorities: vec![0.0; n],
            });
        }
        let inv_h = 1.0 / max_h;
        let mut err = 0.0f64;
        for i in 0..n {
            h_next[i] *= inv_h;
            err += (h_next[i] - h[i]).abs();
        }
        std::mem::swap(&mut h, &mut h_next);
        if !err.is_finite() {
            return Err(CentralityError::Overflow);
        }
        if err < tol {
            // Recompute `a = A^T * h` from the converged `h` for exact pair consistency.
            if let Some(ws) = weights {
                for (v, a_v) in a.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for link in topo.in_neighbors(v) {
                        sum += h[link.node as usize] * ws[link.edge as usize];
                    }
                    *a_v = sum;
                }
            } else {
                for (v, a_v) in a.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for link in topo.in_neighbors(v) {
                        sum += h[link.node as usize];
                    }
                    *a_v = sum;
                }
            }
            let sum_h: f64 = h.iter().sum();
            let sum_a: f64 = a.iter().sum();
            if sum_h > 0.0 {
                let inv = 1.0 / sum_h;
                for val in &mut h {
                    *val *= inv;
                }
            }
            if sum_a > 0.0 {
                let inv = 1.0 / sum_a;
                for val in &mut a {
                    *val *= inv;
                }
            }
            return Ok(HitsScores {
                hubs: h,
                authorities: a,
            });
        }
    }

    Err(CentralityError::NoConvergence {
        iterations: max_iter,
    })
}

// ============================================================================
// 5. Directed Katz & Eigenvector
// ============================================================================

/// Directed Katz centrality (in-edge aggregation, unit L2 normalized),
/// matching NetworkX 3.5 `nx.katz_centrality`.
pub fn directed_katz<N, E>(
    g: &DiNetwork<N, E>,
    alpha: f64,
    beta: f64,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CentralityError> {
    directed_katz_impl(g, None, alpha, beta, tol, max_iter)
}

/// Weighted directed Katz centrality matching NetworkX 3.5
/// `nx.katz_centrality(..., weight=...)`.
pub fn directed_katz_by<N, E>(
    g: &DiNetwork<N, E>,
    weight: impl Fn(&E) -> f64,
    alpha: f64,
    beta: f64,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CentralityError> {
    validate_katz_params(alpha, beta, tol, max_iter)?;
    if g.node_count() == 0 {
        return Ok(Vec::new());
    }
    let weights = collect_nonneg_weights(g.edges(), weight)?;
    directed_katz_impl(g, Some(&weights), alpha, beta, tol, max_iter)
}

fn directed_katz_impl<N, E>(
    g: &DiNetwork<N, E>,
    weights: Option<&[f64]>,
    alpha: f64,
    beta: f64,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CentralityError> {
    validate_katz_params(alpha, beta, tol, max_iter)?;
    let n = g.node_count();
    if n == 0 {
        return Ok(Vec::new());
    }
    let topo = g.topology();
    let threshold = (n as f64) * tol;
    let mut x = vec![0.0f64; n];
    let mut next = vec![0.0f64; n];

    for _ in 0..max_iter {
        let mut err = 0.0;
        if let Some(ws) = weights {
            for (v, next_v) in next.iter_mut().enumerate() {
                let mut sum = 0.0;
                for link in topo.in_neighbors(v) {
                    sum += x[link.node as usize] * ws[link.edge as usize];
                }
                let val = alpha * sum + beta;
                if !val.is_finite() {
                    return Err(CentralityError::Overflow);
                }
                *next_v = val;
                err += (val - x[v]).abs();
            }
        } else {
            for (v, next_v) in next.iter_mut().enumerate() {
                let mut sum = 0.0;
                for link in topo.in_neighbors(v) {
                    sum += x[link.node as usize];
                }
                let val = alpha * sum + beta;
                if !val.is_finite() {
                    return Err(CentralityError::Overflow);
                }
                *next_v = val;
                err += (val - x[v]).abs();
            }
        }
        if !err.is_finite() {
            return Err(CentralityError::Overflow);
        }
        if err < threshold {
            normalize_l2(&mut next)?;
            return Ok(next);
        }
        std::mem::swap(&mut x, &mut next);
    }

    Err(CentralityError::NoConvergence {
        iterations: max_iter,
    })
}

/// Directed left-eigenvector centrality (`(A^T + I)` power iteration over in-edges,
/// unit L2 normalized), matching NetworkX 3.5 `nx.eigenvector_centrality`.
pub fn directed_eigenvector<N, E>(
    g: &DiNetwork<N, E>,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CentralityError> {
    directed_eigenvector_impl(g, None, tol, max_iter)
}

/// Weighted directed left-eigenvector centrality matching NetworkX 3.5
/// `nx.eigenvector_centrality(..., weight=...)`.
pub fn directed_eigenvector_by<N, E>(
    g: &DiNetwork<N, E>,
    weight: impl Fn(&E) -> f64,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CentralityError> {
    validate_iter_tol(tol, max_iter)?;
    if g.node_count() == 0 {
        return Err(CentralityError::EmptyGraph);
    }
    let weights = collect_nonneg_weights(g.edges(), weight)?;
    directed_eigenvector_impl(g, Some(&weights), tol, max_iter)
}

fn directed_eigenvector_impl<N, E>(
    g: &DiNetwork<N, E>,
    weights: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, CentralityError> {
    validate_iter_tol(tol, max_iter)?;
    let n = g.node_count();
    if n == 0 {
        return Err(CentralityError::EmptyGraph);
    }
    let topo = g.topology();
    let threshold = (n as f64) * tol;
    let mut x = vec![1.0 / n as f64; n];
    let mut next = vec![0.0f64; n];

    for _ in 0..max_iter {
        if let Some(ws) = weights {
            for (v, next_v) in next.iter_mut().enumerate() {
                let mut sum = x[v];
                for link in topo.in_neighbors(v) {
                    sum += x[link.node as usize] * ws[link.edge as usize];
                }
                if !sum.is_finite() {
                    return Err(CentralityError::Overflow);
                }
                *next_v = sum;
            }
        } else {
            for (v, next_v) in next.iter_mut().enumerate() {
                let mut sum = x[v];
                for link in topo.in_neighbors(v) {
                    sum += x[link.node as usize];
                }
                if !sum.is_finite() {
                    return Err(CentralityError::Overflow);
                }
                *next_v = sum;
            }
        }

        normalize_l2(&mut next)?;

        let mut err = 0.0;
        for (a, b) in next.iter().zip(&x) {
            err += (a - b).abs();
        }
        if !err.is_finite() {
            return Err(CentralityError::Overflow);
        }
        if err < threshold {
            return Ok(next);
        }
        std::mem::swap(&mut x, &mut next);
    }

    Err(CentralityError::NoConvergence {
        iterations: max_iter,
    })
}
