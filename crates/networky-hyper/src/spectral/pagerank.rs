//! Hypergraph random-walk PageRank.

use super::*;

/// Hypergraph PageRank with default options (`alpha = 0.85`, `max_iter = 100`, `tol = 1e-6`,
/// `allow_self_return = false`) and unit hyperedge weights.
///
/// On 2-uniform hypergraphs (simple graphs), matches [`networky::pagerank`] to machine precision.
pub fn hyper_pagerank<N, E>(hg: &Hypergraph<N, E>) -> Result<Vec<f64>, HyperError> {
    hyper_pagerank_weighted(hg, None, HyperPageRankOptions::default())
}

/// Unweighted hypergraph PageRank with explicit [`HyperPageRankOptions`].
pub fn hyper_pagerank_with<N, E>(
    hg: &Hypergraph<N, E>,
    options: HyperPageRankOptions,
) -> Result<Vec<f64>, HyperError> {
    hyper_pagerank_weighted(hg, None, options)
}

/// Weighted hypergraph PageRank (Zhou–Huang–Schölkopf 2006 / Chitra–Raphael 2019).
///
/// From node `u`, picks an incident hyperedge `e` proportional to `w_e`, then transitions
/// uniformly to `v ∈ e \ {u}` (when `allow_self_return == false`) or `v ∈ e` (when
/// `allow_self_return == true`). Isolated/zero-out-strength vertices act as dangling nodes
/// redistributing their mass uniformly. Runs in `O(nnz)` per iteration.
pub fn hyper_pagerank_weighted<N, E>(
    hg: &Hypergraph<N, E>,
    edge_weights: Option<&[f64]>,
    options: HyperPageRankOptions,
) -> Result<Vec<f64>, HyperError> {
    validate_iter_tol(options.max_iter, options.tol)?;
    if !options.alpha.is_finite() || !(0.0..1.0).contains(&options.alpha) {
        return Err(HyperError::InvalidParameter {
            field: "alpha",
            reason: "must be finite in [0, 1)",
        });
    }
    validate_weights(hg, None, edge_weights)?;

    let topo = hg.topology();
    let n = topo.node_count();
    let m = topo.edge_count();
    if n == 0 {
        return Ok(Vec::new());
    }

    let min_size = if options.allow_self_return { 1 } else { 2 };

    // Normalize incident edge weights per node by each node's maximum incident positive
    // weight (`max_inc[u]`). Every ratio `w_e / max_inc[u]` lies in `[0, 1]` and
    // `deg_rel[u] = sum (w_e / max_inc[u])` lies in `[1, deg(u)]`, making transition
    // probabilities strictly scale-invariant across `[f64::MIN_POSITIVE_SUBNORMAL .. f64::MAX]`.
    let mut max_inc = vec![0.0f64; n];
    if let Some(ws) = edge_weights {
        for (e, &w) in ws.iter().enumerate().take(m) {
            let members = topo.edge_members(e);
            if members.len() < min_size || w == 0.0 {
                continue;
            }
            for &u in members {
                let ui = u as usize;
                if w > max_inc[ui] {
                    max_inc[ui] = w;
                }
            }
        }
    } else {
        for e in 0..m {
            let members = topo.edge_members(e);
            if members.len() < min_size {
                continue;
            }
            for &u in members {
                max_inc[u as usize] = 1.0;
            }
        }
    }

    let mut deg_rel = vec![0.0f64; n];
    for e in 0..m {
        let members = topo.edge_members(e);
        if members.len() < min_size {
            continue;
        }
        let w = edge_weights.map_or(1.0, |ws| ws[e]);
        if w == 0.0 {
            continue;
        }
        for &u in members {
            let ui = u as usize;
            deg_rel[ui] += w / max_inc[ui];
        }
    }

    let mut inv_deg = vec![0.0f64; n];
    let mut dangling = Vec::new();
    for u in 0..n {
        if deg_rel[u] == 0.0 {
            dangling.push(u);
        } else {
            inv_deg[u] = 1.0 / deg_rel[u];
        }
    }

    let inv_n = 1.0 / n as f64;
    let threshold = (n as f64) * options.tol;
    let alpha = options.alpha;

    let mut x = vec![inv_n; n];
    let mut scaled = vec![0.0; n];
    let mut next = vec![0.0; n];
    let mut member_mass = if edge_weights.is_some() && !options.allow_self_return {
        vec![0.0f64; hg.max_edge_size()]
    } else {
        Vec::new()
    };

    for _ in 0..options.max_iter {
        let mut dangle_sum = 0.0;
        for &u in &dangling {
            dangle_sum += x[u];
        }
        let base = (alpha * dangle_sum + (1.0 - alpha)) * inv_n;

        for i in 0..n {
            scaled[i] = x[i] * inv_deg[i];
        }
        next.fill(0.0);

        if let Some(ws) = edge_weights {
            if options.allow_self_return {
                for (e, &w) in ws.iter().enumerate().take(m) {
                    if w == 0.0 {
                        continue;
                    }
                    let members = topo.edge_members(e);
                    let k = members.len();
                    let mut sum_m = 0.0;
                    for &u in members {
                        let ui = u as usize;
                        sum_m += scaled[ui] * (w / max_inc[ui]);
                    }
                    let contrib = sum_m / k as f64;
                    for &u in members {
                        next[u as usize] += contrib;
                    }
                }
            } else {
                for (e, &w) in ws.iter().enumerate().take(m) {
                    if w == 0.0 {
                        continue;
                    }
                    let members = topo.edge_members(e);
                    let k = members.len();
                    if k < 2 {
                        continue;
                    }
                    let mut sum_m = 0.0;
                    for (idx, &u) in members.iter().enumerate() {
                        let ui = u as usize;
                        let mu = scaled[ui] * (w / max_inc[ui]);
                        member_mass[idx] = mu;
                        sum_m += mu;
                    }
                    let inv_km1 = 1.0 / (k - 1) as f64;
                    for (idx, &u) in members.iter().enumerate() {
                        next[u as usize] += (sum_m - member_mass[idx]).max(0.0) * inv_km1;
                    }
                }
            }
        } else if options.allow_self_return {
            for e in 0..m {
                let members = topo.edge_members(e);
                let k = members.len();
                let mut sum_s = 0.0;
                for &u in members {
                    sum_s += scaled[u as usize];
                }
                let contrib = sum_s / k as f64;
                for &u in members {
                    next[u as usize] += contrib;
                }
            }
        } else {
            for e in 0..m {
                let members = topo.edge_members(e);
                let k = members.len();
                if k < 2 {
                    continue;
                }
                let mut sum_s = 0.0;
                for &u in members {
                    sum_s += scaled[u as usize];
                }
                let inv_km1 = 1.0 / (k - 1) as f64;
                for &u in members {
                    let ui = u as usize;
                    next[ui] += (sum_s - scaled[ui]) * inv_km1;
                }
            }
        }

        let mut err = 0.0;
        let mut mass = 0.0;
        for i in 0..n {
            let val = alpha * next[i] + base;
            if !val.is_finite() {
                return Err(HyperError::NonConvergent);
            }
            next[i] = val;
            mass += val;
            err += (val - x[i]).abs();
        }
        if err < threshold {
            if !mass.is_finite() || (mass - 1.0).abs() >= 1e-9 {
                return Err(HyperError::NonConvergent);
            }
            return Ok(next);
        }
        std::mem::swap(&mut x, &mut next);
    }

    Err(HyperError::NonConvergent)
}
