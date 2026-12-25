//! Social-network structural centralities: signed Bonacich power centrality
//! (Bonacich 1987, matching `igraph::power_centrality`) and Burt's structural
//! holes (`effective_size` and `constraint`, unweighted and weighted, matching
//! NetworkX 3.5).

use crate::centrality::iterative::validate_iter_tol;
use crate::centrality::{Error, collect_strengths};
use crate::{Neighbor, Network};
use std::cmp::Ordering;

/// Signed Bonacich power centrality (Bonacich 1987, matching `igraph::power_centrality`).
///
/// Solves the linear system `(I - beta * A) c = A * 1` for both positive and negative
/// attenuation factors `beta`, and rescales the solution by a positive constant so that
/// `sum_i c_i^2 == n` whenever `||c||_2 > 0` (preserving all signs).
///
/// Positive `beta` rewards connections to well-connected (central) neighbours; negative
/// `beta` rewards connections to weakly connected (dependent) neighbours, capturing
/// bargaining power in exchange networks.
///
/// # Convergence and convention
/// - Empty graphs return an empty vector.
/// - Edgeless graphs return `vec![0.0; n]`.
/// - `beta == 0.0` returns the degree vector rescaled so `sum_i c_i^2 == n` (or zeros if
///   edgeless).
/// - For non-zero `beta`, uses direct Neumann fixed-point iteration
///   `c_{k+1} = deg + beta * A c_k` starting from `c_0 = deg`, which converges geometrically
///   whenever `|beta| < 1 / lambda_1(A)` (where `lambda_1` is the spectral radius of `A`).
///   Stopping criterion is L1 step change `< n * tol`.
/// - Returns [`Error::InvalidParameter`] if `beta` is non-finite, `max_iter == 0`, or
///   `tol` is non-finite / non-positive.
/// - Returns [`Error::IllConditioned`] if iterates overflow (divergent `|beta| >= 1 / lambda_1`),
///   or [`Error::NoConvergence`] if the stopping tolerance is not reached within `max_iter`.
pub fn bonacich_power<N, E>(
    g: &Network<N, E>,
    beta: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    if !beta.is_finite() {
        return Err(Error::InvalidParameter("beta must be finite"));
    }
    validate_iter_tol(max_iter, tol)?;

    let n = g.node_count();
    if n == 0 {
        return Ok(Vec::new());
    }
    if g.edge_count() == 0 {
        return Ok(vec![0.0; n]);
    }

    let deg: Vec<f64> = g.rows().map(|row| row.len() as f64).collect();
    if beta == 0.0 {
        let mut c = deg;
        rescale_bonacich(&mut c)?;
        return Ok(c);
    }

    let threshold = (n as f64) * tol;
    let mut x = deg.clone();
    let mut next = vec![0.0; n];

    for _ in 0..max_iter {
        let mut err = 0.0;
        for (u, row) in g.rows().enumerate() {
            let mut sum = 0.0;
            for link in row {
                sum += x[link.node as usize];
            }
            let val = deg[u] + beta * sum;
            if !val.is_finite() {
                return Err(Error::IllConditioned);
            }
            next[u] = val;
            err += (val - x[u]).abs();
        }
        if !err.is_finite() {
            return Err(Error::IllConditioned);
        }
        if err < threshold {
            rescale_bonacich(&mut next)?;
            return Ok(next);
        }
        std::mem::swap(&mut x, &mut next);
    }

    Err(Error::NoConvergence {
        iterations: max_iter,
    })
}

/// Rescale `values` by a positive scalar so that `sum_i values[i]^2 == values.len()`
/// whenever the vector is non-zero.
fn rescale_bonacich(values: &mut [f64]) -> Result<(), Error> {
    let n = values.len();
    if n == 0 {
        return Ok(());
    }
    let mut max_abs = 0.0_f64;
    for &v in values.iter() {
        if !v.is_finite() {
            return Err(Error::IllConditioned);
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
    if !norm.is_finite() || norm == 0.0 {
        return Err(Error::IllConditioned);
    }
    let target = (n as f64).sqrt();
    let scale = target / norm;
    if scale.is_finite() {
        for v in values.iter_mut() {
            *v *= scale;
        }
    } else {
        for v in values.iter_mut() {
            *v = (*v / norm) * target;
        }
    }
    Ok(())
}

/// Burt's effective size on an unweighted simple undirected network (Burt 1992 / Borgatti 1997).
///
/// For each non-isolated node `u` of degree `d > 0`, computes
/// `effective_size(u) = d - (2 * t_u) / d`, where `t_u` is the number of edges among
/// neighbours of `u`. Matches NetworkX 3.5 `nx.effective_size(G, weight=None)` on all
/// non-isolated nodes.
///
/// # Isolate convention
/// NetworkX returns `NaN` for isolated nodes (`deg(u) == 0`). Following `networky`'s
/// NaN-free convention, isolates receive `0.0`.
pub fn effective_size<N, E>(g: &Network<N, E>) -> Vec<f64> {
    let n = g.node_count();
    if n == 0 {
        return Vec::new();
    }
    if g.edge_count() == 0 {
        return vec![0.0; n];
    }

    // Each triangle {a, b, c} has one edge opposite each vertex; iterating over canonical
    // edges (a, b) and incrementing tri[c] for each common neighbour c in N(a) ∩ N(b)
    // yields the exact count t_u of edges among neighbours of u.
    let topo = g.topology();
    let mut tri = vec![0u64; n];
    for &(a, b) in g.endpoints() {
        let na = topo.neighbors(a as usize);
        let nb = topo.neighbors(b as usize);
        let (mut i, mut j) = (0, 0);
        while i < na.len() && j < nb.len() {
            match na[i].node.cmp(&nb[j].node) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    tri[na[i].node as usize] += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
    }

    g.rows()
        .enumerate()
        .map(|(u, row)| {
            let d = row.len();
            if d == 0 {
                0.0
            } else {
                d as f64 - (2 * tri[u]) as f64 / d as f64
            }
        })
        .collect()
}

/// Weighted Burt's effective size using explicit non-negative edge strengths.
///
/// For each node `u` with positive total incident strength, computes
/// `sum_{j in N^+(u)} (1 - sum_{q in N(u) ∩ N(j)} p_{uq} * m_{jq})`, where
/// `N^+(u)` is the set of neighbours with positive tie strength `w_{uj} > 0`,
/// `p_{uq} = w_{uq} / sum_{k in N(u)} w_{uk}` is the proportional tie strength, and
/// `m_{jq} = w_{jq} / max_{k in N(j)} w_{jk}` is the marginal tie strength.
/// Matches NetworkX 3.5 `nx.effective_size(G, weight=...)` on all nodes with positive
/// incident strength; isolated and zero-strength nodes receive `0.0` (instead of `NaN`).
///
/// Per-node scaling by `max_{k in N(u)} w_{uk}` keeps ratios exact and overflow-free
/// across arbitrary positive weight scales.
/// Returns [`Error::InvalidStrength`] if any edge strength is negative or non-finite.
pub fn effective_size_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    let weights = collect_strengths(g.edges(), strength)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if g.edge_count() == 0 {
        return Ok(vec![0.0; n]);
    }

    let (max_w, scaled_sum) = node_weight_scales(g, &weights);
    let topo = g.topology();
    let mut out = vec![0.0; n];

    for u in 0..n {
        let max_u = max_w[u];
        if max_u == 0.0 {
            continue;
        }
        let sum_u = scaled_sum[u];
        let u_row = topo.neighbors(u);
        let mut total = 0.0;

        for link_j in u_row {
            let w_uj = weights[link_j.edge as usize];
            if w_uj == 0.0 {
                continue;
            }
            let j = link_j.node as usize;
            let max_j = max_w[j];
            let j_row = topo.neighbors(j);

            let mut redundancy = 0.0;
            for_each_common_neighbor(u_row, j_row, |_q, e_uq, e_jq| {
                let w_uq = weights[e_uq];
                let w_jq = weights[e_jq];
                if w_uq > 0.0 && w_jq > 0.0 {
                    let p_uq = (w_uq / max_u) / sum_u;
                    let m_jq = w_jq / max_j;
                    redundancy += p_uq * m_jq;
                }
            });
            total += 1.0 - redundancy;
        }
        out[u] = total;
    }

    Ok(out)
}

/// Burt's dyadic network constraint on an unweighted simple undirected network (Burt 1992).
///
/// For each non-isolated node `u` of degree `d_u > 0`, computes
/// `C_u = sum_{j in N(u)} (p_{uj} + sum_{q in N(u) ∩ N(j)} p_{uq} * p_{qj})^2`,
/// where `p_{ab} = 1 / deg(a)`. Matches NetworkX 3.5 `nx.constraint(G, weight=None)` on
/// all non-isolated nodes.
///
/// # Isolate convention
/// NetworkX returns `NaN` for isolated nodes (`deg(u) == 0`). Following `networky`'s
/// NaN-free convention, isolates receive `0.0`.
pub fn constraint<N, E>(g: &Network<N, E>) -> Vec<f64> {
    let n = g.node_count();
    if n == 0 {
        return Vec::new();
    }
    if g.edge_count() == 0 {
        return vec![0.0; n];
    }

    let topo = g.topology();
    let inv_deg: Vec<f64> = (0..n)
        .map(|u| {
            let d = topo.degree(u);
            if d == 0 { 0.0 } else { 1.0 / d as f64 }
        })
        .collect();

    let mut out = vec![0.0; n];
    for u in 0..n {
        let u_row = topo.neighbors(u);
        if u_row.is_empty() {
            continue;
        }
        let inv_du = inv_deg[u];
        let mut total = 0.0;

        for link_j in u_row {
            let j_row = topo.neighbors(link_j.node as usize);
            let mut indirect_inv_dq = 0.0;
            for_each_common_neighbor(u_row, j_row, |q, _e_uq, _e_jq| {
                indirect_inv_dq += inv_deg[q];
            });
            let local = inv_du * (1.0 + indirect_inv_dq);
            total += local * local;
        }
        out[u] = total;
    }

    out
}

/// Weighted Burt's dyadic network constraint using explicit non-negative edge strengths.
///
/// For each node `u` with positive total incident strength, computes
/// `C_u = sum_{j in N^+(u)} (p_{uj} + sum_{q in N(u) ∩ N(j)} p_{uq} * p_{qj})^2`,
/// where `N^+(u)` is the set of neighbours with `w_{uj} > 0` and
/// `p_{ab} = w_{ab} / sum_{k in N(a)} w_{ak}`.
/// Matches NetworkX 3.5 `nx.constraint(G, weight=...)` on all nodes with positive
/// incident strength; isolated and zero-strength nodes receive `0.0` (instead of `NaN`).
///
/// Per-node scaling by `max_{k in N(u)} w_{uk}` keeps ratios exact and overflow-free
/// across arbitrary positive weight scales.
/// Returns [`Error::InvalidStrength`] if any edge strength is negative or non-finite.
pub fn constraint_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    let weights = collect_strengths(g.edges(), strength)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if g.edge_count() == 0 {
        return Ok(vec![0.0; n]);
    }

    let (max_w, scaled_sum) = node_weight_scales(g, &weights);
    let topo = g.topology();
    let mut out = vec![0.0; n];

    for u in 0..n {
        let max_u = max_w[u];
        if max_u == 0.0 {
            continue;
        }
        let sum_u = scaled_sum[u];
        let u_row = topo.neighbors(u);
        let mut total = 0.0;

        for link_j in u_row {
            let w_uj = weights[link_j.edge as usize];
            if w_uj == 0.0 {
                continue;
            }
            let direct = (w_uj / max_u) / sum_u;
            let j_row = topo.neighbors(link_j.node as usize);

            let mut indirect = 0.0;
            for_each_common_neighbor(u_row, j_row, |q, e_uq, e_jq| {
                let max_q = max_w[q];
                let w_uq = weights[e_uq];
                let w_qj = weights[e_jq];
                if max_q > 0.0 && w_uq > 0.0 && w_qj > 0.0 {
                    let p_uq = (w_uq / max_u) / sum_u;
                    let p_qj = (w_qj / max_q) / scaled_sum[q];
                    indirect += p_uq * p_qj;
                }
            });
            let local = direct + indirect;
            total += local * local;
        }
        out[u] = total;
    }

    Ok(out)
}

fn node_weight_scales<N, E>(g: &Network<N, E>, weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = g.node_count();
    let mut max_w = vec![0.0; n];
    let mut scaled_sum = vec![0.0; n];
    for (u, row) in g.rows().enumerate() {
        let mut mx = 0.0_f64;
        for link in row {
            mx = mx.max(weights[link.edge as usize]);
        }
        max_w[u] = mx;
        if mx > 0.0 {
            let mut s = 0.0;
            for link in row {
                s += weights[link.edge as usize] / mx;
            }
            scaled_sum[u] = s;
        }
    }
    (max_w, scaled_sum)
}

#[inline]
fn for_each_common_neighbor(
    a: &[Neighbor],
    b: &[Neighbor],
    mut visit: impl FnMut(usize, usize, usize),
) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let na = a[i].node;
        let nb = b[j].node;
        match na.cmp(&nb) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                visit(na as usize, a[i].edge as usize, b[j].edge as usize);
                i += 1;
                j += 1;
            }
        }
    }
}
