//! Clique-expansion (CEC) and H-eigenvector (HEC) centralities plus tensor contraction kernels.

use super::*;

/// Clique-expansion eigenvector centrality (CEC, Benson 2019) with default tolerances
/// (`max_iter = 5000`, `tol = 1e-11`).
///
/// Computes the dominant Perron eigenpair of the clique-expansion adjacency matrix
/// `W_{uv} = |{e : {u, v} ⊆ e}|` (`u != v`) in `O(nnz)` per iteration without materializing `W`.
pub fn cec_centrality<N, E>(hg: &Hypergraph<N, E>) -> Result<EigenCentrality, HyperError> {
    cec_centrality_with(hg, DEFAULT_EIGEN_MAX_ITER, DEFAULT_EIGEN_TOL)
}

/// Clique-expansion eigenvector centrality (CEC) with explicit `max_iter` and `tol`.
pub fn cec_centrality_with<N, E>(
    hg: &Hypergraph<N, E>,
    max_iter: usize,
    tol: f64,
) -> Result<EigenCentrality, HyperError> {
    validate_iter_tol(max_iter, tol)?;
    let topo = hg.topology();
    let n = topo.node_count();
    if n == 0 {
        return Ok(EigenCentrality {
            scores: Vec::new(),
            eigenvalue: 0.0,
            iterations: 0,
            residual: 0.0,
        });
    }

    let mut active = vec![false; n];
    let mut active_count = 0usize;
    for e in 0..topo.edge_count() {
        let members = topo.edge_members(e);
        if members.len() >= 2 {
            for &u in members {
                if !active[u as usize] {
                    active[u as usize] = true;
                    active_count += 1;
                }
            }
        }
    }

    if active_count == 0 {
        return Ok(EigenCentrality {
            scores: vec![1.0 / n as f64; n],
            eigenvalue: 0.0,
            iterations: 0,
            residual: 0.0,
        });
    }

    let mut x = vec![0.0; n];
    let init = 1.0 / active_count as f64;
    for i in 0..n {
        if active[i] {
            x[i] = init;
        }
    }
    let mut wx = vec![0.0; n];
    let mut next = vec![0.0; n];
    let shift = 1.0;

    for iter in 0..max_iter {
        clique_matvec(topo, &x, &mut wx);
        let lambda: f64 = wx.iter().sum();
        let mut res = 0.0;
        for i in 0..n {
            res += (wx[i] - lambda * x[i]).abs();
        }
        if !res.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        if res <= tol {
            return Ok(EigenCentrality {
                scores: x,
                eigenvalue: lambda,
                iterations: iter + 1,
                residual: res,
            });
        }

        let mut norm = 0.0;
        for i in 0..n {
            let v = if active[i] { wx[i] + shift * x[i] } else { 0.0 };
            next[i] = v;
            norm += v;
        }
        if norm == 0.0 || !norm.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        let inv = 1.0 / norm;
        for v in &mut next {
            *v *= inv;
        }
        std::mem::swap(&mut x, &mut next);
    }

    Err(HyperError::NonConvergent)
}

#[inline]
fn clique_matvec(topo: &HyperTopology, x: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for e in 0..topo.edge_count() {
        let members = topo.edge_members(e);
        if members.len() < 2 {
            continue;
        }
        let mut sum = 0.0;
        for &u in members {
            sum += x[u as usize];
        }
        for &u in members {
            let ui = u as usize;
            out[ui] += sum - x[ui];
        }
    }
}

/// Computes `(T x^{k-1})_i = sum_{e containing i, |e| >= 2} prod_{j in e \ {i}} x_j`
/// in `O(nnz)` time without divisions using prefix–suffix products.
#[inline]
fn tensor_contract(topo: &HyperTopology, x: &[f64], out: &mut [f64], pref: &mut [f64]) {
    out.fill(0.0);
    for e in 0..topo.edge_count() {
        let members = topo.edge_members(e);
        let k = members.len();
        if k < 2 {
            continue;
        }
        pref[0] = 1.0;
        for t in 1..k {
            pref[t] = pref[t - 1] * x[members[t - 1] as usize];
        }
        let mut suf = 1.0;
        for t in (0..k).rev() {
            let u = members[t] as usize;
            out[u] += pref[t] * suf;
            suf *= x[u];
        }
    }
}

/// Computes `(y_scaled, log_scale)` such that `(T x)_i = exp(log_scale) * y_scaled[i]`
/// with `||y_scaled||_1 == 1.0`, operating entirely in log-space so arbitrarily large
/// hyperedge orders never underflow or overflow. Works for both uniform and non-uniform
/// hypergraphs. Returns `None` if the contraction vanishes identically or is non-finite.
fn tensor_contract_log_space(
    topo: &HyperTopology,
    x: &[f64],
    y_out: &mut [f64],
    log_x: &mut [f64],
) -> Option<f64> {
    for (dst, &val) in log_x.iter_mut().zip(x.iter()) {
        *dst = if val > 0.0 && val.is_finite() {
            val.ln()
        } else {
            f64::NEG_INFINITY
        };
    }

    let mut max_log = f64::NEG_INFINITY;
    for e in 0..topo.edge_count() {
        let members = topo.edge_members(e);
        if members.len() < 2 {
            continue;
        }
        let mut zeros = 0usize;
        let mut log_sum = 0.0f64;
        let mut min_log = f64::INFINITY;
        for &u in members {
            let lv = log_x[u as usize];
            if !lv.is_finite() {
                zeros += 1;
                if zeros >= 2 {
                    break;
                }
            } else {
                log_sum += lv;
                if lv < min_log {
                    min_log = lv;
                }
            }
        }
        if zeros >= 2 {
            continue;
        }
        let edge_max = if zeros == 1 {
            log_sum
        } else {
            log_sum - min_log
        };
        if edge_max > max_log {
            max_log = edge_max;
        }
    }

    if !max_log.is_finite() {
        return None;
    }

    y_out.fill(0.0);
    for e in 0..topo.edge_count() {
        let members = topo.edge_members(e);
        if members.len() < 2 {
            continue;
        }
        let mut zeros = 0usize;
        let mut zero_node = 0usize;
        let mut log_sum = 0.0f64;
        for &u in members {
            let ui = u as usize;
            let lv = log_x[ui];
            if !lv.is_finite() {
                zeros += 1;
                zero_node = ui;
                if zeros >= 2 {
                    break;
                }
            } else {
                log_sum += lv;
            }
        }
        if zeros >= 2 {
            continue;
        }
        if zeros == 1 {
            y_out[zero_node] += (log_sum - max_log).exp();
        } else {
            for &u in members {
                let ui = u as usize;
                y_out[ui] += (log_sum - log_x[ui] - max_log).exp();
            }
        }
    }

    let sum_y: f64 = y_out.iter().sum();
    if sum_y <= 0.0 || !sum_y.is_finite() {
        return None;
    }
    let inv_sum = 1.0 / sum_y;
    for v in y_out.iter_mut() {
        *v *= inv_sum;
    }
    Some(max_log + sum_y.ln())
}

/// Computes `(y_scaled, log_scale)` on a `k`-uniform hypergraph such that
/// `T x^{k-1} = exp(log_scale) * y_scaled` with `||y_scaled||_1 == 1.0`.
/// Scales `x` by `max(x)` on the fast path and falls back to exact log-space whenever
/// products approach underflow, preventing silent underflow at arbitrary `k`.
pub(super) fn tensor_contract_uniform_scaled(
    topo: &HyperTopology,
    k: usize,
    x: &[f64],
    y_out: &mut [f64],
    u_buf: &mut [f64],
    log_x: &mut [f64],
    pref: &mut [f64],
) -> Option<f64> {
    let max_x = x.iter().copied().fold(0.0f64, f64::max);
    if max_x <= 0.0 || !max_x.is_finite() {
        return None;
    }
    let inv_max = 1.0 / max_x;
    for (dst, &src) in u_buf.iter_mut().zip(x.iter()) {
        *dst = src * inv_max;
    }

    tensor_contract(topo, u_buf, y_out, pref);
    let sum_y: f64 = y_out.iter().sum();
    if sum_y >= 1e-150 && sum_y.is_finite() {
        let inv_sum = 1.0 / sum_y;
        for v in y_out.iter_mut() {
            *v *= inv_sum;
        }
        return Some((k - 1) as f64 * max_x.ln() + sum_y.ln());
    }

    tensor_contract_log_space(topo, x, y_out, log_x)
}

/// Computes `(y_scaled, log_scale)` on a general (possibly non-uniform) hypergraph for
/// L1-normalized `x`, falling back to log-space if direct products approach underflow.
pub(super) fn tensor_contract_general_scaled(
    topo: &HyperTopology,
    x: &[f64],
    y_out: &mut [f64],
    log_x: &mut [f64],
    pref: &mut [f64],
) -> Option<f64> {
    tensor_contract(topo, x, y_out, pref);
    let sum_y: f64 = y_out.iter().sum();
    if sum_y >= 1e-150 && sum_y.is_finite() {
        let inv_sum = 1.0 / sum_y;
        for v in y_out.iter_mut() {
            *v *= inv_sum;
        }
        return Some(sum_y.ln());
    }
    tensor_contract_log_space(topo, x, y_out, log_x)
}

/// H-eigenvector centrality (HEC, Benson 2019) on `k`-uniform hypergraphs (`k >= 2`)
/// via shifted Ng–Qi–Zhou (NQZ) power iteration with default tolerances
/// (`max_iter = 5000`, `tol = 1e-11`).
///
/// Solves `(T x^{k-1})_i = lambda * x_i^{k-1}` with `||x||_1 = 1`. Guaranteed to converge
/// to the unique positive Perron H-eigenvector on every connected uniform hypergraph.
/// Returns [`HyperError::NotUniform`] if the hypergraph is not `k`-uniform with `k >= 2`.
pub fn hec_centrality<N, E>(hg: &Hypergraph<N, E>) -> Result<EigenCentrality, HyperError> {
    hec_centrality_with(hg, DEFAULT_EIGEN_MAX_ITER, DEFAULT_EIGEN_TOL)
}

/// H-eigenvector centrality (HEC) with explicit `max_iter` and `tol`.
pub fn hec_centrality_with<N, E>(
    hg: &Hypergraph<N, E>,
    max_iter: usize,
    tol: f64,
) -> Result<EigenCentrality, HyperError> {
    validate_iter_tol(max_iter, tol)?;
    let Some(k) = hg.uniform_order() else {
        return Err(HyperError::NotUniform);
    };
    if k < 2 {
        return Err(HyperError::NotUniform);
    }

    let topo = hg.topology();
    let n = topo.node_count();
    let active: Vec<bool> = (0..n).map(|u| topo.node_degree(u) > 0).collect();
    let active_count = active.iter().filter(|&&a| a).count();
    if active_count == 0 {
        return Ok(EigenCentrality {
            scores: vec![1.0 / n as f64; n],
            eigenvalue: 0.0,
            iterations: 0,
            residual: 0.0,
        });
    }

    // Iterate with mean-1 scaling (`sum(u) = active_count`) so `u_i^{k-1} = O(1)` for any n, k.
    let mut u = vec![0.0; n];
    for i in 0..n {
        if active[i] {
            u[i] = 1.0;
        }
    }
    let mut y = vec![0.0; n];
    let mut next = vec![0.0; n];
    let mut pref = vec![0.0; k];
    let km1 = (k - 1) as i32;
    let inv_km1 = 1.0 / (k - 1) as f64;
    let gamma = 1.0;
    let active_f = active_count as f64;

    for iter in 0..max_iter {
        tensor_contract(topo, &u, &mut y, &mut pref);

        let mut sum_y = 0.0;
        let mut sum_up = 0.0;
        for i in 0..n {
            if active[i] {
                sum_y += y[i];
                sum_up += u[i].powi(km1);
            }
        }
        if sum_up == 0.0 || !sum_y.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        let lambda = sum_y / sum_up;

        // Scale-free normalized eigenvector residual + normalized equation residual.
        let mut raw_root_sum = 0.0;
        let mut eq_res_scaled = 0.0;
        for i in 0..n {
            if active[i] {
                let root = y[i].powf(inv_km1);
                next[i] = root;
                raw_root_sum += root;
                eq_res_scaled += (y[i] - lambda * u[i].powi(km1)).abs();
            } else {
                next[i] = 0.0;
            }
        }

        let rel_eq_res = if sum_y > 0.0 {
            eq_res_scaled / sum_y
        } else {
            eq_res_scaled
        };
        let mut vec_res = 0.0;
        if raw_root_sum > 0.0 {
            let inv_root = 1.0 / raw_root_sum;
            let inv_active = 1.0 / active_f;
            for i in 0..n {
                if active[i] {
                    vec_res += (next[i] * inv_root - u[i] * inv_active).abs();
                }
            }
        }

        if rel_eq_res <= tol && vec_res <= tol {
            let inv_active = 1.0 / active_f;
            let scores: Vec<f64> = u.iter().map(|&ui| ui * inv_active).collect();
            let eq_res_l1 = eq_res_scaled / active_f.powi(km1);
            return Ok(EigenCentrality {
                scores,
                eigenvalue: lambda,
                iterations: iter + 1,
                residual: eq_res_l1.max(vec_res),
            });
        }

        // Shifted NQZ update: u_{t+1} ∝ (T u_t^{k-1} + gamma * u_t^{[k-1]})^{1/(k-1)}.
        let mut norm = 0.0;
        for i in 0..n {
            if active[i] {
                let val = (y[i] + gamma * u[i].powi(km1)).powf(inv_km1);
                next[i] = val;
                norm += val;
            } else {
                next[i] = 0.0;
            }
        }
        if norm == 0.0 || !norm.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        let scale = active_f / norm;
        for v in &mut next {
            *v *= scale;
        }
        std::mem::swap(&mut u, &mut next);
    }

    Err(HyperError::NonConvergent)
}
