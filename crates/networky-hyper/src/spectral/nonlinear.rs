//! Tudisco–Higham nonlinear coupled node–edge centrality.

use super::*;

/// Tudisco & Higham (*Nature Communications*, 2021) coupled nonlinear node–edge centrality
/// with unit node and hyperedge weights.
pub fn nonlinear_centrality<N, E>(
    hg: &Hypergraph<N, E>,
    regime: NonlinearRegime,
    options: NonlinearOptions,
) -> Result<NonlinearCentrality, HyperError> {
    nonlinear_centrality_weighted(hg, None, None, regime, options)
}

/// Tudisco & Higham (2021) coupled nonlinear node–edge centrality with optional non-negative
/// node weights (`N_w`) and hyperedge weights (`W`).
pub fn nonlinear_centrality_weighted<N, E>(
    hg: &Hypergraph<N, E>,
    node_weights: Option<&[f64]>,
    edge_weights: Option<&[f64]>,
    regime: NonlinearRegime,
    options: NonlinearOptions,
) -> Result<NonlinearCentrality, HyperError> {
    validate_iter_tol(options.max_iter, options.tol)?;
    validate_regime(regime)?;
    validate_weights(hg, node_weights, edge_weights)?;

    let topo = hg.topology();
    let n = topo.node_count();
    let m = topo.edge_count();
    if n == 0 || m == 0 {
        return Ok(NonlinearCentrality {
            node_scores: vec![if n > 0 { 1.0 / n as f64 } else { 0.0 }; n],
            edge_scores: vec![if m > 0 { 1.0 / m as f64 } else { 0.0 }; m],
            iterations: 0,
            residual: 0.0,
        });
    }

    let (active_nodes, active_node_count) = active_node_mask(topo);
    if active_node_count == 0 {
        return Ok(NonlinearCentrality {
            node_scores: vec![1.0 / n as f64; n],
            edge_scores: vec![1.0 / m as f64; m],
            iterations: 0,
            residual: 0.0,
        });
    }

    let mut x = vec![0.0; n];
    let init_x = 1.0 / active_node_count as f64;
    for i in 0..n {
        if active_nodes[i] {
            x[i] = init_x;
        }
    }
    let mut y = vec![1.0 / m as f64; m];

    let mut x_new = vec![0.0; n];
    let mut y_new = vec![0.0; m];
    let mut x_verify = vec![0.0; n];
    let mut prev_err = f64::INFINITY;

    for iter in 0..options.max_iter {
        apply_node_step(
            topo,
            &y,
            edge_weights,
            &active_nodes,
            regime,
            &mut x_new,
        )?;
        let res_x = l1_diff(&x, &x_new);

        apply_edge_step(topo, &x_new, node_weights, regime, &mut y_new)?;
        let res_y = l1_diff(&y, &y_new);

        let err = res_x.max(res_y);
        if !err.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        if err <= options.tol {
            // Verify simultaneous fixed-point accuracy at the exact returned (x_new, y_new).
            apply_node_step(
                topo,
                &y_new,
                edge_weights,
                &active_nodes,
                regime,
                &mut x_verify,
            )?;
            let true_res = l1_diff(&x_new, &x_verify);
            if true_res <= options.tol {
                return Ok(NonlinearCentrality {
                    node_scores: x_new,
                    edge_scores: y_new,
                    iterations: iter + 1,
                    residual: true_res,
                });
            }
        }

        // Geometric damping breaks 2-cycles on boundary regimes (e.g. LogExp at alpha = k - 1)
        // while keeping strictly positive iterates and identical fixed points.
        if iter >= 8 && err >= 0.999 * prev_err {
            geometric_damp(&mut x, &x_new, &active_nodes);
            geometric_damp_all(&mut y, &y_new);
        } else {
            x.copy_from_slice(&x_new);
            y.copy_from_slice(&y_new);
        }
        prev_err = err;
    }

    Err(HyperError::NonConvergent)
}

/// Tudisco & Higham (2021) coupled nonlinear centrality with arbitrary user-supplied
/// scalar maps `x ∝ g(B W f(y))` and `y ∝ psi(B^T N_w phi(x))`.
#[allow(clippy::too_many_arguments)]
pub fn nonlinear_centrality_custom<N, E>(
    hg: &Hypergraph<N, E>,
    node_weights: Option<&[f64]>,
    edge_weights: Option<&[f64]>,
    f: impl Fn(f64) -> f64,
    g: impl Fn(f64) -> f64,
    phi: impl Fn(f64) -> f64,
    psi: impl Fn(f64) -> f64,
    options: NonlinearOptions,
) -> Result<NonlinearCentrality, HyperError> {
    validate_iter_tol(options.max_iter, options.tol)?;
    validate_weights(hg, node_weights, edge_weights)?;

    let topo = hg.topology();
    let n = topo.node_count();
    let m = topo.edge_count();
    if n == 0 || m == 0 {
        return Ok(NonlinearCentrality {
            node_scores: vec![if n > 0 { 1.0 / n as f64 } else { 0.0 }; n],
            edge_scores: vec![if m > 0 { 1.0 / m as f64 } else { 0.0 }; m],
            iterations: 0,
            residual: 0.0,
        });
    }

    let (active_nodes, active_node_count) = active_node_mask(topo);
    if active_node_count == 0 {
        return Ok(NonlinearCentrality {
            node_scores: vec![1.0 / n as f64; n],
            edge_scores: vec![1.0 / m as f64; m],
            iterations: 0,
            residual: 0.0,
        });
    }

    let mut x = vec![0.0; n];
    let init_x = 1.0 / active_node_count as f64;
    for i in 0..n {
        if active_nodes[i] {
            x[i] = init_x;
        }
    }
    let mut y = vec![1.0 / m as f64; m];

    let mut x_new = vec![0.0; n];
    let mut y_new = vec![0.0; m];
    let mut x_verify = vec![0.0; n];
    let mut fy = vec![0.0; m];
    let mut phix = vec![0.0; n];
    let mut prev_err = f64::INFINITY;

    let step_x = |y_in: &[f64], fy_buf: &mut [f64], out: &mut [f64]| -> Result<(), HyperError> {
        for e in 0..m {
            let w = edge_weights.map_or(1.0, |ws| ws[e]);
            fy_buf[e] = if w > 0.0 { w * f(y_in[e]) } else { 0.0 };
        }
        let mut norm = 0.0;
        for u in 0..n {
            if !active_nodes[u] {
                out[u] = 0.0;
                continue;
            }
            let mut s = 0.0;
            for &e in topo.incident_edges(u) {
                s += fy_buf[e as usize];
            }
            let val = g(s);
            if !val.is_finite() || val < 0.0 {
                return Err(HyperError::NonConvergent);
            }
            out[u] = val;
            norm += val;
        }
        if norm <= 0.0 || !norm.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        let inv = 1.0 / norm;
        for v in out.iter_mut() {
            *v *= inv;
        }
        Ok(())
    };

    let step_y = |x_in: &[f64], phix_buf: &mut [f64], out: &mut [f64]| -> Result<(), HyperError> {
        for u in 0..n {
            let w = node_weights.map_or(1.0, |ws| ws[u]);
            phix_buf[u] = if active_nodes[u] && w > 0.0 {
                w * phi(x_in[u])
            } else {
                0.0
            };
        }
        let mut norm = 0.0;
        for (e, slot) in out.iter_mut().enumerate().take(m) {
            let mut s = 0.0;
            for &u in topo.edge_members(e) {
                s += phix_buf[u as usize];
            }
            let val = psi(s);
            if !val.is_finite() || val < 0.0 {
                return Err(HyperError::NonConvergent);
            }
            *slot = val;
            norm += val;
        }
        if norm <= 0.0 || !norm.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        let inv = 1.0 / norm;
        for v in out.iter_mut() {
            *v *= inv;
        }
        Ok(())
    };

    for iter in 0..options.max_iter {
        step_x(&y, &mut fy, &mut x_new)?;
        let res_x = l1_diff(&x, &x_new);
        step_y(&x_new, &mut phix, &mut y_new)?;
        let res_y = l1_diff(&y, &y_new);
        let err = res_x.max(res_y);
        if !err.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        if err <= options.tol {
            step_x(&y_new, &mut fy, &mut x_verify)?;
            let true_res = l1_diff(&x_new, &x_verify);
            if true_res <= options.tol {
                return Ok(NonlinearCentrality {
                    node_scores: x_new,
                    edge_scores: y_new,
                    iterations: iter + 1,
                    residual: true_res,
                });
            }
        }
        if iter >= 8 && err >= 0.999 * prev_err {
            geometric_damp(&mut x, &x_new, &active_nodes);
            geometric_damp_all(&mut y, &y_new);
        } else {
            x.copy_from_slice(&x_new);
            y.copy_from_slice(&y_new);
        }
        prev_err = err;
    }

    Err(HyperError::NonConvergent)
}

fn validate_regime(regime: NonlinearRegime) -> Result<(), HyperError> {
    match regime {
        NonlinearRegime::Linear => Ok(()),
        NonlinearRegime::LogExp { alpha } => {
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(HyperError::InvalidParameter {
                    field: "alpha",
                    reason: "must be finite and positive",
                });
            }
            Ok(())
        }
        NonlinearRegime::Max { p } => {
            if !p.is_finite() || p <= 0.0 {
                return Err(HyperError::InvalidParameter {
                    field: "p",
                    reason: "must be finite and positive",
                });
            }
            Ok(())
        }
        NonlinearRegime::Power { p, q, r, s } => {
            if !p.is_finite() || !q.is_finite() || !r.is_finite() || !s.is_finite() {
                return Err(HyperError::InvalidParameter {
                    field: "exponents",
                    reason: "must all be finite",
                });
            }
            Ok(())
        }
    }
}

pub(super) fn validate_weights<N, E>(
    hg: &Hypergraph<N, E>,
    node_weights: Option<&[f64]>,
    edge_weights: Option<&[f64]>,
) -> Result<(), HyperError> {
    if let Some(nw) = node_weights {
        if nw.len() != hg.node_count() {
            return Err(HyperError::InvalidParameter {
                field: "node_weights",
                reason: "length must match node_count",
            });
        }
        if nw.iter().any(|&w| !w.is_finite() || w < 0.0) {
            return Err(HyperError::InvalidParameter {
                field: "node_weights",
                reason: "must be finite and non-negative",
            });
        }
    }
    if let Some(ew) = edge_weights {
        if ew.len() != hg.edge_count() {
            return Err(HyperError::InvalidParameter {
                field: "edge_weights",
                reason: "length must match edge_count",
            });
        }
        if ew.iter().any(|&w| !w.is_finite() || w < 0.0) {
            return Err(HyperError::InvalidParameter {
                field: "edge_weights",
                reason: "must be finite and non-negative",
            });
        }
    }
    Ok(())
}

fn active_node_mask(topo: &HyperTopology) -> (Vec<bool>, usize) {
    let n = topo.node_count();
    let mut mask = vec![false; n];
    let mut count = 0;
    for (u, slot) in mask.iter_mut().enumerate() {
        if topo.node_degree(u) > 0 {
            *slot = true;
            count += 1;
        }
    }
    (mask, count)
}

fn apply_node_step(
    topo: &HyperTopology,
    y: &[f64],
    edge_weights: Option<&[f64]>,
    active_nodes: &[bool],
    regime: NonlinearRegime,
    out: &mut [f64],
) -> Result<(), HyperError> {
    let n = topo.node_count();
    let mut norm = 0.0;

    match regime {
        NonlinearRegime::Linear | NonlinearRegime::Max { .. } => {
            for u in 0..n {
                if !active_nodes[u] {
                    out[u] = 0.0;
                    continue;
                }
                let mut sum = 0.0;
                for &e in topo.incident_edges(u) {
                    let ei = e as usize;
                    let w = edge_weights.map_or(1.0, |ws| ws[ei]);
                    sum += w * y[ei];
                }
                out[u] = sum;
                norm += sum;
            }
        }
        NonlinearRegime::LogExp { alpha } => {
            let exp_g = 1.0 / (alpha + 1.0);
            for u in 0..n {
                if !active_nodes[u] {
                    out[u] = 0.0;
                    continue;
                }
                let mut sum = 0.0;
                for &e in topo.incident_edges(u) {
                    let ei = e as usize;
                    let w = edge_weights.map_or(1.0, |ws| ws[ei]);
                    sum += w * y[ei];
                }
                let val = sum.powf(exp_g);
                out[u] = val;
                norm += val;
            }
        }
        NonlinearRegime::Power { p, q, .. } => {
            for u in 0..n {
                if !active_nodes[u] {
                    out[u] = 0.0;
                    continue;
                }
                let mut sum = 0.0;
                for &e in topo.incident_edges(u) {
                    let ei = e as usize;
                    let w = edge_weights.map_or(1.0, |ws| ws[ei]);
                    if w > 0.0 && y[ei] > 0.0 {
                        sum += w * y[ei].powf(p);
                    }
                }
                let val = if sum > 0.0 { sum.powf(q) } else { 0.0 };
                out[u] = val;
                norm += val;
            }
        }
    }

    if norm <= 0.0 || !norm.is_finite() {
        return Err(HyperError::NonConvergent);
    }
    let inv = 1.0 / norm;
    for v in out.iter_mut() {
        *v *= inv;
    }
    Ok(())
}

fn apply_edge_step(
    topo: &HyperTopology,
    x: &[f64],
    node_weights: Option<&[f64]>,
    regime: NonlinearRegime,
    out: &mut [f64],
) -> Result<(), HyperError> {
    let m = topo.edge_count();
    let mut norm = 0.0;

    match regime {
        NonlinearRegime::Linear => {
            for (e, slot) in out.iter_mut().enumerate().take(m) {
                let mut sum = 0.0;
                for &u in topo.edge_members(e) {
                    let ui = u as usize;
                    let w = node_weights.map_or(1.0, |ws| ws[ui]);
                    sum += w * x[ui];
                }
                *slot = sum;
                norm += sum;
            }
        }
        NonlinearRegime::LogExp { .. } => {
            // Compute log-scores first and shift by max before exponentiating to avoid
            // underflow/overflow even for large hyperedges.
            let mut max_log = f64::NEG_INFINITY;
            for (e, slot) in out.iter_mut().enumerate().take(m) {
                let mut log_sum = 0.0;
                let mut valid = true;
                for &u in topo.edge_members(e) {
                    let ui = u as usize;
                    let w = node_weights.map_or(1.0, |ws| ws[ui]);
                    if w == 0.0 {
                        continue;
                    }
                    if x[ui] <= 0.0 {
                        valid = false;
                        break;
                    }
                    log_sum += w * x[ui].ln();
                }
                if valid {
                    *slot = log_sum;
                    if log_sum > max_log {
                        max_log = log_sum;
                    }
                } else {
                    *slot = f64::NEG_INFINITY;
                }
            }
            if !max_log.is_finite() {
                return Err(HyperError::NonConvergent);
            }
            for slot in out.iter_mut().take(m) {
                if slot.is_finite() {
                    let val = (*slot - max_log).exp();
                    *slot = val;
                    norm += val;
                } else {
                    *slot = 0.0;
                }
            }
        }
        NonlinearRegime::Max { p } => {
            let inv_p = 1.0 / p;
            for (e, slot) in out.iter_mut().enumerate().take(m) {
                let members = topo.edge_members(e);
                let mut max_x = 0.0f64;
                for &u in members {
                    let ui = u as usize;
                    if node_weights.is_none_or(|ws| ws[ui] > 0.0) && x[ui] > max_x {
                        max_x = x[ui];
                    }
                }
                if max_x <= 0.0 {
                    *slot = 0.0;
                    continue;
                }
                let mut sum = 0.0;
                for &u in members {
                    let ui = u as usize;
                    let w = node_weights.map_or(1.0, |ws| ws[ui]);
                    if w > 0.0 && x[ui] > 0.0 {
                        sum += w * (x[ui] / max_x).powf(p);
                    }
                }
                let val = max_x * sum.powf(inv_p);
                *slot = val;
                norm += val;
            }
        }
        NonlinearRegime::Power { r, s, .. } => {
            for (e, slot) in out.iter_mut().enumerate().take(m) {
                let mut sum = 0.0;
                for &u in topo.edge_members(e) {
                    let ui = u as usize;
                    let w = node_weights.map_or(1.0, |ws| ws[ui]);
                    if w > 0.0 && x[ui] > 0.0 {
                        sum += w * x[ui].powf(r);
                    }
                }
                let val = if sum > 0.0 { sum.powf(s) } else { 0.0 };
                *slot = val;
                norm += val;
            }
        }
    }

    if norm <= 0.0 || !norm.is_finite() {
        return Err(HyperError::NonConvergent);
    }
    let inv = 1.0 / norm;
    for v in out.iter_mut() {
        *v *= inv;
    }
    Ok(())
}

#[inline]
fn l1_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).sum()
}

fn geometric_damp(cur: &mut [f64], next: &[f64], active: &[bool]) {
    let mut norm = 0.0;
    for i in 0..cur.len() {
        if active[i] {
            let v = (cur[i] * next[i]).sqrt();
            cur[i] = v;
            norm += v;
        } else {
            cur[i] = 0.0;
        }
    }
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for v in cur.iter_mut() {
            *v *= inv;
        }
    } else {
        cur.copy_from_slice(next);
    }
}

fn geometric_damp_all(cur: &mut [f64], next: &[f64]) {
    let mut norm = 0.0;
    for i in 0..cur.len() {
        let v = (cur[i] * next[i]).sqrt();
        cur[i] = v;
        norm += v;
    }
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for v in cur.iter_mut() {
            *v *= inv;
        }
    } else {
        cur.copy_from_slice(next);
    }
}
