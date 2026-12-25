//! Z-eigenvector centrality (ZEC) via adaptive SS-HOPM with Anderson acceleration.

use super::*;

/// Z-eigenvector centrality (ZEC, Benson 2019) via adaptive shifted symmetric higher-order
/// power method (SS-HOPM, Kolda & Mayo 2011) with default tolerances (`max_iter = 5000`, `tol = 1e-11`).
///
/// Solves `T x^{k-1} = lambda * x` with `||x||_1 = 1` on `k`-uniform hypergraphs (`k >= 2`),
/// and generalizes cleanly to order-weighted contractions on non-uniform hypergraphs.
pub fn zec_centrality<N, E>(hg: &Hypergraph<N, E>) -> Result<EigenCentrality, HyperError> {
    zec_centrality_with(hg, DEFAULT_EIGEN_MAX_ITER, DEFAULT_EIGEN_TOL)
}

/// Z-eigenvector centrality (ZEC) with explicit `max_iter` and `tol`.
pub fn zec_centrality_with<N, E>(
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

    let max_k = hg.max_edge_size();
    if max_k < 2 {
        return Ok(EigenCentrality {
            scores: vec![1.0 / n as f64; n],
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

    if let Some(k) = hg.uniform_order() {
        zec_uniform_ss_hopm(topo, k, &active, active_count, max_iter, tol)
    } else {
        zec_general_l1(topo, max_k, &active, active_count, max_iter, tol)
    }
}

fn zec_uniform_ss_hopm(
    topo: &HyperTopology,
    k: usize,
    active: &[bool],
    active_count: usize,
    max_iter: usize,
    tol: f64,
) -> Result<EigenCentrality, HyperError> {
    let n = topo.node_count();
    let mut x = vec![0.0; n];
    let init = 1.0 / (active_count as f64).sqrt();
    for i in 0..n {
        if active[i] {
            x[i] = init;
        }
    }

    let mut y = vec![0.0; n];
    let mut x1 = vec![0.0; n];
    let mut y1 = vec![0.0; n];
    let mut cand = vec![0.0; n];
    let mut cand_y = vec![0.0; n];
    let mut u_buf = vec![0.0; n];
    let mut log_x = vec![0.0; n];
    let mut pref = vec![0.0; k];

    // Ring buffer for Anderson acceleration (depth M = 5): stores recent `(g_j, f_j)` where
    // `g_j = G(x_j)` and `f_j = g_j - x_j`. Solves a tiny `(m+1)x(m+1)` stack linear system.
    const M: usize = 5;
    let mut hist_g: Vec<Vec<f64>> = (0..M).map(|_| vec![0.0; n]).collect();
    let mut hist_f: Vec<Vec<f64>> = (0..M).map(|_| vec![0.0; n]).collect();
    let mut hist_len = 0usize;
    let mut hist_head = 0usize;

    #[allow(clippy::too_many_arguments)]
    let ss_hopm_step = |x_in: &[f64],
                        y_in: &[f64],
                        gx_in: f64,
                        log_fx_in: f64,
                        shift_mult: &mut f64,
                        x_out: &mut [f64],
                        y_out: &mut [f64],
                        u_buf: &mut [f64],
                        log_x: &mut [f64],
                        pref: &mut [f64]|
     -> Result<(f64, f64, f64), HyperError> {
        let y_l2 = y_in.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let base_scale = if gx_in > 0.0 { gx_in } else { y_l2 };
        if base_scale <= 0.0 || !base_scale.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        let log_tol = 1e-13 * log_fx_in.abs().max(1.0);
        let mut trial_mult = *shift_mult;
        let mut last_state = (f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY);
        for attempt in 0..16 {
            let trial_alpha = trial_mult * base_scale;
            let mut norm_sq = 0.0;
            for i in 0..n {
                let v = if active[i] {
                    y_in[i] + trial_alpha * x_in[i]
                } else {
                    0.0
                };
                x_out[i] = v;
                norm_sq += v * v;
            }
            let norm = norm_sq.sqrt();
            if norm == 0.0 || !norm.is_finite() {
                return Err(HyperError::NonConvergent);
            }
            let inv = 1.0 / norm;
            for v in x_out.iter_mut() {
                *v *= inv;
            }
            let Some(log_scale_cand) =
                tensor_contract_uniform_scaled(topo, k, x_out, y_out, u_buf, log_x, pref)
            else {
                return Err(HyperError::NonConvergent);
            };
            let gx_cand: f64 = x_out.iter().zip(y_out.iter()).map(|(&a, &b)| a * b).sum();
            let log_f_cand = if gx_cand > 0.0 {
                log_scale_cand + gx_cand.ln()
            } else {
                f64::NEG_INFINITY
            };
            last_state = (log_scale_cand, gx_cand, log_f_cand);
            if log_f_cand + log_tol >= log_fx_in {
                *shift_mult = if attempt == 0 {
                    (trial_mult * 0.85).max(1.0)
                } else {
                    trial_mult
                };
                return Ok(last_state);
            }
            trial_mult = (trial_mult * 2.0).max(k as f64);
        }
        *shift_mult = trial_mult;
        Ok(last_state)
    };

    // Initial scaled contraction: `T x^{k-1} = exp(log_scale) * y` with `||y||_1 = 1`.
    let Some(mut log_scale) =
        tensor_contract_uniform_scaled(topo, k, &x, &mut y, &mut u_buf, &mut log_x, &mut pref)
    else {
        return Err(HyperError::NonConvergent);
    };
    let mut gx: f64 = x.iter().zip(&y).map(|(&a, &b)| a * b).sum();
    let mut log_fx = if gx > 0.0 {
        log_scale + gx.ln()
    } else {
        f64::NEG_INFINITY
    };
    // Adaptive SS-HOPM (Kolda & Mayo 2011/2014) with monotone-safeguarded Anderson(5)
    // acceleration to resolve multi-timescale convergence on large/degenerate k-hypergraphs.
    let mut shift_mult = 1.0f64;

    for iter in 0..max_iter {
        let l1: f64 = x.iter().sum();
        if l1 <= 0.0 || !l1.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        let inv_l1 = 1.0 / l1;
        // Relative L1 eigenpair residual:
        // `||y / ||y||_1 - x_l1||_1 == ||T x_l1^{k-1} - lambda_l1 * x_l1||_1 / lambda_l1`.
        let rel_res_l1: f64 = y
            .iter()
            .zip(&x)
            .map(|(&yi, &xi)| (yi - xi * inv_l1).abs())
            .sum();
        if !rel_res_l1.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        if rel_res_l1 <= tol {
            let mut x_l1 = vec![0.0; n];
            for i in 0..n {
                x_l1[i] = x[i] * inv_l1;
            }
            let log_lambda_l1 = log_scale - (k - 1) as f64 * l1.ln();
            return Ok(EigenCentrality {
                scores: x_l1,
                eigenvalue: log_lambda_l1.exp(),
                iterations: iter + 1,
                residual: rel_res_l1,
            });
        }

        // Single adaptive SS-HOPM step: x -> x1 = G(x).
        let (log_scale1, gx1, log_fx1) = ss_hopm_step(
            &x,
            &y,
            gx,
            log_fx,
            &mut shift_mult,
            &mut x1,
            &mut y1,
            &mut u_buf,
            &mut log_x,
            &mut pref,
        )?;
        let y1_l2_sq: f64 = y1.iter().map(|&v| v * v).sum();
        let rel_res1_sq: f64 = x1
            .iter()
            .zip(&y1)
            .map(|(&xi, &yi)| {
                let d = yi - gx1 * xi;
                d * d
            })
            .sum::<f64>()
            / y1_l2_sq.max(f64::MIN_POSITIVE);

        // Record (g_t, f_t = g_t - x_t) into Anderson ring buffer.
        let slot = hist_head;
        hist_g[slot].copy_from_slice(&x1);
        for i in 0..n {
            hist_f[slot][i] = x1[i] - x[i];
        }
        hist_head = (hist_head + 1) % M;
        if hist_len < M {
            hist_len += 1;
        }

        // Attempt Anderson(m) extrapolation when >= 2 history steps are available.
        let mut used_accel = false;
        if hist_len >= 2
            && let Some(coeffs) = anderson_weights(&hist_f[..hist_len])
        {
            let mut norm_sq = 0.0;
            for i in 0..n {
                if active[i] {
                    let mut sum = 0.0;
                    for (j, &cj) in coeffs.iter().enumerate().take(hist_len) {
                        sum += cj * hist_g[j][i];
                    }
                    let val = sum.max(0.0);
                    cand[i] = val;
                    norm_sq += val * val;
                } else {
                    cand[i] = 0.0;
                }
            }
            let norm = norm_sq.sqrt();
            if norm > 0.0 && norm.is_finite() {
                let inv = 1.0 / norm;
                for v in &mut cand {
                    *v *= inv;
                }
                if let Some(log_scale_ext) = tensor_contract_uniform_scaled(
                    topo,
                    k,
                    &cand,
                    &mut cand_y,
                    &mut u_buf,
                    &mut log_x,
                    &mut pref,
                ) {
                    let gx_ext: f64 = cand.iter().zip(&cand_y).map(|(&a, &b)| a * b).sum();
                    let log_f_ext = if gx_ext > 0.0 {
                        log_scale_ext + gx_ext.ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    let y_ext_l2_sq: f64 = cand_y.iter().map(|&v| v * v).sum();
                    let rel_res_ext_sq: f64 = cand
                        .iter()
                        .zip(&cand_y)
                        .map(|(&xi, &yi)| {
                            let d = yi - gx_ext * xi;
                            d * d
                        })
                        .sum::<f64>()
                        / y_ext_l2_sq.max(f64::MIN_POSITIVE);
                    let log_tol = 1e-12 * log_fx1.abs().max(1.0);
                    // Accept Anderson point when it preserves monotone ascent (up to machine ULP)
                    // and improves either the objective `log f(x)` or the scale-free residual.
                    if log_f_ext + log_tol >= log_fx1
                        && (log_f_ext > log_fx1 || rel_res_ext_sq < rel_res1_sq)
                    {
                        x.copy_from_slice(&cand);
                        y.copy_from_slice(&cand_y);
                        log_scale = log_scale_ext;
                        gx = gx_ext;
                        log_fx = log_f_ext;
                        used_accel = true;
                    }
                }
            }
        }

        if !used_accel {
            x.copy_from_slice(&x1);
            y.copy_from_slice(&y1);
            log_scale = log_scale1;
            gx = gx1;
            log_fx = log_fx1;
        }
    }

    Err(HyperError::NonConvergent)
}

/// Solve `min ||sum_j c_j f_j||_2^2` subject to `sum_j c_j = 1` via regularized KKT system
/// (small stack-allocated `(m+1)x(m+1)` Gaussian elimination with partial pivoting).
fn anderson_weights(hist_f: &[Vec<f64>]) -> Option<[f64; 5]> {
    let m = hist_f.len();
    debug_assert!((2..=5).contains(&m));
    let dim = m + 1;
    let mut a = [[0.0f64; 6]; 6];
    let mut b = [0.0f64; 6];

    let mut max_diag = 0.0f64;
    for i in 0..m {
        for j in i..m {
            let dot: f64 = hist_f[i]
                .iter()
                .zip(&hist_f[j])
                .map(|(&u, &v)| u * v)
                .sum();
            a[i][j] = dot;
            a[j][i] = dot;
            if i == j && dot > max_diag {
                max_diag = dot;
            }
        }
        a[i][m] = 1.0;
        a[m][i] = 1.0;
    }
    if max_diag <= 1e-32 || !max_diag.is_finite() {
        return None;
    }
    // Scale-invariant Tikhonov regularization prevents singular Gram matrices.
    let reg = 1e-13 * max_diag;
    for (i, row) in a.iter_mut().enumerate().take(m) {
        row[i] += reg;
    }
    b[m] = 1.0;

    // Gaussian elimination with partial pivoting.
    for col in 0..dim {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().take(dim).skip(col + 1) {
            let v = r_vals[col].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best <= 1e-30 || !best.is_finite() {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in (col + 1)..dim {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..dim {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut sol = [0.0f64; 6];
    for row in (0..dim).rev() {
        let mut sum = b[row];
        for k in (row + 1)..dim {
            sum -= a[row][k] * sol[k];
        }
        let val = sum / a[row][row];
        if !val.is_finite() {
            return None;
        }
        sol[row] = val;
    }

    let mut out = [0.0f64; 5];
    out[..m].copy_from_slice(&sol[..m]);
    Some(out)
}

fn zec_general_l1(
    topo: &HyperTopology,
    max_k: usize,
    active: &[bool],
    active_count: usize,
    max_iter: usize,
    tol: f64,
) -> Result<EigenCentrality, HyperError> {
    let n = topo.node_count();
    let mut x = vec![0.0; n];
    let init = 1.0 / active_count as f64;
    for i in 0..n {
        if active[i] {
            x[i] = init;
        }
    }

    let mut y = vec![0.0; n];
    let mut next = vec![0.0; n];
    let mut log_x = vec![0.0; n];
    let mut pref = vec![0.0; max_k];
    let shift_factor = (max_k - 1) as f64;

    for iter in 0..max_iter {
        let Some(log_lambda) =
            tensor_contract_general_scaled(topo, &x, &mut y, &mut log_x, &mut pref)
        else {
            return Err(HyperError::NonConvergent);
        };
        let rel_res: f64 = y
            .iter()
            .zip(&x)
            .map(|(&yi, &xi)| (yi - xi).abs())
            .sum();
        if !rel_res.is_finite() {
            return Err(HyperError::NonConvergent);
        }
        if rel_res <= tol {
            return Ok(EigenCentrality {
                scores: x,
                eigenvalue: log_lambda.exp(),
                iterations: iter + 1,
                residual: rel_res,
            });
        }

        let mut norm = 0.0;
        for i in 0..n {
            let v = if active[i] {
                y[i] + shift_factor * x[i]
            } else {
                0.0
            };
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
