//! Trophic levels, differences, and incoherence (Levine 1980 / Johnson et al. 2014).

use super::*;

// ============================================================================
// 3. Trophic Structure (Levine 1980 / Johnson et al. 2014 — NetworkX 3.5)
// ============================================================================

/// Compute unweighted trophic levels matching NetworkX 3.5 `nx.trophic_levels`
/// (Levine 1980): basal nodes (`in_degree == 0`) have level `1.0`, and every
/// other node satisfies `s_i = 1 + (1 / k_in(i)) * sum_{j -> i} s_j`.
///
/// Decomposes by strongly connected components so DAGs solve in exact `O(n + m)`
/// time with zero matrix allocation, small cyclic SCCs (`<= 256` nodes) solve
/// via pivoted LU + iterative refinement, and large cyclic SCCs solve via
/// reverse-Tarjan Gauss–Seidel, right-preconditioned restarted GMRES(40), and
/// dense LU fallback (`k <= 2048`), always verified against the true residual.
pub fn trophic_levels<N, E>(g: &DiNetwork<N, E>) -> Result<Vec<f64>, TrophicError> {
    trophic_levels_impl(g, None)
}

/// Compute weighted trophic levels matching NetworkX 3.5
/// `nx.trophic_levels(G, weight=...)`. All edge weights must be finite and strictly positive.
pub fn trophic_levels_by<N, E>(
    g: &DiNetwork<N, E>,
    weight: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, TrophicError> {
    let mut weights = Vec::with_capacity(g.edge_count());
    for (id, data) in g.edges().iter().enumerate() {
        let w = weight(data);
        if !w.is_finite() || w <= 0.0 {
            return Err(TrophicError::InvalidWeight(id as u32));
        }
        weights.push(w);
    }
    trophic_levels_impl(g, Some(&weights))
}

/// Compute per-edge unweighted trophic differences `s_v - s_u` in canonical
/// [`DiNetwork::endpoints`] order, matching NetworkX 3.5 `nx.trophic_differences`.
pub fn trophic_differences<N, E>(g: &DiNetwork<N, E>) -> Result<Vec<f64>, TrophicError> {
    let levels = trophic_levels(g)?;
    Ok(g.endpoints()
        .iter()
        .map(|&(u, v)| levels[v as usize] - levels[u as usize])
        .collect())
}

/// Compute per-edge weighted trophic differences `s_v - s_u` in canonical
/// [`DiNetwork::endpoints`] order, matching NetworkX 3.5
/// `nx.trophic_differences(G, weight=...)`.
pub fn trophic_differences_by<N, E>(
    g: &DiNetwork<N, E>,
    weight: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, TrophicError> {
    let levels = trophic_levels_by(g, weight)?;
    Ok(g.endpoints()
        .iter()
        .map(|&(u, v)| levels[v as usize] - levels[u as usize])
        .collect())
}

/// Compute the unweighted trophic incoherence parameter `q` (population standard
/// deviation of edge trophic differences), matching NetworkX 3.5
/// `nx.trophic_incoherence_parameter`.
///
/// Simple [`DiNetwork`] graphs never contain self-loops, so `cannibalism` is
/// accepted for API parity with NetworkX. Returns [`TrophicError::NoEdges`] if
/// the graph has no edges.
pub fn trophic_incoherence_parameter<N, E>(
    g: &DiNetwork<N, E>,
    _cannibalism: bool,
) -> Result<f64, TrophicError> {
    let diffs = trophic_differences(g)?;
    trophic_std(&diffs)
}

/// Compute the weighted trophic incoherence parameter `q`, matching NetworkX 3.5
/// `nx.trophic_incoherence_parameter(G, weight=..., cannibalism=...)`.
pub fn trophic_incoherence_parameter_by<N, E>(
    g: &DiNetwork<N, E>,
    weight: impl Fn(&E) -> f64,
    _cannibalism: bool,
) -> Result<f64, TrophicError> {
    let diffs = trophic_differences_by(g, weight)?;
    trophic_std(&diffs)
}

fn trophic_std(diffs: &[f64]) -> Result<f64, TrophicError> {
    if diffs.is_empty() {
        return Err(TrophicError::NoEdges);
    }
    let m = diffs.len() as f64;
    let mean = diffs.iter().sum::<f64>() / m;
    let var = diffs
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / m;
    if !var.is_finite() {
        return Err(TrophicError::Overflow);
    }
    Ok(var.sqrt())
}

fn trophic_levels_impl<N, E>(
    g: &DiNetwork<N, E>,
    weights: Option<&[f64]>,
) -> Result<Vec<f64>, TrophicError> {
    let n = g.node_count();
    if n == 0 {
        return Err(TrophicError::EmptyGraph);
    }
    let topo = g.topology();

    // 1. Identify basal nodes (in_degree == 0) and verify reachability from basal nodes.
    let mut visited = vec![false; n];
    let mut queue = Vec::with_capacity(n);
    for (u, vis) in visited.iter_mut().enumerate() {
        if topo.in_degree(u) == 0 {
            *vis = true;
            queue.push(u as u32);
        }
    }
    if queue.is_empty() {
        return Err(TrophicError::NoBasalNodes);
    }
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        for link in topo.out_neighbors(u) {
            let v = link.node as usize;
            if !visited[v] {
                visited[v] = true;
                queue.push(link.node);
            }
        }
    }
    if queue.len() != n {
        return Err(TrophicError::UnreachableFromBasal);
    }

    // 2. Precompute total incoming strength for each node.
    let mut in_strength = vec![0.0f64; n];
    if let Some(ws) = weights {
        for (u, slot) in in_strength.iter_mut().enumerate() {
            let mut s = 0.0;
            for link in topo.in_neighbors(u) {
                s += ws[link.edge as usize];
            }
            if !s.is_finite() {
                return Err(TrophicError::Overflow);
            }
            *slot = s;
        }
    } else {
        for (u, slot) in in_strength.iter_mut().enumerate() {
            *slot = topo.in_degree(u) as f64;
        }
    }

    // 3. Solve SCC by SCC in forward topological order of the condensation DAG
    //    (reverse of Tarjan's raw emission order).
    let mut raw_sccs = tarjan_raw_sccs(g);
    let mut levels = vec![0.0f64; n];
    let mut loc = vec![u32::MAX; n];

    for comp in raw_sccs.iter_mut().rev() {
        if comp.len() == 1 {
            let u = comp[0] as usize;
            let s_in = in_strength[u];
            if s_in == 0.0 {
                levels[u] = 1.0;
            } else {
                let mut sum = 0.0;
                if let Some(ws) = weights {
                    for link in topo.in_neighbors(u) {
                        sum += ws[link.edge as usize] * levels[link.node as usize];
                    }
                } else {
                    for link in topo.in_neighbors(u) {
                        sum += levels[link.node as usize];
                    }
                }
                let val = 1.0 + sum / s_in;
                if !val.is_finite() {
                    return Err(TrophicError::Overflow);
                }
                levels[u] = val;
            }
        } else {
            // Reverse Tarjan stack-pop order to approximate DFS discovery (flow) order.
            comp.reverse();
            let k = comp.len();
            for (idx, &node) in comp.iter().enumerate() {
                loc[node as usize] = idx as u32;
            }

            // Build RHS b[idx] = 1 + (1 / in_strength[u]) * sum_{j not in C, j -> u} w_ju * s_j
            let mut rhs = vec![0.0f64; k];
            for (idx, &node) in comp.iter().enumerate() {
                let u = node as usize;
                let inv_in = 1.0 / in_strength[u];
                let mut ext_sum = 0.0;
                if let Some(ws) = weights {
                    for link in topo.in_neighbors(u) {
                        let src = link.node as usize;
                        if loc[src] == u32::MAX {
                            ext_sum += ws[link.edge as usize] * levels[src];
                        }
                    }
                } else {
                    for link in topo.in_neighbors(u) {
                        let src = link.node as usize;
                        if loc[src] == u32::MAX {
                            ext_sum += levels[src];
                        }
                    }
                }
                let b_val = 1.0 + ext_sum * inv_in;
                if !b_val.is_finite() {
                    return Err(TrophicError::Overflow);
                }
                rhs[idx] = b_val;
            }

            let ctx = TrophicSccCtx {
                topo,
                comp,
                loc: &loc,
                in_strength: &in_strength,
                weights,
            };
            let sol = if k <= 256 {
                solve_trophic_scc_dense(&ctx, &rhs)?
            } else {
                solve_trophic_scc_sparse(&ctx, &rhs)?
            };

            for (idx, &node) in comp.iter().enumerate() {
                let val = sol[idx];
                if !val.is_finite() {
                    return Err(TrophicError::Overflow);
                }
                levels[node as usize] = val;
                loc[node as usize] = u32::MAX;
            }
        }
    }

    Ok(levels)
}

struct TrophicSccCtx<'a> {
    topo: &'a DiTopology,
    comp: &'a [u32],
    loc: &'a [u32],
    in_strength: &'a [f64],
    weights: Option<&'a [f64]>,
}

/// Dense Gaussian elimination with partial pivoting + one iterative refinement
/// step for a strongly connected trophic component.
fn solve_trophic_scc_dense(ctx: &TrophicSccCtx<'_>, rhs: &[f64]) -> Result<Vec<f64>, TrophicError> {
    let k = ctx.comp.len();
    let mut lu = vec![0.0f64; k * k];
    for (row_idx, &node) in ctx.comp.iter().enumerate() {
        let u = node as usize;
        let inv_in = 1.0 / ctx.in_strength[u];
        lu[row_idx * k + row_idx] = 1.0;
        if let Some(ws) = ctx.weights {
            for link in ctx.topo.in_neighbors(u) {
                let col = ctx.loc[link.node as usize];
                if col != u32::MAX {
                    lu[row_idx * k + col as usize] -= ws[link.edge as usize] * inv_in;
                }
            }
        } else {
            for link in ctx.topo.in_neighbors(u) {
                let col = ctx.loc[link.node as usize];
                if col != u32::MAX {
                    lu[row_idx * k + col as usize] -= inv_in;
                }
            }
        }
    }

    // LU factorization with partial pivoting
    let mut piv: Vec<usize> = (0..k).collect();
    for col in 0..k {
        let mut max_row = col;
        let mut max_val = lu[col * k + col].abs();
        for r in (col + 1)..k {
            let v = lu[r * k + col].abs();
            if v > max_val {
                max_val = v;
                max_row = r;
            }
        }
        if max_val <= 1e-15 || !max_val.is_finite() {
            return Err(TrophicError::SingularSystem);
        }
        if max_row != col {
            piv.swap(col, max_row);
            for j in 0..k {
                lu.swap(col * k + j, max_row * k + j);
            }
        }
        let diag = lu[col * k + col];
        for r in (col + 1)..k {
            let factor = lu[r * k + col] / diag;
            lu[r * k + col] = factor;
            for j in (col + 1)..k {
                lu[r * k + j] -= factor * lu[col * k + j];
            }
        }
    }

    let lu_solve = |b: &[f64]| -> Vec<f64> {
        let mut x = vec![0.0f64; k];
        for i in 0..k {
            x[i] = b[piv[i]];
        }
        for i in 1..k {
            let mut sum = x[i];
            let row_off = i * k;
            for j in 0..i {
                sum -= lu[row_off + j] * x[j];
            }
            x[i] = sum;
        }
        for i in (0..k).rev() {
            let mut sum = x[i];
            let row_off = i * k;
            for j in (i + 1)..k {
                sum -= lu[row_off + j] * x[j];
            }
            x[i] = sum / lu[row_off + i];
        }
        x
    };

    let mut x = lu_solve(rhs);

    // One step of iterative refinement using exact CSR matvec (I - P_C) x.
    let mut res = vec![0.0f64; k];
    trophic_scc_matvec(ctx, &x, &mut res);
    for i in 0..k {
        res[i] = rhs[i] - res[i];
    }
    let dx = lu_solve(&res);
    for i in 0..k {
        x[i] += dx[i];
    }
    Ok(x)
}

#[inline]
fn trophic_scc_matvec(ctx: &TrophicSccCtx<'_>, x: &[f64], out: &mut [f64]) {
    if let Some(ws) = ctx.weights {
        for (i, &node) in ctx.comp.iter().enumerate() {
            let u = node as usize;
            let mut sum = 0.0;
            for link in ctx.topo.in_neighbors(u) {
                let col = ctx.loc[link.node as usize];
                if col != u32::MAX {
                    sum += ws[link.edge as usize] * x[col as usize];
                }
            }
            out[i] = x[i] - sum / ctx.in_strength[u];
        }
    } else {
        for (i, &node) in ctx.comp.iter().enumerate() {
            let u = node as usize;
            let mut sum = 0.0;
            for link in ctx.topo.in_neighbors(u) {
                let col = ctx.loc[link.node as usize];
                if col != u32::MAX {
                    sum += x[col as usize];
                }
            }
            out[i] = x[i] - sum / ctx.in_strength[u];
        }
    }
}

#[inline]
fn trophic_scc_true_residual_inf(
    ctx: &TrophicSccCtx<'_>,
    rhs: &[f64],
    x: &[f64],
    ax: &mut [f64],
) -> (f64, f64) {
    let mut x_inf = 0.0f64;
    for &xi in x {
        if !xi.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        let a = xi.abs();
        if a > x_inf {
            x_inf = a;
        }
    }
    trophic_scc_matvec(ctx, x, ax);
    let mut res_inf = 0.0f64;
    for i in 0..x.len() {
        let r = (rhs[i] - ax[i]).abs();
        if !r.is_finite() {
            return (f64::INFINITY, x_inf);
        }
        if r > res_inf {
            res_inf = r;
        }
    }
    (res_inf, x_inf)
}

#[inline]
fn trophic_scc_residual_tight(res_inf: f64, b_inf: f64, x_inf: f64) -> bool {
    res_inf.is_finite()
        && x_inf.is_finite()
        && res_inf <= 1e-13 * (1.0 + b_inf) + 64.0 * f64::EPSILON * x_inf
}

#[inline]
fn trophic_scc_residual_acceptable(res_inf: f64, b_inf: f64, x_inf: f64, tol: f64) -> bool {
    res_inf.is_finite() && x_inf.is_finite() && res_inf <= tol * (1.0 + b_inf + x_inf)
}

/// Apply the forward lower-triangular Gauss–Seidel preconditioner `(I - L)^{-1}`
/// in flow (`comp`) order: solves `(I - L) z = v` where `L` holds intra-SCC
/// edges `j -> i` with `loc[j] < i`.
fn trophic_scc_precond_apply(ctx: &TrophicSccCtx<'_>, v: &[f64], z: &mut [f64]) -> bool {
    if let Some(ws) = ctx.weights {
        for (i, &node) in ctx.comp.iter().enumerate() {
            let u = node as usize;
            let mut sum = 0.0;
            for link in ctx.topo.in_neighbors(u) {
                let col = ctx.loc[link.node as usize];
                if col != u32::MAX && (col as usize) < i {
                    sum += ws[link.edge as usize] * z[col as usize];
                }
            }
            let val = v[i] + sum / ctx.in_strength[u];
            if !val.is_finite() {
                return false;
            }
            z[i] = val;
        }
    } else {
        for (i, &node) in ctx.comp.iter().enumerate() {
            let u = node as usize;
            let mut sum = 0.0;
            for link in ctx.topo.in_neighbors(u) {
                let col = ctx.loc[link.node as usize];
                if col != u32::MAX && (col as usize) < i {
                    sum += z[col as usize];
                }
            }
            let val = v[i] + sum / ctx.in_strength[u];
            if !val.is_finite() {
                return false;
            }
            z[i] = val;
        }
    }
    true
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn axpy_slice(dst: &mut [f64], alpha: f64, src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += alpha * s;
    }
}

/// Sparse reverse-Tarjan Gauss–Seidel with right-preconditioned restarted GMRES(40)
/// and dense LU fallback (`k <= 2048`) for large cyclic trophic SCCs (`k > 256`).
///
/// Every `Ok` return is verified against the true residual `||b - (I - P_C) x||_inf`.
fn solve_trophic_scc_sparse(ctx: &TrophicSccCtx<'_>, rhs: &[f64]) -> Result<Vec<f64>, TrophicError> {
    let k = ctx.comp.len();
    let b_inf = rhs.iter().fold(0.0f64, |acc, &val| acc.max(val.abs()));
    let mut x = rhs.to_vec();
    let mut ax = vec![0.0f64; k];

    // 1. Fast path: monotone Gauss-Seidel sweeps in reverse Tarjan (flow) order.
    const GS_MAX_ITER: usize = 400;
    for _ in 0..GS_MAX_ITER {
        let mut max_diff = 0.0f64;
        let mut max_val = 0.0f64;
        if let Some(ws) = ctx.weights {
            for (i, &node) in ctx.comp.iter().enumerate() {
                let u = node as usize;
                let mut sum = 0.0;
                for link in ctx.topo.in_neighbors(u) {
                    let col = ctx.loc[link.node as usize];
                    if col != u32::MAX {
                        sum += ws[link.edge as usize] * x[col as usize];
                    }
                }
                let next = rhs[i] + sum / ctx.in_strength[u];
                let diff = (next - x[i]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                if next.abs() > max_val {
                    max_val = next.abs();
                }
                x[i] = next;
            }
        } else {
            for (i, &node) in ctx.comp.iter().enumerate() {
                let u = node as usize;
                let mut sum = 0.0;
                for link in ctx.topo.in_neighbors(u) {
                    let col = ctx.loc[link.node as usize];
                    if col != u32::MAX {
                        sum += x[col as usize];
                    }
                }
                let next = rhs[i] + sum / ctx.in_strength[u];
                let diff = (next - x[i]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                if next.abs() > max_val {
                    max_val = next.abs();
                }
                x[i] = next;
            }
        }
        if !max_diff.is_finite() {
            return Err(TrophicError::Overflow);
        }
        if max_diff <= 1e-14 * (1.0 + max_val) {
            let (res_inf, x_inf) = trophic_scc_true_residual_inf(ctx, rhs, &x, &mut ax);
            if trophic_scc_residual_tight(res_inf, b_inf, x_inf) {
                return Ok(x);
            }
            break;
        }
    }

    let (mut best_res_inf, mut best_x_inf) = trophic_scc_true_residual_inf(ctx, rhs, &x, &mut ax);
    if trophic_scc_residual_tight(best_res_inf, b_inf, best_x_inf) {
        return Ok(x);
    }

    // 2. Robust Krylov solver: right-preconditioned restarted GMRES(m) with
    //    M = I - L (flow-order lower-triangular forward substitution) and
    //    two-pass Modified Gram-Schmidt reorthogonalization.
    const GMRES_M: usize = 40;
    const GMRES_MAX_RESTARTS: usize = 25;
    let m = GMRES_M.min(k);

    let mut v_basis = vec![0.0f64; (m + 1) * k];
    let mut h_mat = vec![0.0f64; (m + 1) * m];
    let mut cs = vec![0.0f64; m];
    let mut sn = vec![0.0f64; m];
    let mut g_vec = vec![0.0f64; m + 1];
    let mut z_vec = vec![0.0f64; k];
    let mut w_vec = vec![0.0f64; k];
    let mut u_vec = vec![0.0f64; k];
    let mut x_cand = vec![0.0f64; k];

    'gmres: for _restart in 0..GMRES_MAX_RESTARTS {
        let mut beta_sq = 0.0f64;
        for i in 0..k {
            let ri = rhs[i] - ax[i];
            v_basis[i] = ri;
            beta_sq += ri * ri;
        }
        let beta = beta_sq.sqrt();
        if !beta.is_finite() || beta == 0.0 {
            break;
        }
        let inv_beta = 1.0 / beta;
        for vi in &mut v_basis[..k] {
            *vi *= inv_beta;
        }

        h_mat.fill(0.0);
        g_vec.fill(0.0);
        g_vec[0] = beta;

        let inner_l2_tol = 1e-14 * (1.0 + b_inf) + 32.0 * f64::EPSILON * best_x_inf;
        let mut steps = 0usize;

        for j in 0..m {
            let vj = &v_basis[j * k..(j + 1) * k];
            if !trophic_scc_precond_apply(ctx, vj, &mut z_vec) {
                break 'gmres;
            }
            trophic_scc_matvec(ctx, &z_vec, &mut w_vec);

            // Two-pass Modified Gram-Schmidt (DGKS reorthogonalization).
            for i in 0..=j {
                let vi = &v_basis[i * k..(i + 1) * k];
                let hij = dot_slice(&w_vec, vi);
                h_mat[i * m + j] = hij;
                axpy_slice(&mut w_vec, -hij, vi);
            }
            for i in 0..=j {
                let vi = &v_basis[i * k..(i + 1) * k];
                let dh = dot_slice(&w_vec, vi);
                h_mat[i * m + j] += dh;
                axpy_slice(&mut w_vec, -dh, vi);
            }

            let h_next = dot_slice(&w_vec, &w_vec).sqrt();
            if !h_next.is_finite() {
                break 'gmres;
            }
            h_mat[(j + 1) * m + j] = h_next;

            // Apply previous Givens rotations to column j of H.
            for i in 0..j {
                let a = h_mat[i * m + j];
                let b = h_mat[(i + 1) * m + j];
                h_mat[i * m + j] = cs[i] * a + sn[i] * b;
                h_mat[(i + 1) * m + j] = -sn[i] * a + cs[i] * b;
            }

            // Compute new Givens rotation for row j / j+1.
            let a = h_mat[j * m + j];
            let b = h_mat[(j + 1) * m + j];
            let r_norm = a.hypot(b);
            if r_norm == 0.0 || !r_norm.is_finite() {
                steps = j;
                break;
            }
            cs[j] = a / r_norm;
            sn[j] = b / r_norm;
            h_mat[j * m + j] = r_norm;
            h_mat[(j + 1) * m + j] = 0.0;

            let gj = g_vec[j];
            g_vec[j] = cs[j] * gj;
            g_vec[j + 1] = -sn[j] * gj;
            steps = j + 1;

            if h_next <= 1e-15 * r_norm || g_vec[j + 1].abs() <= inner_l2_tol {
                break;
            }

            let inv_h = 1.0 / h_next;
            let dst = &mut v_basis[(j + 1) * k..(j + 2) * k];
            for (d, &wv) in dst.iter_mut().zip(&w_vec) {
                *d = wv * inv_h;
            }
        }

        if steps == 0 {
            break;
        }

        // Back-substitution on H[0..steps, 0..steps] * y = g[0..steps].
        let mut y = vec![0.0f64; steps];
        for i in (0..steps).rev() {
            let mut sum = g_vec[i];
            for col in (i + 1)..steps {
                sum -= h_mat[i * m + col] * y[col];
            }
            let diag = h_mat[i * m + i];
            if diag.abs() <= 1e-30 || !diag.is_finite() {
                break 'gmres;
            }
            y[i] = sum / diag;
        }

        u_vec.fill(0.0);
        for (i, &yi) in y.iter().enumerate() {
            let vi = &v_basis[i * k..(i + 1) * k];
            axpy_slice(&mut u_vec, yi, vi);
        }
        if !trophic_scc_precond_apply(ctx, &u_vec, &mut z_vec) {
            break;
        }
        for i in 0..k {
            x_cand[i] = x[i] + z_vec[i];
        }

        let (cand_res_inf, cand_x_inf) = trophic_scc_true_residual_inf(ctx, rhs, &x_cand, &mut ax);
        if !cand_res_inf.is_finite() {
            break;
        }
        x.copy_from_slice(&x_cand);
        best_res_inf = cand_res_inf;
        best_x_inf = cand_x_inf;

        if trophic_scc_residual_tight(best_res_inf, b_inf, best_x_inf) {
            return Ok(x);
        }
    }

    // 3. Exact dense LU fallback for moderate SCCs if iterative solvers did not
    //    reach the tight residual tolerance.
    const DENSE_FALLBACK_MAX_K: usize = 2_048;
    if k <= DENSE_FALLBACK_MAX_K {
        let dense_sol = solve_trophic_scc_dense(ctx, rhs)?;
        let (dense_res_inf, dense_x_inf) =
            trophic_scc_true_residual_inf(ctx, rhs, &dense_sol, &mut ax);
        if trophic_scc_residual_acceptable(dense_res_inf, b_inf, dense_x_inf, 1e-10) {
            return Ok(dense_sol);
        }
    }

    // Final verified true-residual gate: never return unverified iterates.
    if trophic_scc_residual_acceptable(best_res_inf, b_inf, best_x_inf, 1e-12) {
        Ok(x)
    } else {
        Err(TrophicError::SingularSystem)
    }
}
