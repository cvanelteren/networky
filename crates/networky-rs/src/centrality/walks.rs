//! Walk-based matrix exponential centralities matching NetworkX 3.5:
//! subgraph centrality, Estrada index, and communicability betweenness.
//!
//! All methods compute `exp(A)` for unweighted simple undirected graphs using
//! non-negative Taylor polynomials with a controlled remainder over
//! sparse component adjacency lists, optionally followed by squaring (no `unsafe`,
//! no external dependencies).

use crate::centrality::Error;
use crate::Network;

const SUBGRAPH_LIMIT: usize = 512;
const COMMUNICABILITY_LIMIT: usize = 128;
const TAYLOR_THETA: f64 = 0.5;
const TAYLOR_MAX_TERMS: usize = 24;
mod matrix;
use matrix::{Adjacency, square_sym, transpose_blocked};

/// Subgraph centrality `(exp(A))_ii` on an unweighted simple undirected graph.
///
/// Matches NetworkX 3.5 `subgraph_centrality_exp(G)`. Disconnected graphs are
/// decomposed into connected components (isolates score `1.0`, isolated edges
/// score `cosh(1.0)`). Returns an empty vector for an empty graph and
/// [`Error::TooLarge`] when `g.node_count() > 512`.
pub fn subgraph<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    if n > SUBGRAPH_LIMIT {
        return Err(Error::TooLarge {
            nodes: n,
            limit: SUBGRAPH_LIMIT,
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut scores = vec![1.0; n];
    let components = connected_components(g);
    let mut ws = ExpWorkspace::default();

    for comp in &components {
        match comp.len() {
            0 | 1 => {}
            2 => {
                let c = 1.0_f64.cosh();
                scores[comp[0]] = c;
                scores[comp[1]] = c;
            }
            _ => {
                ws.subgraph_diag(g, comp, &mut scores)?;
            }
        }
    }

    Ok(scores)
}

/// Estrada index `sum_i (exp(A))_ii` on an unweighted simple undirected graph.
///
/// Matches NetworkX 3.5 `estrada_index(G)`. Returns `0.0` for an empty graph and
/// [`Error::TooLarge`] when `g.node_count() > 512`.
pub fn estrada_index<N, E>(g: &Network<N, E>) -> Result<f64, Error> {
    let diag = subgraph(g)?;
    let sum: f64 = diag.into_iter().sum();
    if !sum.is_finite() {
        return Err(Error::Overflow);
    }
    Ok(sum)
}

/// Communicability betweenness centrality on a connected unweighted simple undirected graph.
///
/// Matches NetworkX 3.5 `communicability_betweenness_centrality(G)` on its connected domain:
/// `omega_r = (1 / ((n - 1)(n - 2))) * sum_{p != q, p != r, q != r} ((exp(A))_pq - (exp(A + E(r)))_pq) / (exp(A))_pq`.
///
/// Returns an empty vector for `n == 0`, `[0.0]` for `n == 1`, `[0.0, 0.0]` for a connected
/// `2`-node graph, [`Error::Disconnected`] for any disconnected graph with `n >= 2` (where
/// off-component pairs have zero communicability and yield `NaN` in NetworkX), and
/// [`Error::TooLarge`] when `g.node_count() > 128`.
pub fn communicability_betweenness<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    if n > COMMUNICABILITY_LIMIT {
        return Err(Error::TooLarge {
            nodes: n,
            limit: COMMUNICABILITY_LIMIT,
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![0.0]);
    }

    let components = connected_components(g);
    if components.len() != 1 {
        return Err(Error::Disconnected);
    }
    if n == 2 {
        return Ok(vec![0.0, 0.0]);
    }

    let all_nodes: Vec<usize> = (0..n).collect();
    let mut ws = ExpWorkspace::default();
    let min_bins = (n - 1).div_ceil(2);
    ws.exp_full(g, &all_nodes, min_bins)?;
    // For i != j, R[i,j] weights a walk by 1/exp(A)[i,j]. Zero the
    // diagonal to omit matching source and target. The positive Taylor
    // calculation above preserves even tiny communicabilities on long paths.
    let mut inverse = ws.acc;
    let mut least = f64::INFINITY;
    for (i, row) in inverse.chunks_exact_mut(n).enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            if i == j {
                *v = 0.0;
            } else {
                least = least.min(*v);
                *v = 1.0 / *v;
                if !v.is_finite() {
                    return Err(Error::Overflow);
                }
            }
        }
    }

    // Visit each walk once, at the FIRST hit of candidate r. Let
    // B_l = sum_{m>=0} l! A^m/(l+m)! and Y_l = B_l R. A prefix of length l
    // ending at r has remaining weight Y_l[r,i] when it began at i, with
    // the prefix factor 1/l! kept separate. Propagate this reward backwards
    // towards i, killing prefixes that have already visited r. The recurrence
    // computes all candidates at once, using O(n²) memory and O(K n m) time:
    // Y_l = R + A Y_{l+1}/(l+1)
    // W_l = offdiag(Y_l^T + A W_{l+1}/(l+1)).
    let mut y = inverse.clone();
    let mut w = inverse.clone();
    let mut scratch = ws.scratch;
    let mut y_t = vec![0.0; n * n];
    let adj = Adjacency {
        offsets: &ws.adj_off,
        columns: &ws.adj_nbr,
    };
    let mut panel = ws.pack;
    for step in (2..=series_degree(adj.norm_bound(), least)).rev() {
        let factor = 1. / step as f64;
        adj.product::<false>(&y, &mut scratch, &inverse, factor, &mut panel);
        std::mem::swap(&mut y, &mut scratch);
        transpose_blocked(&y, &mut y_t, n);
        adj.product::<false>(&w, &mut scratch, &y_t, factor, &mut panel);
        for i in 0..n {
            scratch[i * n + i] = 0.;
        }
        std::mem::swap(&mut w, &mut scratch);
    }
    let scale = 1.0 / ((n - 1) * (n - 2)) as f64;
    let mut scores = Vec::with_capacity(n);
    for (r, neighbors) in g.rows().enumerate() {
        // (A W_1)[r,r] counts walks hitting r with source != r. Subtract
        // (A Y_1)[r,r] to exclude walks whose other endpoint is r as well.
        let sum: f64 = neighbors
            .iter()
            .map(|link| {
                let index = link.node as usize * n + r;
                w[index] - y[index]
            })
            .sum();
        let value = sum * scale;
        if !value.is_finite() {
            return Err(Error::Overflow);
        }
        scores.push(value.clamp(0.0, 1.0));
    }
    Ok(scores)
}

// For symmetric A use a bound on the spectral norm to bound every entry
// of the omitted tail by a scalar exponential tail. Setting the tolerance
// relative to the smallest off-diagonal entry protects distant pairs.
fn series_degree(norm: f64, least: f64) -> usize {
    let mut term = 1.0;
    let mut k = 0;
    loop {
        let next = term * norm / (k + 1) as f64;
        let ratio = norm / (k + 2) as f64;
        if ratio < 1.0 && next / (1.0 - ratio) <= 1.0e-16 * least {
            return k;
        }
        term = next;
        k += 1;
    }
}

#[derive(Default)]
struct ExpWorkspace {
    acc: Vec<f64>,
    scratch: Vec<f64>,
    pack: Vec<f64>,
    local_id: Vec<usize>,
    adj_off: Vec<usize>,
    adj_nbr: Vec<usize>,
}

impl ExpWorkspace {
    fn build_local_csr<N, E>(&mut self, g: &Network<N, E>, comp: &[usize]) -> usize {
        let n = g.node_count();
        if self.local_id.len() < n {
            self.local_id.resize(n, usize::MAX);
        }
        for (local, &global) in comp.iter().enumerate() {
            self.local_id[global] = local;
        }

        self.adj_off.clear();
        self.adj_nbr.clear();
        self.adj_off.push(0);
        let mut max_deg = 0usize;
        for &global in comp {
            let start = self.adj_nbr.len();
            for link in g.neighbors(global as u32).unwrap() {
                let mapped = self.local_id[link.node as usize];
                if mapped != usize::MAX {
                    self.adj_nbr.push(mapped);
                }
            }
            max_deg = max_deg.max(self.adj_nbr.len() - start);
            self.adj_off.push(self.adj_nbr.len());
        }

        for &global in comp {
            self.local_id[global] = usize::MAX;
        }
        max_deg
    }

    /// Compute `T_p(A / 2^s)` in `self.acc[..k*k]` using non-negative Horner
    /// evaluation over two dense buffers and return the squaring count `s`.
    fn taylor_scaled(
        &mut self,
        k: usize,
        max_deg: usize,
        min_bins: usize,
        early_stop: bool,
    ) -> u32 {
        self.acc.resize(k * k, 0.);
        self.scratch.resize(k * k, 0.);
        let norm_inf = max_deg as f64;

        let mut s = 0u32;
        if norm_inf > TAYLOR_THETA {
            s = (norm_inf / TAYLOR_THETA).log2().ceil().max(0.0) as u32;
        }
        while (1usize << s) < min_bins {
            s += 1;
        }

        let scale = 1.0 / (1u64 << s) as f64;
        let theta = norm_inf * scale;
        let deg = if early_stop {
            series_degree(theta, 1.).max(1)
        } else {
            TAYLOR_MAX_TERMS
        };

        // Evaluate T_deg(B) = I + B * (I + (B/2) * (... (I + B/deg) ...))
        // with B = scale * A. Every term is non-negative (no cancellation) and
        // only two k x k matrices are active (fitting k=512 inside 4 MiB L3).
        let cells = k * k;
        let (mut cur, mut nxt) = if (deg - 1).is_multiple_of(2) {
            (&mut self.acc[..cells], &mut self.scratch[..cells])
        } else {
            (&mut self.scratch[..cells], &mut self.acc[..cells])
        };

        cur.fill(0.0);
        let init_factor = scale / deg as f64;
        for i in 0..k {
            cur[i * k + i] = 1.0;
            for &j in &self.adj_nbr[self.adj_off[i]..self.adj_off[i + 1]] {
                cur[i * k + j] = init_factor;
            }
        }

        let adj = Adjacency {
            offsets: &self.adj_off,
            columns: &self.adj_nbr,
        };
        for power in (1..deg).rev() {
            adj.product::<true>(cur, nxt, &[], scale / power as f64, &mut self.pack);
            std::mem::swap(&mut cur, &mut nxt);
        }
        s
    }

    /// Compute full `exp(A_comp)` into `self.acc[..k*k]`.
    fn exp_full<N, E>(
        &mut self,
        g: &Network<N, E>,
        comp: &[usize],
        min_bins: usize,
    ) -> Result<(), Error> {
        let k = comp.len();
        let max_deg = self.build_local_csr(g, comp);
        let s = self.taylor_scaled(k, max_deg, min_bins, false);
        for _ in 0..s {
            square_sym(
                &self.acc[..k * k],
                &mut self.scratch[..k * k],
                k,
                &mut self.pack,
            )?;
            std::mem::swap(&mut self.acc, &mut self.scratch);
        }
        Ok(())
    }

    /// Compute diagonal of `exp(A_comp)` directly into `scores[comp[i]]`.
    /// When `s >= 1`, the final squaring only evaluates the diagonal `sum_j M[i, j]^2` in `O(k^2)`.
    fn subgraph_diag<N, E>(
        &mut self,
        g: &Network<N, E>,
        comp: &[usize],
        scores: &mut [f64],
    ) -> Result<(), Error> {
        let k = comp.len();
        let max_deg = self.build_local_csr(g, comp);
        // For sparse components the polynomial acting on narrow panels
        // is cheaper than dense squaring. Density and norm cutoffs affect
        // the work only. Both paths use the same Taylor tail target.
        let root = (k as f64).sqrt();
        if k >= 24 && self.adj_nbr.len() as f64 <= (root + 1.) * k as f64 {
            let adj = Adjacency {
                offsets: &self.adj_off,
                columns: &self.adj_nbr,
            };
            let theta = adj.norm_bound() * 0.5;
            if theta <= root {
                return adj.diagonal(comp, scores, series_degree(theta, 1.));
            }
        }
        let s = self.taylor_scaled(k, max_deg, 1, true);
        if s == 0 {
            for (i, &global) in comp.iter().enumerate() {
                scores[global] = self.acc[i * k + i];
            }
            return Ok(());
        }
        for _ in 0..(s - 1) {
            square_sym(
                &self.acc[..k * k],
                &mut self.scratch[..k * k],
                k,
                &mut self.pack,
            )?;
            std::mem::swap(&mut self.acc, &mut self.scratch);
        }
        for (i, &global) in comp.iter().enumerate() {
            let row = &self.acc[i * k..(i + 1) * k];
            let diag: f64 = row.iter().map(|&v| v * v).sum();
            if !diag.is_finite() {
                return Err(Error::Overflow);
            }
            scores[global] = diag;
        }
        Ok(())
    }
}

fn connected_components<N, E>(g: &Network<N, E>) -> Vec<Vec<usize>> {
    let n = g.node_count();
    let mut visited = vec![false; n];
    let mut queue = Vec::new();
    let mut components = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for link in g.neighbors(u as u32).unwrap() {
                let v = link.node as usize;
                if !visited[v] {
                    visited[v] = true;
                    queue.push(v);
                }
            }
        }
        components.push(queue.clone());
    }
    components
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_diagonal_handles_partial_panels_and_noncontiguous_ids() {
        for n in [23usize, 24, 25, 31, 32, 33, 64, 127, 257] {
            if cfg!(debug_assertions) && n > 64 {
                continue;
            }
            // Leave an isolate at the beginning, in the middle and at the end.
            let nodes: Vec<_> = (1..=n + 1).filter(|&v| v != n / 2).rev().collect();
            let edges = (0..n).flat_map(|i| {
                let v = nodes[i] as u32;
                let next = nodes[(i + 1) % n] as u32;
                let chord = nodes[(i + 3) % n] as u32;
                [(v, next)]
                    .into_iter()
                    .chain((i % 3 == 0).then_some((v, chord)))
            });
            let g = Network::from_edges((n + 3) as u32, edges).unwrap();
            let mut reference = ExpWorkspace::default();
            reference.exp_full(&g, &nodes, 1).unwrap();
            let mut workspace = ExpWorkspace::default();
            let mut scores = vec![1.; n + 3];
            workspace.subgraph_diag(&g, &nodes, &mut scores).unwrap();
            assert_eq!(workspace.acc.is_empty(), n >= 24);
            let public = subgraph(&g).unwrap();
            for (i, &id) in nodes.iter().enumerate() {
                let want = reference.acc[i * n + i];
                for value in [scores[id], public[id]] {
                    assert!((value / want - 1.).abs() < 1e-12, "n={n} node={id}");
                }
            }
            for i in [0, n / 2, n + 2] {
                assert_eq!(public[i], 1.);
            }
        }
    }
}
