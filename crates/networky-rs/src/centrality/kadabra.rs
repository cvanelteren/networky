//! KADABRA adaptive-precision betweenness centrality approximation.
//!
//! Implements the adaptive $(\epsilon, \delta)$-guaranteed betweenness estimator
//! inspired by Borassi & Natale (*ACM Journal of Experimental Algorithmics*, 2019):
//!
//! 1. Uniformly samples ordered distinct vertex pairs `(s, t)` using a deterministic
//!    SplitMix64 stream indexed by `(seed, sample_idx)` so serial and
//!    `--features parallel` builds evaluate identical pairs and merge in identical order.
//! 2. Runs a **balanced bidirectional BFS** (always expanding the frontier with fewer
//!    incident edges) to discover all shortest `s-t` paths in $O(\sqrt{n})$ work on
//!    small-world and sparse random networks, computing exact fractional `s-t` DAG
//!    credit $\sigma_s(v)\sigma_t(v)/\sigma(s, t) \in [0, 1]$ for every interior node.
//! 3. Stops adaptively as soon as every node's two-sided KL-Chernoff confidence radius
//!    (with union bound across all nodes and batch checkpoints, rescaled by
//!    $n / (n - 2)$ to match [`crate::centrality::betweenness_hops`]) is at most
//!    `epsilon`, or when `max_samples` is reached.

use crate::centrality::Error;
use crate::{CompactAdj, Network};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const UNVISITED: u32 = u32::MAX;

/// Configuration for [`betweenness_kadabra_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KadabraOptions {
    /// Target maximum absolute error (`0.0 < epsilon < 1.0`).
    pub epsilon: f64,
    /// Failure probability (`0.0 < delta < 1.0`); with probability at least
    /// `1 - delta`, every node's estimate is within `max_error_bound` of exact
    /// [`crate::centrality::betweenness_hops`].
    pub delta: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Optional upper bound on the number of `(s, t)` pair samples.
    pub max_samples: Option<usize>,
    /// Number of pair samples evaluated between adaptive stopping checks (and per
    /// parallel Rayon batch when `--features parallel` is enabled). Must be `>= 1`.
    pub batch_size: usize,
}

impl Default for KadabraOptions {
    fn default() -> Self {
        Self {
            epsilon: 0.05,
            delta: 0.05,
            seed: 0,
            max_samples: None,
            batch_size: 256,
        }
    }
}

/// Output of KADABRA adaptive-precision betweenness approximation.
#[derive(Clone, Debug, PartialEq)]
pub struct KadabraResult {
    /// Estimated normalized interior-node betweenness (same scale as
    /// [`crate::centrality::betweenness_hops`]).
    pub scores: Vec<f64>,
    /// Total number of `(s, t)` pairs sampled.
    pub samples: usize,
    /// Whether the adaptive $(\epsilon, \delta)$ stopping criterion was met before
    /// hitting `max_samples`.
    pub converged: bool,
    /// Certified worst-case confidence half-width across all nodes at stopping time
    /// (`<= epsilon` whenever `converged` is `true`).
    pub max_error_bound: f64,
}

/// Approximate normalized node betweenness with $(\epsilon, \delta)$ accuracy guarantee
/// using KADABRA balanced bidirectional BFS and adaptive stopping.
pub fn betweenness_kadabra<N, E>(
    g: &Network<N, E>,
    epsilon: f64,
    delta: f64,
    seed: u64,
) -> Result<KadabraResult, Error> {
    betweenness_kadabra_with(
        g,
        KadabraOptions {
            epsilon,
            delta,
            seed,
            ..KadabraOptions::default()
        },
    )
}

/// Approximate normalized node betweenness with explicit [`KadabraOptions`].
pub fn betweenness_kadabra_with<N, E>(
    g: &Network<N, E>,
    options: KadabraOptions,
) -> Result<KadabraResult, Error> {
    validate_options(options)?;

    let n = g.node_count();
    if n <= 2 || g.edge_count() == 0 {
        return Ok(KadabraResult {
            scores: vec![0.0; n],
            samples: 0,
            converged: true,
            max_error_bound: 0.0,
        });
    }

    // For a uniformly sampled ordered pair (s, t) with s != t, E[X_v] = ((n-2)/n) * b_hops(v).
    // Scaling estimates and confidence bounds by `n / (n - 2)` matches `betweenness_hops`
    // identically at every graph size `n >= 3`.
    let scale = (n as f64) / ((n - 2) as f64);
    let max_mu = ((n - 2) as f64) / (n as f64);
    let eps_eff = options.epsilon * max_mu;

    let (max_checkpoints, omega) =
        compute_stopping_budget(n, eps_eff, options.delta, options.batch_size, options.max_samples);
    let sample_limit = options.max_samples.map_or(omega, |cap| cap.min(omega));
    let ln_union = (2.0 * (n as f64) * (max_checkpoints as f64) / options.delta).ln();

    let adj = g.compact_adj();
    let mut sum_x = vec![0.0f64; n];
    let mut samples = 0usize;
    let mut converged = false;

    #[cfg(feature = "parallel")]
    let mut workers = {
        let threads = rayon::current_num_threads().max(1);
        let max_by_mem = (256 * 1024 * 1024 / (n * 32).max(1)).max(1);
        let worker_count = threads.min(options.batch_size).min(max_by_mem).max(1);
        (0..worker_count)
            .map(|_| BiBfsScratch::new(n))
            .collect::<Vec<_>>()
    };

    #[cfg(not(feature = "parallel"))]
    let mut scratch = BiBfsScratch::new(n);
    #[cfg(not(feature = "parallel"))]
    let mut sample_contribs = Vec::new();

    while samples < sample_limit {
        let batch_len = options.batch_size.min(sample_limit - samples);
        let batch_start = samples;

        #[cfg(feature = "parallel")]
        {
            if workers.len() == 1 || batch_len == 1 {
                let worker = &mut workers[0];
                for offset in 0..batch_len {
                    let idx = batch_start + offset;
                    let (s, t) = sample_pair(n, options.seed, idx);
                    worker.batch_contribs.clear();
                    worker.evaluate_pair(&adj, s, t)?;
                    for &(v, credit) in &worker.batch_contribs {
                        sum_x[v as usize] += credit;
                    }
                }
            } else {
                let active_workers = workers.len().min(batch_len);
                let chunk_base = batch_len / active_workers;
                let chunk_rem = batch_len % active_workers;

                workers[..active_workers]
                    .par_iter_mut()
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(w_idx, worker)| {
                        let start_off = w_idx * chunk_base + w_idx.min(chunk_rem);
                        let len = chunk_base + usize::from(w_idx < chunk_rem);
                        worker.batch_contribs.clear();
                        worker.overflow = false;
                        for offset in start_off..(start_off + len) {
                            let idx = batch_start + offset;
                            let (s, t) = sample_pair(n, options.seed, idx);
                            if worker.evaluate_pair(&adj, s, t).is_err() {
                                worker.overflow = true;
                                break;
                            }
                        }
                    });

                // Merge workers in ascending chunk order so additions happen in exact
                // ascending `sample_idx` order (bit-identical to serial execution).
                for worker in &workers[..active_workers] {
                    if worker.overflow {
                        return Err(Error::Overflow);
                    }
                    for &(v, credit) in &worker.batch_contribs {
                        sum_x[v as usize] += credit;
                    }
                }
            }
        }

        #[cfg(not(feature = "parallel"))]
        {
            for offset in 0..batch_len {
                let idx = batch_start + offset;
                let (s, t) = sample_pair(n, options.seed, idx);
                sample_contribs.clear();
                scratch.evaluate_pair_into(&adj, s, t, &mut sample_contribs)?;
                for &(v, credit) in &sample_contribs {
                    sum_x[v as usize] += credit;
                }
            }
        }

        samples += batch_len;
        let c = ln_union / (samples as f64);
        if check_converged(&sum_x, samples, scale, max_mu, options.epsilon, c) {
            converged = true;
            break;
        }
    }

    let tau_f = samples as f64;
    let c = ln_union / tau_f;
    let mut scores = Vec::with_capacity(n);
    let mut max_error_bound = 0.0f64;

    // Cache the bound for zero-sum nodes (the majority in sparse graphs).
    let zero_bound = (scale * kl_upper_bound(0.0, c)).min(1.0);

    for &sx in &sum_x {
        if sx == 0.0 {
            scores.push(0.0);
            if zero_bound > max_error_bound {
                max_error_bound = zero_bound;
            }
            continue;
        }
        let p = (sx / tau_f).clamp(0.0, 1.0);
        let est = (scale * p).clamp(0.0, 1.0);
        scores.push(est);

        let upper = (scale * kl_upper_bound(p, c)).min(1.0);
        let lower = (scale * kl_lower_bound(p, c)).max(0.0);
        let err = (upper - est).max(est - lower).max(0.0);
        if err > max_error_bound {
            max_error_bound = err;
        }
    }

    Ok(KadabraResult {
        scores,
        samples,
        converged,
        max_error_bound,
    })
}

fn validate_options(options: KadabraOptions) -> Result<(), Error> {
    if !options.epsilon.is_finite() || !(options.epsilon > 0.0 && options.epsilon < 1.0) {
        return Err(Error::InvalidParameter(
            "epsilon must be finite and strictly between 0 and 1",
        ));
    }
    if !options.delta.is_finite() || !(options.delta > 0.0 && options.delta < 1.0) {
        return Err(Error::InvalidParameter(
            "delta must be finite and strictly between 0 and 1",
        ));
    }
    if options.batch_size == 0 {
        return Err(Error::InvalidParameter("batch_size must be at least 1"));
    }
    if options.max_samples == Some(0) {
        return Err(Error::InvalidParameter(
            "max_samples must be at least 1 when set",
        ));
    }
    Ok(())
}

/// Compute `(max_checkpoints, omega)` as the smallest fixed point satisfying the
/// Hoeffding upper bound with union bound across all `n` nodes and `max_checkpoints`
/// batch checks.
fn compute_stopping_budget(
    n: usize,
    eps_eff: f64,
    delta: f64,
    batch_size: usize,
    max_samples: Option<usize>,
) -> (usize, usize) {
    let denom = 2.0 * eps_eff * eps_eff;
    let mut k = 1usize;
    let mut omega;
    loop {
        let ln_term = (2.0 * (n as f64) * (k as f64) / delta).ln();
        let raw = (ln_term / denom).ceil().max(1.0);
        omega = if raw >= (usize::MAX as f64) {
            usize::MAX
        } else {
            raw as usize
        };
        if let Some(cap) = max_samples {
            omega = omega.min(cap);
        }
        let next_k = omega.div_ceil(batch_size).max(1);
        if next_k <= k {
            break;
        }
        k = next_k;
    }
    (k, omega)
}

/// Fast O(n) exact KL-Chernoff convergence test without bisection.
fn check_converged(
    sum_x: &[f64],
    samples: usize,
    scale: f64,
    max_mu: f64,
    epsilon: f64,
    c: f64,
) -> bool {
    let eps_eff = epsilon / scale;
    // Fast-fail: check whether a node with `p = 0` already satisfies the upper bound.
    if eps_eff < max_mu && kl_bernoulli(0.0, eps_eff) < c {
        return false;
    }
    let inv_tau = 1.0 / (samples as f64);
    for &sx in sum_x {
        if sx == 0.0 {
            continue;
        }
        let p = (sx * inv_tau).clamp(0.0, 1.0);
        let est = (scale * p).clamp(0.0, 1.0);

        let upper_target = (est + epsilon).min(1.0) / scale;
        if upper_target < max_mu && (p >= upper_target || kl_bernoulli(p, upper_target) < c) {
            return false;
        }

        let lower_target = (est - epsilon).max(0.0) / scale;
        if lower_target > 0.0 && (p <= lower_target || kl_bernoulli(p, lower_target) < c) {
            return false;
        }
    }
    true
}

/// Bernoulli Kullback–Leibler divergence `D_KL(p || q)` for `p, q in [0, 1]`.
#[inline]
fn kl_bernoulli(p: f64, q: f64) -> f64 {
    if p == q {
        return 0.0;
    }
    let mut div = 0.0;
    if p > 0.0 {
        if q <= 0.0 {
            return f64::INFINITY;
        }
        div += p * (p / q).ln();
    }
    if p < 1.0 {
        if q >= 1.0 {
            return f64::INFINITY;
        }
        div += (1.0 - p) * ((1.0 - p) / (1.0 - q)).ln();
    }
    div.max(0.0)
}

/// Conservative upper KL confidence bound: `sup { q in [p, 1] : D_KL(p || q) <= c }`.
fn kl_upper_bound(p: f64, c: f64) -> f64 {
    if p >= 1.0 || c <= 0.0 {
        return p.clamp(0.0, 1.0);
    }
    if p <= 0.0 {
        return (-(-c).exp_m1()).clamp(0.0, 1.0);
    }
    let mut lo = p;
    let mut hi = 1.0;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if kl_bernoulli(p, mid) <= c {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Conservative lower KL confidence bound: `inf { q in [0, p] : D_KL(p || q) <= c }`.
fn kl_lower_bound(p: f64, c: f64) -> f64 {
    if p <= 0.0 || c <= 0.0 {
        return p.clamp(0.0, 1.0);
    }
    if p >= 1.0 {
        return (-c).exp().clamp(0.0, 1.0);
    }
    let mut lo = 0.0;
    let mut hi = p;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if kl_bernoulli(p, mid) <= c {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministically sample a uniformly random ordered pair `(s, t)` with `s != t`
/// indexed solely by `(seed, sample_idx)`.
#[inline]
fn sample_pair(n: usize, seed: u64, sample_idx: usize) -> (u32, u32) {
    let mut state = splitmix64(seed ^ splitmix64(sample_idx as u64));
    let mut next_bounded = |bound: u64| -> u32 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let r = z ^ (z >> 31);
            if r >= threshold {
                return (r % bound) as u32;
            }
        }
    };
    let s = next_bounded(n as u64);
    let t_raw = next_bounded((n - 1) as u64);
    let t = if t_raw >= s { t_raw + 1 } else { t_raw };
    (s, t)
}

/// Reusable per-worker scratch buffers for balanced bidirectional BFS and exact
/// fractional `s-t` shortest-path DAG credit accumulation.
///
/// Touched entries are reset sparsely via `visited_s`, `visited_t`, and `ways_touched`,
/// keeping per-sample work strictly proportional to the bidirectional BFS subgraph.
struct BiBfsScratch {
    dist_s: Vec<u32>,
    dist_t: Vec<u32>,
    sigma_s: Vec<f64>,
    sigma_t: Vec<f64>,
    ways: Vec<f64>,
    visited_s: Vec<u32>,
    visited_t: Vec<u32>,
    frontier_s: Vec<u32>,
    frontier_t: Vec<u32>,
    next_frontier: Vec<u32>,
    meeting_edges: Vec<(u32, u32)>,
    layer_cur: Vec<u32>,
    layer_next: Vec<u32>,
    ways_touched: Vec<u32>,
    #[cfg(feature = "parallel")]
    batch_contribs: Vec<(u32, f64)>,
    #[cfg(feature = "parallel")]
    overflow: bool,
}

impl BiBfsScratch {
    fn new(n: usize) -> Self {
        Self {
            dist_s: vec![UNVISITED; n],
            dist_t: vec![UNVISITED; n],
            sigma_s: vec![0.0; n],
            sigma_t: vec![0.0; n],
            ways: vec![0.0; n],
            visited_s: Vec::new(),
            visited_t: Vec::new(),
            frontier_s: Vec::new(),
            frontier_t: Vec::new(),
            next_frontier: Vec::new(),
            meeting_edges: Vec::new(),
            layer_cur: Vec::new(),
            layer_next: Vec::new(),
            ways_touched: Vec::new(),
            #[cfg(feature = "parallel")]
            batch_contribs: Vec::new(),
            #[cfg(feature = "parallel")]
            overflow: false,
        }
    }

    fn cleanup(&mut self) {
        for &u in &self.visited_s {
            self.dist_s[u as usize] = UNVISITED;
        }
        for &v in &self.visited_t {
            self.dist_t[v as usize] = UNVISITED;
        }
        for &w in &self.ways_touched {
            self.ways[w as usize] = 0.0;
        }
        self.visited_s.clear();
        self.visited_t.clear();
        self.frontier_s.clear();
        self.frontier_t.clear();
        self.next_frontier.clear();
        self.meeting_edges.clear();
        self.layer_cur.clear();
        self.layer_next.clear();
        self.ways_touched.clear();
    }

    #[cfg(feature = "parallel")]
    fn evaluate_pair(&mut self, adj: &CompactAdj<'_>, s: u32, t: u32) -> Result<(), Error> {
        let mut contribs = std::mem::take(&mut self.batch_contribs);
        let res = self.evaluate_pair_into(adj, s, t, &mut contribs);
        self.batch_contribs = contribs;
        res
    }

    fn evaluate_pair_into(
        &mut self,
        adj: &CompactAdj<'_>,
        s: u32,
        t: u32,
        out_contribs: &mut Vec<(u32, f64)>,
    ) -> Result<(), Error> {
        let s_idx = s as usize;
        let t_idx = t as usize;
        let deg_s = adj.degree(s_idx);
        let deg_t = adj.degree(t_idx);
        if deg_s == 0 || deg_t == 0 {
            return Ok(());
        }

        self.dist_s[s_idx] = 0;
        self.sigma_s[s_idx] = 1.0;
        self.visited_s.push(s);
        self.frontier_s.push(s);

        self.dist_t[t_idx] = 0;
        self.sigma_t[t_idx] = 1.0;
        self.visited_t.push(t);
        self.frontier_t.push(t);

        let mut level_s = 0u32;
        let mut level_t = 0u32;
        let mut edge_sum_s = deg_s;
        let mut edge_sum_t = deg_t;
        let mut met = false;

        while !self.frontier_s.is_empty() && !self.frontier_t.is_empty() {
            if edge_sum_s <= edge_sum_t {
                let next_level = level_s + 1;
                self.next_frontier.clear();
                let mut next_edge_sum = 0usize;

                for &u_id in &self.frontier_s {
                    let u = u_id as usize;
                    let su = self.sigma_s[u];
                    for &v_id in adj.neighbors(u) {
                        let v = v_id as usize;
                        if self.dist_t[v] != UNVISITED {
                            debug_assert_eq!(self.dist_t[v], level_t);
                            met = true;
                            self.meeting_edges.push((u_id, v_id));
                        } else if !met {
                            let dv = self.dist_s[v];
                            if dv == UNVISITED {
                                self.dist_s[v] = next_level;
                                self.sigma_s[v] = su;
                                self.visited_s.push(v_id);
                                self.next_frontier.push(v_id);
                                next_edge_sum += adj.degree(v);
                            } else if dv == next_level {
                                self.sigma_s[v] += su;
                            }
                        }
                    }
                }

                if met {
                    break;
                }
                std::mem::swap(&mut self.frontier_s, &mut self.next_frontier);
                level_s = next_level;
                edge_sum_s = next_edge_sum;
            } else {
                let next_level = level_t + 1;
                self.next_frontier.clear();
                let mut next_edge_sum = 0usize;

                for &v_id in &self.frontier_t {
                    let v = v_id as usize;
                    let sv = self.sigma_t[v];
                    for &u_id in adj.neighbors(v) {
                        let u = u_id as usize;
                        if self.dist_s[u] != UNVISITED {
                            debug_assert_eq!(self.dist_s[u], level_s);
                            met = true;
                            self.meeting_edges.push((u_id, v_id));
                        } else if !met {
                            let du = self.dist_t[u];
                            if du == UNVISITED {
                                self.dist_t[u] = next_level;
                                self.sigma_t[u] = sv;
                                self.visited_t.push(u_id);
                                self.next_frontier.push(u_id);
                                next_edge_sum += adj.degree(u);
                            } else if du == next_level {
                                self.sigma_t[u] += sv;
                            }
                        }
                    }
                }

                if met {
                    break;
                }
                std::mem::swap(&mut self.frontier_t, &mut self.next_frontier);
                level_t = next_level;
                edge_sum_t = next_edge_sum;
            }
        }

        if met && (level_s > 0 || level_t > 0) {
            let mut total_sigma = 0.0f64;
            for &(u_id, v_id) in &self.meeting_edges {
                total_sigma += self.sigma_s[u_id as usize] * self.sigma_t[v_id as usize];
            }
            if !total_sigma.is_finite() || total_sigma <= 0.0 {
                self.cleanup();
                return Err(Error::Overflow);
            }
            let inv_total = 1.0 / total_sigma;

            // Forward half: layers `level_s` down to `1` (strictly interior, disjoint from backward half).
            if level_s > 0 {
                self.layer_cur.clear();
                for &(u_id, v_id) in &self.meeting_edges {
                    let u = u_id as usize;
                    if self.ways[u] == 0.0 {
                        self.layer_cur.push(u_id);
                        self.ways_touched.push(u_id);
                    }
                    self.ways[u] += self.sigma_t[v_id as usize];
                }
                let mut d = level_s;
                while d >= 1 {
                    self.layer_next.clear();
                    for &w_id in &self.layer_cur {
                        let w = w_id as usize;
                        let ways_w = self.ways[w];
                        let credit = (self.sigma_s[w] * ways_w) * inv_total;
                        if !credit.is_finite() {
                            self.cleanup();
                            return Err(Error::Overflow);
                        }
                        out_contribs.push((w_id, credit));
                        if d > 1 {
                            let prev_d = d - 1;
                            for &p_id in adj.neighbors(w) {
                                let p = p_id as usize;
                                if self.dist_s[p] == prev_d {
                                    if self.ways[p] == 0.0 {
                                        self.layer_next.push(p_id);
                                        self.ways_touched.push(p_id);
                                    }
                                    self.ways[p] += ways_w;
                                }
                            }
                        }
                    }
                    std::mem::swap(&mut self.layer_cur, &mut self.layer_next);
                    d -= 1;
                }
            }

            // Backward half: layers `level_t` down to `1` (strictly interior, disjoint from forward half).
            if level_t > 0 {
                self.layer_cur.clear();
                for &(u_id, v_id) in &self.meeting_edges {
                    let v = v_id as usize;
                    if self.ways[v] == 0.0 {
                        self.layer_cur.push(v_id);
                        self.ways_touched.push(v_id);
                    }
                    self.ways[v] += self.sigma_s[u_id as usize];
                }
                let mut d = level_t;
                while d >= 1 {
                    self.layer_next.clear();
                    for &w_id in &self.layer_cur {
                        let w = w_id as usize;
                        let ways_w = self.ways[w];
                        let credit = (ways_w * self.sigma_t[w]) * inv_total;
                        if !credit.is_finite() {
                            self.cleanup();
                            return Err(Error::Overflow);
                        }
                        out_contribs.push((w_id, credit));
                        if d > 1 {
                            let prev_d = d - 1;
                            for &p_id in adj.neighbors(w) {
                                let p = p_id as usize;
                                if self.dist_t[p] == prev_d {
                                    if self.ways[p] == 0.0 {
                                        self.layer_next.push(p_id);
                                        self.ways_touched.push(p_id);
                                    }
                                    self.ways[p] += ways_w;
                                }
                            }
                        }
                    }
                    std::mem::swap(&mut self.layer_cur, &mut self.layer_next);
                    d -= 1;
                }
            }
        }

        self.cleanup();
        Ok(())
    }
}
