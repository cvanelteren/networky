//! Higher-order `s`-walks, `s`-connected components, and `s`-centralities following
//! Aksoy, Joslyn, Ortiz Marrero, Praggastis & Purvine (*EPJ Data Science*, 2020).
//!
//! All traversals run over flat CSR adjacency arrays with preallocated per-worker scratch
//! buffers and preserve bit-exact serial == `--features parallel` parity.

use crate::Hypergraph;
use networky::Network;

const UNVISITED: u32 = u32::MAX;

/// Connected components of hyperedges under `s`-walks (`|e_i ∩ e_{i+1}| >= s`).
///
/// Hyperedges with fewer than `s` vertices are skipped. Each component is sorted ascending
/// by hyperedge ID, and components are ordered canonically by their smallest hyperedge ID.
pub fn edge_s_connected_components<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<Vec<u32>> {
    let m = hg.edge_count();
    if s == 0 || m == 0 {
        return Vec::new();
    }
    let line = hg.s_line_graph(s);
    let active: Vec<bool> = (0..m).map(|e| hg.edge_size(e as u32) >= s).collect();
    connected_components_active(&line, &active)
}

/// Connected components of vertices under dual `s`-walks (two vertices are `s`-adjacent iff
/// they share at least `s` hyperedges).
///
/// Vertices with degree less than `s` are skipped. Each component is sorted ascending by
/// vertex ID, and components are ordered canonically by their smallest vertex ID.
pub fn node_s_connected_components<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<Vec<u32>> {
    let n = hg.node_count();
    if s == 0 || n == 0 {
        return Vec::new();
    }
    let adj = hg.node_s_adjacency_graph(s);
    let active: Vec<bool> = (0..n).map(|u| hg.node_degree(u as u32) >= s).collect();
    connected_components_active(&adj, &active)
}

/// Shortest `s`-walk distances from `source` hyperedge to every hyperedge `0..edge_count()`.
///
/// Returns `None` for unreachable hyperedges and for all hyperedges if `s == 0`,
/// `source >= edge_count()`, or `edge_size(source) < s`.
pub fn edge_s_shortest_paths<N, E>(
    hg: &Hypergraph<N, E>,
    s: usize,
    source: u32,
) -> Vec<Option<u32>> {
    let m = hg.edge_count();
    if s == 0 || source as usize >= m || hg.edge_size(source) < s {
        return vec![None; m];
    }
    let line = hg.s_line_graph(s);
    let offsets = line.csr_offsets();
    let nbrs = line.csr_neighbor_nodes();

    let mut dist = vec![None; m];
    let mut queue = Vec::with_capacity(m);
    dist[source as usize] = Some(0);
    queue.push(source);

    let mut head = 0;
    while head < queue.len() {
        let u = queue[head] as usize;
        head += 1;
        let next_d = dist[u].unwrap() + 1;
        for &v in &nbrs[offsets[u]..offsets[u + 1]] {
            let vi = v as usize;
            if dist[vi].is_none() {
                dist[vi] = Some(next_d);
                queue.push(v);
            }
        }
    }
    dist
}

/// Normalized Brandes `s`-betweenness centrality for every hyperedge `0..edge_count()`.
///
/// Computed over the `s`-line graph restricted to hyperedges of size `>= s` (count `n_s`),
/// normalized by `(n_s - 1)(n_s - 2) / 2` for undirected pairs (with `0.0` for edges of size
/// `< s` or when `n_s < 3`). Bit-identical between serial and `--features parallel` builds.
pub fn edge_s_betweenness<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<f64> {
    let m = hg.edge_count();
    if s == 0 || m == 0 {
        return vec![0.0; m];
    }
    let active: Vec<u32> = (0..m as u32)
        .filter(|&e| hg.edge_size(e) >= s)
        .collect();
    if active.len() < 3 {
        return vec![0.0; m];
    }
    let line = hg.s_line_graph(s);
    brandes_active(&line, &active)
}

/// Wasserman–Faust normalized `s`-closeness centrality for every hyperedge `0..edge_count()`.
///
/// Computed over the `s`-line graph restricted to hyperedges of size `>= s` (count `n_s`):
/// `C_s(e) = (R_e / D_e) * (R_e / (n_s - 1))`, or `0.0` when `R_e == 0` or `|e| < s`.
pub fn edge_s_closeness<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<f64> {
    let m = hg.edge_count();
    if s == 0 || m == 0 {
        return vec![0.0; m];
    }
    let active: Vec<u32> = (0..m as u32)
        .filter(|&e| hg.edge_size(e) >= s)
        .collect();
    if active.len() <= 1 {
        return vec![0.0; m];
    }
    let line = hg.s_line_graph(s);
    distance_centrality_active::<false, false, _, _>(&line, &active)
}

/// Unnormalized `s`-harmonic centrality for every hyperedge `0..edge_count()`:
/// `H_s(e) = sum_{e' != e, d_s(e, e') < inf} 1 / d_s(e, e')` (`0.0` when `|e| < s` or `n_s <= 1`).
///
/// Matches [`networky::harmonic_hops`] on the `s`-line graph. For the Aksoy et al. (2020)
/// convention normalized by `n_s - 1` (active hyperedges minus one), see
/// [`edge_s_harmonic_normalized`].
pub fn edge_s_harmonic<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<f64> {
    let m = hg.edge_count();
    if s == 0 || m == 0 {
        return vec![0.0; m];
    }
    let active: Vec<u32> = (0..m as u32)
        .filter(|&e| hg.edge_size(e) >= s)
        .collect();
    if active.len() <= 1 {
        return vec![0.0; m];
    }
    let line = hg.s_line_graph(s);
    distance_centrality_active::<true, false, _, _>(&line, &active)
}

/// Normalized `s`-harmonic centrality (Aksoy et al. 2020) for every hyperedge `0..edge_count()`:
/// `H_s^norm(e) = (1 / (n_s - 1)) * sum_{e' != e, d_s(e, e') < inf} 1 / d_s(e, e')`,
/// where `n_s` is the number of active hyperedges of size `>= s` (`0.0` when `|e| < s` or
/// `n_s <= 1`).
///
/// For the raw unnormalized sum matching [`networky::harmonic_hops`], see [`edge_s_harmonic`].
pub fn edge_s_harmonic_normalized<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<f64> {
    let m = hg.edge_count();
    if s == 0 || m == 0 {
        return vec![0.0; m];
    }
    let active: Vec<u32> = (0..m as u32)
        .filter(|&e| hg.edge_size(e) >= s)
        .collect();
    if active.len() <= 1 {
        return vec![0.0; m];
    }
    let line = hg.s_line_graph(s);
    distance_centrality_active::<true, true, _, _>(&line, &active)
}

/// Normalized dual `s`-betweenness centrality for every vertex `0..node_count()`.
///
/// Computed on the node `s`-adjacency graph (two vertices adjacent iff they share `>= s`
/// hyperedges) restricted to vertices of degree `>= s`. Bit-identical between serial and
/// `--features parallel` builds.
pub fn node_s_betweenness<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<f64> {
    let n = hg.node_count();
    if s == 0 || n == 0 {
        return vec![0.0; n];
    }
    let active: Vec<u32> = (0..n as u32)
        .filter(|&u| hg.node_degree(u) >= s)
        .collect();
    if active.len() < 3 {
        return vec![0.0; n];
    }
    let adj = hg.node_s_adjacency_graph(s);
    brandes_active(&adj, &active)
}

/// Wasserman–Faust normalized dual `s`-closeness centrality for every vertex `0..node_count()`.
pub fn node_s_closeness<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<f64> {
    let n = hg.node_count();
    if s == 0 || n == 0 {
        return vec![0.0; n];
    }
    let active: Vec<u32> = (0..n as u32)
        .filter(|&u| hg.node_degree(u) >= s)
        .collect();
    if active.len() <= 1 {
        return vec![0.0; n];
    }
    let adj = hg.node_s_adjacency_graph(s);
    distance_centrality_active::<false, false, _, _>(&adj, &active)
}

/// Unnormalized dual `s`-harmonic centrality for every vertex `0..node_count()`:
/// `H_s(u) = sum_{v != u, d_s(u, v) < inf} 1 / d_s(u, v)` (`0.0` when `deg(u) < s` or `n_s <= 1`).
///
/// For the Aksoy et al. (2020) convention normalized by `n_s - 1` (active vertices minus one),
/// see [`node_s_harmonic_normalized`].
pub fn node_s_harmonic<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<f64> {
    let n = hg.node_count();
    if s == 0 || n == 0 {
        return vec![0.0; n];
    }
    let active: Vec<u32> = (0..n as u32)
        .filter(|&u| hg.node_degree(u) >= s)
        .collect();
    if active.len() <= 1 {
        return vec![0.0; n];
    }
    let adj = hg.node_s_adjacency_graph(s);
    distance_centrality_active::<true, false, _, _>(&adj, &active)
}

/// Normalized dual `s`-harmonic centrality (Aksoy et al. 2020) for every vertex `0..node_count()`:
/// `H_s^norm(u) = (1 / (n_s - 1)) * sum_{v != u, d_s(u, v) < inf} 1 / d_s(u, v)`,
/// where `n_s` is the number of active vertices of degree `>= s` (`0.0` when `deg(u) < s` or
/// `n_s <= 1`).
///
/// For the raw unnormalized sum, see [`node_s_harmonic`].
pub fn node_s_harmonic_normalized<N, E>(hg: &Hypergraph<N, E>, s: usize) -> Vec<f64> {
    let n = hg.node_count();
    if s == 0 || n == 0 {
        return vec![0.0; n];
    }
    let active: Vec<u32> = (0..n as u32)
        .filter(|&u| hg.node_degree(u) >= s)
        .collect();
    if active.len() <= 1 {
        return vec![0.0; n];
    }
    let adj = hg.node_s_adjacency_graph(s);
    distance_centrality_active::<true, true, _, _>(&adj, &active)
}

fn connected_components_active<N, E>(g: &Network<N, E>, active: &[bool]) -> Vec<Vec<u32>> {
    let n = g.node_count();
    let offsets = g.csr_offsets();
    let nbrs = g.csr_neighbor_nodes();
    let mut visited = vec![false; n];
    let mut queue = Vec::new();
    let mut components = Vec::new();

    for start in 0..n {
        if !active[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start as u32);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            for &v in &nbrs[offsets[u]..offsets[u + 1]] {
                let vi = v as usize;
                if active[vi] && !visited[vi] {
                    visited[vi] = true;
                    queue.push(v);
                }
            }
        }
        let mut comp = queue.clone();
        comp.sort_unstable();
        components.push(comp);
    }
    components
}

/// Normalized binary-exponent float `mantissa * 2^exp2` for exact Brandes shortest-path counts
/// that never overflow `f64::MAX` even on graphs with `> 2^1024` shortest paths (e.g. deep ladders).
///
/// Invariant: either `ZERO` (`mantissa == 0.0, exp2 == 0`), or `mantissa ∈ [1.0, 2.0)`.
#[derive(Clone, Copy, Debug)]
struct ScaledCount {
    mantissa: f64,
    exp2: i32,
}

impl ScaledCount {
    const ZERO: Self = Self {
        mantissa: 0.0,
        exp2: 0,
    };

    const ONE: Self = Self {
        mantissa: 1.0,
        exp2: 0,
    };

    #[inline]
    fn pow2_normal(e: i32) -> f64 {
        debug_assert!((-1022..=1023).contains(&e));
        f64::from_bits(((1023 + e) as u64) << 52)
    }

    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        if self.mantissa == 0.0 {
            *self = rhs;
            return;
        }
        if rhs.mantissa == 0.0 {
            return;
        }
        let diff = i64::from(rhs.exp2) - i64::from(self.exp2);
        if diff == 0 {
            self.mantissa = (self.mantissa + rhs.mantissa) * 0.5;
            self.exp2 += 1;
        } else if diff > 0 {
            if diff > 54 {
                *self = rhs;
            } else {
                let sum = rhs.mantissa + self.mantissa * Self::pow2_normal(-(diff as i32));
                if sum >= 2.0 {
                    self.mantissa = sum * 0.5;
                    self.exp2 = rhs.exp2 + 1;
                } else {
                    self.mantissa = sum;
                    self.exp2 = rhs.exp2;
                }
            }
        } else {
            let shift = -diff;
            if shift <= 54 {
                let sum = self.mantissa + rhs.mantissa * Self::pow2_normal(-(shift as i32));
                if sum >= 2.0 {
                    self.mantissa = sum * 0.5;
                    self.exp2 += 1;
                } else {
                    self.mantissa = sum;
                }
            }
        }
    }

    /// Exact ratio `self / denom ∈ (0, 1]` for predecessor `self <= denom`
    /// (never overflows or produces `NaN`).
    #[inline]
    fn ratio_to(self, denom: Self) -> f64 {
        let diff = i64::from(self.exp2) - i64::from(denom.exp2);
        let q = self.mantissa / denom.mantissa;
        if diff >= -1022 {
            q * Self::pow2_normal(diff as i32)
        } else if diff >= -1076 {
            (q * Self::pow2_normal(-1022)) * Self::pow2_normal((diff + 1022) as i32)
        } else {
            0.0
        }
    }
}

struct BrandesScratch {
    dist: Vec<u32>,
    sigma: Vec<ScaledCount>,
    delta: Vec<f64>,
    pred_ends: Vec<usize>,
    pred_nodes: Vec<u32>,
    stack: Vec<u32>,
}

impl BrandesScratch {
    fn new(n: usize, offsets: &[usize]) -> Self {
        Self {
            dist: vec![UNVISITED; n],
            sigma: vec![ScaledCount::ZERO; n],
            delta: vec![0.0; n],
            pred_ends: offsets[..n].to_vec(),
            pred_nodes: vec![0u32; offsets[n]],
            stack: Vec::with_capacity(n),
        }
    }

    /// Run Brandes BFS + dependency backpropagation from `src`, invoking `on_delta(node, delta)`
    /// for every visited vertex other than `src`, then cleanly resetting only touched entries.
    fn run_source(
        &mut self,
        offsets: &[usize],
        nbrs: &[u32],
        src: u32,
        mut on_delta: impl FnMut(u32, f64),
    ) {
        let s = src as usize;
        if offsets[s] == offsets[s + 1] {
            return;
        }
        self.stack.clear();
        self.dist[s] = 0;
        self.sigma[s] = ScaledCount::ONE;
        self.stack.push(src);

        let mut head = 0;
        while head < self.stack.len() {
            let v = self.stack[head];
            head += 1;
            let vi = v as usize;
            let dv = self.dist[vi];
            let next_d = dv + 1;
            let sv = self.sigma[vi];

            for &w in &nbrs[offsets[vi]..offsets[vi + 1]] {
                let wi = w as usize;
                let dw = self.dist[wi];
                if dw == UNVISITED {
                    self.dist[wi] = next_d;
                    self.sigma[wi] = sv;
                    let slot = offsets[wi];
                    self.pred_nodes[slot] = v;
                    self.pred_ends[wi] = slot + 1;
                    self.stack.push(w);
                } else if dw == next_d {
                    self.sigma[wi].add_assign(sv);
                    let slot = self.pred_ends[wi];
                    self.pred_nodes[slot] = v;
                    self.pred_ends[wi] = slot + 1;
                }
            }
        }

        // Backpropagate dependencies in strict reverse BFS discovery order.
        for &w in self.stack.iter().rev() {
            let wi = w as usize;
            let sw = self.sigma[wi];
            let dep_w = 1.0 + self.delta[wi];
            let start = offsets[wi];
            let end = self.pred_ends[wi];
            for &v in &self.pred_nodes[start..end] {
                let vi = v as usize;
                self.delta[vi] += self.sigma[vi].ratio_to(sw) * dep_w;
            }
            if w != src {
                let d = self.delta[wi];
                if d != 0.0 {
                    on_delta(w, d);
                }
            }
        }

        // Reset only touched entries so disconnected/sparse components stay O(|C|).
        for &w in &self.stack {
            let wi = w as usize;
            self.dist[wi] = UNVISITED;
            self.sigma[wi] = ScaledCount::ZERO;
            self.delta[wi] = 0.0;
            self.pred_ends[wi] = offsets[wi];
        }
    }
}

fn brandes_active<N, E>(g: &Network<N, E>, active: &[u32]) -> Vec<f64> {
    let n = g.node_count();
    let n_active = active.len();
    let mut scores = vec![0.0f64; n];
    if n_active < 3 || g.edge_count() == 0 {
        return scores;
    }

    let offsets = g.csr_offsets();
    let nbrs = g.csr_neighbor_nodes();

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        const BATCH: usize = 64;
        for chunk in active.chunks(BATCH) {
            // Compute each source's sparse dependency updates in parallel, preserving exact
            // source order so floating-point accumulation is bit-identical to serial execution.
            let batch_updates: Vec<Vec<(u32, f64)>> = chunk
                .par_iter()
                .map_init(
                    || BrandesScratch::new(n, offsets),
                    |scratch, &src| {
                        let mut updates = Vec::new();
                        scratch.run_source(offsets, &nbrs, src, |w, d| updates.push((w, d)));
                        updates
                    },
                )
                .collect();
            for updates in batch_updates {
                for (w, d) in updates {
                    scores[w as usize] += d;
                }
            }
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = BrandesScratch::new(n, offsets);
        for &src in active {
            scratch.run_source(offsets, &nbrs, src, |w, d| {
                scores[w as usize] += d;
            });
        }
    }

    // Undirected Brandes sums each unordered pair twice; normalize by (n_s - 1)(n_s - 2).
    let scale = 1.0 / ((n_active - 1) as f64 * (n_active - 2) as f64);
    for score in &mut scores {
        *score *= scale;
    }
    scores
}

struct BfsScratch {
    dist: Vec<u32>,
    queue: Vec<u32>,
}

impl BfsScratch {
    fn new(n: usize) -> Self {
        Self {
            dist: vec![UNVISITED; n],
            queue: Vec::with_capacity(n),
        }
    }

    fn run_score<const HARMONIC: bool, const NORMALIZED: bool>(
        &mut self,
        offsets: &[usize],
        nbrs: &[u32],
        src: u32,
        n_active: usize,
    ) -> f64 {
        let s = src as usize;
        if offsets[s] == offsets[s + 1] {
            return 0.0;
        }
        self.queue.clear();
        self.dist[s] = 0;
        self.queue.push(src);

        let mut head = 0;
        let mut reachable = 0u64;
        let mut total_dist = 0u64;
        let mut harmonic = 0.0f64;

        while head < self.queue.len() {
            let v = self.queue[head] as usize;
            head += 1;
            let next_d = self.dist[v] + 1;
            let inv_d = if HARMONIC { 1.0 / next_d as f64 } else { 0.0 };
            for &w in &nbrs[offsets[v]..offsets[v + 1]] {
                let wi = w as usize;
                if self.dist[wi] == UNVISITED {
                    self.dist[wi] = next_d;
                    self.queue.push(w);
                    reachable += 1;
                    if HARMONIC {
                        harmonic += inv_d;
                    } else {
                        total_dist += u64::from(next_d);
                    }
                }
            }
        }

        for &w in &self.queue {
            self.dist[w as usize] = UNVISITED;
        }

        if HARMONIC {
            if NORMALIZED {
                if n_active <= 1 {
                    0.0
                } else {
                    harmonic / (n_active - 1) as f64
                }
            } else {
                harmonic
            }
        } else if total_dist == 0 || n_active <= 1 {
            0.0
        } else {
            let r = reachable as f64;
            (r / total_dist as f64) * (r / (n_active - 1) as f64)
        }
    }
}

fn distance_centrality_active<const HARMONIC: bool, const NORMALIZED: bool, N, E>(
    g: &Network<N, E>,
    active: &[u32],
) -> Vec<f64> {
    let n = g.node_count();
    let n_active = active.len();
    let mut scores = vec![0.0f64; n];
    if n_active <= 1 || g.edge_count() == 0 {
        return scores;
    }

    let offsets = g.csr_offsets();
    let nbrs = g.csr_neighbor_nodes();

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let computed: Vec<(u32, f64)> = active
            .par_iter()
            .map_init(
                || BfsScratch::new(n),
                |scratch, &src| {
                    (
                        src,
                        scratch.run_score::<HARMONIC, NORMALIZED>(offsets, &nbrs, src, n_active),
                    )
                },
            )
            .collect();
        for (src, val) in computed {
            scores[src as usize] = val;
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = BfsScratch::new(n);
        for &src in active {
            scores[src as usize] =
                scratch.run_score::<HARMONIC, NORMALIZED>(offsets, &nbrs, src, n_active);
        }
    }

    scores
}
