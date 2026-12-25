//! Deterministic directed simple-graph generators backed by SplitMix64.

use crate::directed::DiNetwork;
use crate::{Limits, NetworkError, pack_edge, sort_edge_pairs};
use NetworkError::{InvalidParameter, LimitExceeded, TooLarge};
use std::collections::HashSet;
use std::hash::{BuildHasher, Hasher};

/// Deterministic SplitMix64 PRNG for directed graph generation.
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)` with full 53-bit mantissa precision.
    #[inline]
    fn unit(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Uniform integer in `0..bound` (assumes `bound > 0`).
    #[inline]
    fn usize_below(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }
}

#[derive(Clone, Copy, Default)]
struct FastU64BuildHasher;

struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

impl BuildHasher for FastU64BuildHasher {
    type Hasher = FastU64Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastU64Hasher(0)
    }
}

/// Built-in deterministic directed simple-graph generators for [`generate_directed`].
#[derive(Clone, Debug, PartialEq)]
pub enum DiGenerator {
    /// Directed Erdős–Rényi `D(n, p)` where each ordered pair `(u, v)` (`u != v`)
    /// is independently included with probability `p`, sampled in `O(n + m)` time
    /// via geometric edge skipping.
    ErdosRenyi { n: u32, p: f64 },
    /// Random directed acyclic graph on `n` nodes where each forward arc `(u, v)`
    /// (`u < v`) is included independently with probability `p` in `O(n + m)` time.
    RandomDag { n: u32, p: f64 },
    /// Layered multipartite DAG with layer sizes `layers`, where each arc from a
    /// node in layer `k` to a node in layer `k + 1` is included with probability `p`.
    LayeredDag { layers: Vec<u32>, p: f64 },
    /// Directed cycle `0 -> 1 -> ... -> (n - 1) -> 0` (requires `n >= 2`).
    DirectedRing { n: u32 },
    /// Simple directed preferential-attachment network (Bollobás–Borgs–Chayes–Riordan
    /// model adapted to simple directed graphs):
    /// - `alpha`: probability of adding a new node with an arc to an existing node
    ///   chosen proportionally to `in_degree + 0.2`.
    /// - `beta`: probability of adding an arc between existing nodes chosen
    ///   proportionally to `out_degree + 0.2` and `in_degree + 0.2`.
    /// - `gamma`: probability of adding a new node with an arc from an existing node
    ///   chosen proportionally to `out_degree + 0.2`.
    ///
    /// Requires `alpha, beta, gamma >= 0`, `alpha + beta + gamma == 1.0`, and
    /// `alpha + gamma > 0.0`.
    DirectedScaleFree {
        n: u32,
        alpha: f64,
        beta: f64,
        gamma: f64,
    },
}

/// Generate a deterministic simple [`DiNetwork`] using [`Limits::default`].
pub fn generate_directed(kind: DiGenerator, seed: u64) -> Result<DiNetwork<(), ()>, NetworkError> {
    let limits = Limits::default();
    match kind {
        DiGenerator::ErdosRenyi { n, p } => gen_erdos_renyi(n, p, seed, limits),
        DiGenerator::RandomDag { n, p } => gen_random_dag(n, p, seed, limits),
        DiGenerator::LayeredDag { layers, p } => gen_layered_dag(&layers, p, seed, limits),
        DiGenerator::DirectedRing { n } => gen_directed_ring(n, limits),
        DiGenerator::DirectedScaleFree {
            n,
            alpha,
            beta,
            gamma,
        } => gen_scale_free(n, alpha, beta, gamma, seed, limits),
    }
}

fn check_prob(p: f64) -> Result<(), NetworkError> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(InvalidParameter {
            field: "p",
            reason: "must be finite and in 0.0..=1.0",
        });
    }
    Ok(())
}

fn check_limit(resource: &'static str, requested: u64, limit: u64) -> Result<(), NetworkError> {
    if requested > limit {
        return Err(LimitExceeded {
            resource,
            requested,
            limit,
        });
    }
    Ok(())
}

fn try_vec<T>(cap: usize) -> Result<Vec<T>, NetworkError> {
    let mut out = Vec::new();
    out.try_reserve_exact(cap).map_err(|_| TooLarge)?;
    Ok(out)
}

#[inline]
fn geometric_skip(rng: &mut SplitMix64, log_q: f64) -> u64 {
    let u = rng.unit();
    // `u` is in [0, 1 - 2^-53], so `(-u).ln_1p()` is strictly finite and <= 0.
    let raw = (-u).ln_1p() / log_q;
    if raw >= u64::MAX as f64 {
        u64::MAX
    } else {
        raw.floor() as u64
    }
}

fn gen_erdos_renyi(
    n: u32,
    p: f64,
    seed: u64,
    limits: Limits,
) -> Result<DiNetwork<(), ()>, NetworkError> {
    check_limit("node", u64::from(n), u64::from(limits.max_nodes))?;
    check_prob(p)?;
    if n <= 1 || p == 0.0 {
        return DiNetwork::from_sorted_unique_edges(n, Vec::new());
    }
    let n64 = u64::from(n);
    let total_pairs = n64 * (n64 - 1);
    if p == 1.0 {
        check_limit("edge", total_pairs, u64::from(limits.max_edges))?;
        let mut edges = try_vec(usize::try_from(total_pairs).map_err(|_| TooLarge)?)?;
        for u in 0..n {
            for v in 0..n {
                if u != v {
                    edges.push((u, v));
                }
            }
        }
        return DiNetwork::from_sorted_unique_edges(n, edges);
    }

    let log_q = (-p).ln_1p();
    let expected = (total_pairs as f64 * p) as u64;
    let init_cap = expected
        .saturating_add(expected.isqrt().saturating_mul(4))
        .saturating_add(16)
        .min(total_pairs)
        .min(u64::from(limits.max_edges));
    let mut edges = if expected <= u64::from(limits.max_edges) {
        try_vec(usize::try_from(init_cap).map_err(|_| TooLarge)?)?
    } else {
        Vec::new()
    };

    let mut rng = SplitMix64::new(seed);
    let stride = n64 - 1;
    let mut idx = geometric_skip(&mut rng, log_q);
    while idx < total_pairs {
        let u = (idx / stride) as u32;
        let r = (idx % stride) as u32;
        let v = if r < u { r } else { r + 1 };
        check_limit("edge", edges.len() as u64 + 1, u64::from(limits.max_edges))?;
        edges.try_reserve(1).map_err(|_| TooLarge)?;
        edges.push((u, v));
        let skip = geometric_skip(&mut rng, log_q);
        idx = idx.saturating_add(1).saturating_add(skip);
    }
    DiNetwork::from_sorted_unique_edges(n, edges)
}

fn gen_random_dag(
    n: u32,
    p: f64,
    seed: u64,
    limits: Limits,
) -> Result<DiNetwork<(), ()>, NetworkError> {
    check_limit("node", u64::from(n), u64::from(limits.max_nodes))?;
    check_prob(p)?;
    if n <= 1 || p == 0.0 {
        return DiNetwork::from_sorted_unique_edges(n, Vec::new());
    }
    let n64 = u64::from(n);
    let total_pairs = n64 * (n64 - 1) / 2;
    if p == 1.0 {
        check_limit("edge", total_pairs, u64::from(limits.max_edges))?;
        let mut edges = try_vec(usize::try_from(total_pairs).map_err(|_| TooLarge)?)?;
        for u in 0..n {
            for v in (u + 1)..n {
                edges.push((u, v));
            }
        }
        return DiNetwork::from_sorted_unique_edges(n, edges);
    }

    let log_q = (-p).ln_1p();
    let expected = (total_pairs as f64 * p) as u64;
    let init_cap = expected
        .saturating_add(expected.isqrt().saturating_mul(4))
        .saturating_add(16)
        .min(total_pairs)
        .min(u64::from(limits.max_edges));
    let mut edges = if expected <= u64::from(limits.max_edges) {
        try_vec(usize::try_from(init_cap).map_err(|_| TooLarge)?)?
    } else {
        Vec::new()
    };

    let mut rng = SplitMix64::new(seed);
    let mut a = 0u64;
    let mut b = 0u64;
    while a + 1 < n64 {
        let skip = geometric_skip(&mut rng, log_q);
        b = b.saturating_add(1).saturating_add(skip);
        while b >= n64 {
            a += 1;
            if a + 1 >= n64 {
                break;
            }
            b = (b - n64) + (a + 1);
        }
        if a + 1 >= n64 {
            break;
        }
        check_limit("edge", edges.len() as u64 + 1, u64::from(limits.max_edges))?;
        edges.try_reserve(1).map_err(|_| TooLarge)?;
        edges.push((a as u32, b as u32));
    }
    DiNetwork::from_sorted_unique_edges(n, edges)
}

fn gen_layered_dag(
    layers: &[u32],
    p: f64,
    seed: u64,
    limits: Limits,
) -> Result<DiNetwork<(), ()>, NetworkError> {
    check_prob(p)?;
    let mut total_nodes = 0u64;
    let mut offsets = Vec::with_capacity(layers.len() + 1);
    offsets.push(0u32);
    for &sz in layers {
        total_nodes = total_nodes.checked_add(u64::from(sz)).ok_or(TooLarge)?;
        check_limit("node", total_nodes, u64::from(limits.max_nodes))?;
        offsets.push(total_nodes as u32);
    }
    let n = total_nodes as u32;
    if layers.len() < 2 || n <= 1 || p == 0.0 {
        return DiNetwork::from_sorted_unique_edges(n, Vec::new());
    }

    let mut edges = Vec::new();
    let mut rng = SplitMix64::new(seed);
    let log_q = if p < 1.0 { (-p).ln_1p() } else { 0.0 };

    for layer_idx in 0..(layers.len() - 1) {
        let src_start = offsets[layer_idx];
        let src_len = u64::from(layers[layer_idx]);
        let dst_start = offsets[layer_idx + 1];
        let dst_len = u64::from(layers[layer_idx + 1]);
        if src_len == 0 || dst_len == 0 {
            continue;
        }
        let block_pairs = src_len.checked_mul(dst_len).ok_or(TooLarge)?;
        if p == 1.0 {
            check_limit(
                "edge",
                edges.len() as u64 + block_pairs,
                u64::from(limits.max_edges),
            )?;
            edges
                .try_reserve(usize::try_from(block_pairs).map_err(|_| TooLarge)?)
                .map_err(|_| TooLarge)?;
            for u in src_start..(src_start + layers[layer_idx]) {
                for v in dst_start..(dst_start + layers[layer_idx + 1]) {
                    edges.push((u, v));
                }
            }
        } else {
            let mut idx = geometric_skip(&mut rng, log_q);
            while idx < block_pairs {
                let u = src_start + (idx / dst_len) as u32;
                let v = dst_start + (idx % dst_len) as u32;
                check_limit("edge", edges.len() as u64 + 1, u64::from(limits.max_edges))?;
                edges.try_reserve(1).map_err(|_| TooLarge)?;
                edges.push((u, v));
                let skip = geometric_skip(&mut rng, log_q);
                idx = idx.saturating_add(1).saturating_add(skip);
            }
        }
    }

    DiNetwork::from_sorted_unique_edges(n, edges)
}

fn gen_directed_ring(n: u32, limits: Limits) -> Result<DiNetwork<(), ()>, NetworkError> {
    if n < 2 {
        return Err(InvalidParameter {
            field: "n",
            reason: "must be at least 2",
        });
    }
    check_limit("node", u64::from(n), u64::from(limits.max_nodes))?;
    check_limit("edge", u64::from(n), u64::from(limits.max_edges))?;
    let mut edges = try_vec(n as usize)?;
    for u in 0..(n - 1) {
        edges.push((u, u + 1));
    }
    edges.push((n - 1, 0));
    DiNetwork::from_sorted_unique_edges(n, edges)
}

fn gen_scale_free(
    n: u32,
    alpha: f64,
    beta: f64,
    gamma: f64,
    seed: u64,
    limits: Limits,
) -> Result<DiNetwork<(), ()>, NetworkError> {
    check_limit("node", u64::from(n), u64::from(limits.max_nodes))?;
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(InvalidParameter {
            field: "alpha",
            reason: "must be finite and non-negative",
        });
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err(InvalidParameter {
            field: "beta",
            reason: "must be finite and non-negative",
        });
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return Err(InvalidParameter {
            field: "gamma",
            reason: "must be finite and non-negative",
        });
    }
    let sum = alpha + beta + gamma;
    if !sum.is_finite() || (sum - 1.0).abs() > 1e-9 {
        return Err(InvalidParameter {
            field: "alpha + beta + gamma",
            reason: "must sum to 1.0",
        });
    }
    if alpha + gamma <= 0.0 {
        return Err(InvalidParameter {
            field: "alpha + gamma",
            reason: "must be positive so new nodes are added",
        });
    }
    if n <= 1 {
        return DiNetwork::from_sorted_unique_edges(n, Vec::new());
    }
    if n == 2 {
        return DiNetwork::from_sorted_unique_edges(2, vec![(0, 1)]);
    }

    const DELTA_IN: f64 = 0.2;
    const DELTA_OUT: f64 = 0.2;

    let mut rng = SplitMix64::new(seed);
    let mut seen: HashSet<u64, FastU64BuildHasher> = HashSet::with_hasher(FastU64BuildHasher);
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut out_stubs: Vec<u32> = Vec::new();
    let mut in_stubs: Vec<u32> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn push_arc(
        u: u32,
        v: u32,
        seen: &mut HashSet<u64, FastU64BuildHasher>,
        edges: &mut Vec<(u32, u32)>,
        out_stubs: &mut Vec<u32>,
        in_stubs: &mut Vec<u32>,
        max_edges: u32,
    ) -> Result<bool, NetworkError> {
        if u == v {
            return Ok(false);
        }
        let key = pack_edge(u, v);
        if !seen.insert(key) {
            return Ok(false);
        }
        check_limit("edge", edges.len() as u64 + 1, u64::from(max_edges))?;
        edges.try_reserve(1).map_err(|_| TooLarge)?;
        edges.push((u, v));
        out_stubs.push(u);
        in_stubs.push(v);
        Ok(true)
    }

    // Seed with a 3-cycle so every initial node has in_degree = 1, out_degree = 1.
    push_arc(0, 1, &mut seen, &mut edges, &mut out_stubs, &mut in_stubs, limits.max_edges)?;
    push_arc(1, 2, &mut seen, &mut edges, &mut out_stubs, &mut in_stubs, limits.max_edges)?;
    push_arc(2, 0, &mut seen, &mut edges, &mut out_stubs, &mut in_stubs, limits.max_edges)?;

    let mut cur_n = 3u32;
    let pick_node = |rng: &mut SplitMix64, stubs: &[u32], cur_n: u32, delta: f64| -> u32 {
        let total_deg = stubs.len() as f64;
        let total_weight = total_deg + f64::from(cur_n) * delta;
        if total_deg > 0.0 && rng.unit() * total_weight < total_deg {
            stubs[rng.usize_below(stubs.len())]
        } else {
            rng.usize_below(cur_n as usize) as u32
        }
    };

    while cur_n < n {
        let r = rng.unit();
        if r < alpha {
            let v = cur_n;
            let w = pick_node(&mut rng, &in_stubs, cur_n, DELTA_IN);
            cur_n += 1;
            push_arc(v, w, &mut seen, &mut edges, &mut out_stubs, &mut in_stubs, limits.max_edges)?;
        } else if r < alpha + beta {
            // Bounded attempts so small dense prefixes cannot stall.
            for _ in 0..8 {
                let u = pick_node(&mut rng, &out_stubs, cur_n, DELTA_OUT);
                let w = pick_node(&mut rng, &in_stubs, cur_n, DELTA_IN);
                if push_arc(
                    u,
                    w,
                    &mut seen,
                    &mut edges,
                    &mut out_stubs,
                    &mut in_stubs,
                    limits.max_edges,
                )? {
                    break;
                }
            }
        } else {
            let w = cur_n;
            let u = pick_node(&mut rng, &out_stubs, cur_n, DELTA_OUT);
            cur_n += 1;
            push_arc(u, w, &mut seen, &mut edges, &mut out_stubs, &mut in_stubs, limits.max_edges)?;
        }
    }

    sort_edge_pairs(n as usize, &mut edges);
    DiNetwork::from_sorted_unique_edges(n, edges)
}
