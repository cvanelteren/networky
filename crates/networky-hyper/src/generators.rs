//! Higher-order structural summary statistics and deterministic synthetic hypergraph
//! generators (zero external dependencies, reproducible across native and `wasm32`).

use crate::{HyperError, Hypergraph, build_hyper_topology, sorted_intersection_at_least};
use std::collections::{BTreeMap, HashSet};

/// Higher-order structural summary of a [`Hypergraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct HyperSummary {
    /// Total number of vertices `n`.
    pub node_count: usize,
    /// Total number of hyperedges `m`.
    pub edge_count: usize,
    /// Number of vertices with degree `0`.
    pub isolated_nodes: usize,
    /// Minimum hyperedge size (`0` when `edge_count == 0`).
    pub min_edge_size: usize,
    /// Maximum hyperedge size (`0` when `edge_count == 0`).
    pub max_edge_size: usize,
    /// Mean hyperedge cardinality (`0.0` when `edge_count == 0`).
    pub mean_edge_size: f64,
    /// Mean vertex degree (`0.0` when `node_count == 0`).
    pub mean_node_degree: f64,
    /// Sorted `(degree, node_count)` histogram for all present vertex degrees.
    pub degree_histogram: Vec<(usize, usize)>,
    /// Sorted `(edge_size, edge_count)` histogram for all present hyperedge sizes.
    pub edge_size_histogram: Vec<(usize, usize)>,
    /// Average local vertex redundancy / clustering coefficient (Latapy–Magnien–Del Vecchio 2008):
    /// fraction of incident hyperedge pairs `(e1, e2)` at node `u` that share at least one
    /// other vertex (`|e1 ∩ e2| >= 2`), averaged over all vertices (`0.0` for nodes of degree `< 2`).
    pub clustering_coefficient: f64,
    /// Hypergraph density: `m / C(n, k)` when `k`-uniform with `1 <= k <= n`, or incidence
    /// matrix fill density `sum(|e|) / (n * m)` for non-uniform hypergraphs (`0.0` if empty).
    pub density: f64,
}

/// Compute higher-order structural summary statistics for `hg`.
pub fn hyper_summary<N, E>(hg: &Hypergraph<N, E>) -> HyperSummary {
    let topo = hg.topology();
    let n = topo.node_count();
    let m = topo.edge_count();

    let mut deg_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut isolated_nodes = 0usize;
    let mut total_deg = 0usize;
    for u in 0..n {
        let d = topo.node_degree(u);
        if d == 0 {
            isolated_nodes += 1;
        }
        total_deg += d;
        *deg_hist.entry(d).or_insert(0) += 1;
    }

    let mut size_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut min_edge_size = usize::MAX;
    let mut max_edge_size = 0usize;
    let mut total_size = 0usize;
    for e in 0..m {
        let sz = topo.edge_size(e);
        min_edge_size = min_edge_size.min(sz);
        max_edge_size = max_edge_size.max(sz);
        total_size += sz;
        *size_hist.entry(sz).or_insert(0) += 1;
    }
    if m == 0 {
        min_edge_size = 0;
    }

    let mean_edge_size = if m > 0 {
        total_size as f64 / m as f64
    } else {
        0.0
    };
    let mean_node_degree = if n > 0 {
        total_deg as f64 / n as f64
    } else {
        0.0
    };

    // Average local vertex redundancy / clustering coefficient.
    let mut red_sum = 0.0f64;
    for u in 0..n {
        let inc = topo.incident_edges(u);
        let d = inc.len();
        if d < 2 {
            continue;
        }
        let mut redundant_pairs = 0usize;
        for i in 0..d {
            let m1 = topo.edge_members(inc[i] as usize);
            if m1.len() < 2 {
                continue;
            }
            for &e2 in &inc[i + 1..] {
                let m2 = topo.edge_members(e2 as usize);
                if sorted_intersection_at_least(m1, m2, 2) {
                    redundant_pairs += 1;
                }
            }
        }
        let total_pairs = d * (d - 1) / 2;
        red_sum += redundant_pairs as f64 / total_pairs as f64;
    }
    let clustering_coefficient = if n > 0 { red_sum / n as f64 } else { 0.0 };

    let density = if n == 0 || m == 0 {
        0.0
    } else if let Some(k) = hg.uniform_order() {
        if k == 0 || k > n {
            0.0
        } else {
            let log_binom = ln_binom(n, k);
            ((m as f64).ln() - log_binom).exp().min(1.0)
        }
    } else {
        total_size as f64 / (n as f64 * m as f64)
    };

    HyperSummary {
        node_count: n,
        edge_count: m,
        isolated_nodes,
        min_edge_size,
        max_edge_size,
        mean_edge_size,
        mean_node_degree,
        degree_histogram: deg_hist.into_iter().collect(),
        edge_size_histogram: size_hist.into_iter().collect(),
        clustering_coefficient,
        density,
    }
}

/// Deterministic higher-order network generator models.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HyperGenerator {
    /// Uniform random `k`-hypergraph with `n` vertices and `m` distinct `k`-hyperedges.
    ErdosRenyiUniform { n: u32, m: usize, k: usize },
    /// Planted-partition uniform hypergraph with `blocks` communities of `block_size` vertices,
    /// `m_in` distinct intra-block `edge_size`-hyperedges per block, and `m_out` distinct
    /// inter-block `edge_size`-hyperedges spanning at least two blocks.
    PlantedPartition {
        blocks: usize,
        block_size: usize,
        edge_size: usize,
        m_in: usize,
        m_out: usize,
    },
    /// Random 2-dimensional simplicial complex `X(n; p_edge, p_tri)` (Costa–Farber / Kahle):
    /// each 2-edge `{u, v}` is included independently with probability `p_edge`, and each
    /// open triangle `{u, v, w}` whose three boundary 2-edges are present is filled as a
    /// 3-hyperedge with probability `p_tri`.
    RandomSimplicial { n: u32, p_edge: f64, p_tri: f64 },
}

/// Generate a deterministic [`Hypergraph`] from `model` and `seed`.
pub fn generate_hypergraph(
    model: HyperGenerator,
    seed: u64,
) -> Result<Hypergraph<(), ()>, HyperError> {
    match model {
        HyperGenerator::ErdosRenyiUniform { n, m, k } => gen_er_uniform(n, m, k, seed),
        HyperGenerator::PlantedPartition {
            blocks,
            block_size,
            edge_size,
            m_in,
            m_out,
        } => gen_planted_partition(blocks, block_size, edge_size, m_in, m_out, seed),
        HyperGenerator::RandomSimplicial { n, p_edge, p_tri } => {
            gen_random_simplicial(n, p_edge, p_tri, seed)
        }
    }
}

fn gen_er_uniform(n: u32, m: usize, k: usize, seed: u64) -> Result<Hypergraph<(), ()>, HyperError> {
    if k == 0 {
        return Err(HyperError::InvalidParameter {
            field: "k",
            reason: "must be at least 1",
        });
    }
    let n_usize = n as usize;
    if k > n_usize && m > 0 {
        return Err(HyperError::InvalidParameter {
            field: "k",
            reason: "cannot exceed node count n",
        });
    }
    if m > u32::MAX as usize {
        return Err(HyperError::TooLarge);
    }
    let max_possible = saturating_binom(n_usize, k);
    if m > max_possible {
        return Err(HyperError::InvalidParameter {
            field: "m",
            reason: "exceeds C(n, k) distinct hyperedges",
        });
    }

    let mut rng = SplitMix64::new(seed);
    let mut chosen: HashSet<Vec<u32>> = HashSet::with_capacity(m);
    let mut edges: Vec<Vec<u32>> = Vec::with_capacity(m);

    if m == max_possible && max_possible > 0 {
        // Complete k-uniform hypergraph fast path (exact lexicographic enumeration).
        let mut cur = Vec::with_capacity(k);
        enumerate_combinations(0, n, k, &mut cur, &mut edges);
    } else {
        while edges.len() < m {
            let subset = sample_k_subset(&mut rng, 0, n, k);
            if chosen.insert(subset.clone()) {
                edges.push(subset);
            }
        }
        edges.sort_unstable();
    }

    build_from_sorted_vecs(n_usize, edges)
}

fn gen_planted_partition(
    blocks: usize,
    block_size: usize,
    edge_size: usize,
    m_in: usize,
    m_out: usize,
    seed: u64,
) -> Result<Hypergraph<(), ()>, HyperError> {
    if blocks == 0 {
        return Err(HyperError::InvalidParameter {
            field: "blocks",
            reason: "must be at least 1",
        });
    }
    if block_size == 0 {
        return Err(HyperError::InvalidParameter {
            field: "block_size",
            reason: "must be at least 1",
        });
    }
    if edge_size < 2 {
        return Err(HyperError::InvalidParameter {
            field: "edge_size",
            reason: "must be at least 2",
        });
    }
    let n = blocks
        .checked_mul(block_size)
        .ok_or(HyperError::TooLarge)?;
    let n_u32 = u32::try_from(n).map_err(|_| HyperError::TooLarge)?;

    let max_in_per_block = saturating_binom(block_size, edge_size);
    if m_in > max_in_per_block {
        return Err(HyperError::InvalidParameter {
            field: "m_in",
            reason: "exceeds C(block_size, edge_size) per block",
        });
    }
    if m_out > 0 && blocks < 2 {
        return Err(HyperError::InvalidParameter {
            field: "m_out",
            reason: "requires at least 2 blocks",
        });
    }
    let total_possible = saturating_binom(n, edge_size);
    let total_in_possible = blocks.saturating_mul(max_in_per_block);
    let max_out_possible = total_possible.saturating_sub(total_in_possible);
    if m_out > max_out_possible {
        return Err(HyperError::InvalidParameter {
            field: "m_out",
            reason: "exceeds number of distinct inter-block hyperedges",
        });
    }

    let total_edges = blocks
        .checked_mul(m_in)
        .and_then(|v| v.checked_add(m_out))
        .ok_or(HyperError::TooLarge)?;
    if total_edges > u32::MAX as usize {
        return Err(HyperError::TooLarge);
    }

    let mut rng = SplitMix64::new(seed);
    let mut chosen: HashSet<Vec<u32>> = HashSet::with_capacity(total_edges);
    let mut edges: Vec<Vec<u32>> = Vec::with_capacity(total_edges);

    for b in 0..blocks {
        let lo = (b * block_size) as u32;
        let hi = ((b + 1) * block_size) as u32;
        if m_in == max_in_per_block && m_in > 0 {
            let mut cur = Vec::with_capacity(edge_size);
            let mut block_edges = Vec::with_capacity(m_in);
            enumerate_combinations(lo, hi, edge_size, &mut cur, &mut block_edges);
            for e in block_edges {
                chosen.insert(e.clone());
                edges.push(e);
            }
        } else {
            let mut added = 0;
            while added < m_in {
                let subset = sample_k_subset(&mut rng, lo, hi, edge_size);
                if chosen.insert(subset.clone()) {
                    edges.push(subset);
                    added += 1;
                }
            }
        }
    }

    let mut added_out = 0;
    while added_out < m_out {
        let subset = sample_k_subset(&mut rng, 0, n_u32, edge_size);
        let first_block = subset[0] as usize / block_size;
        let crosses = subset.iter().any(|&u| (u as usize / block_size) != first_block);
        if crosses && chosen.insert(subset.clone()) {
            edges.push(subset);
            added_out += 1;
        }
    }

    edges.sort_unstable();
    build_from_sorted_vecs(n, edges)
}

fn gen_random_simplicial(
    n: u32,
    p_edge: f64,
    p_tri: f64,
    seed: u64,
) -> Result<Hypergraph<(), ()>, HyperError> {
    if !p_edge.is_finite() || !(0.0..=1.0).contains(&p_edge) {
        return Err(HyperError::InvalidParameter {
            field: "p_edge",
            reason: "must be finite in [0, 1]",
        });
    }
    if !p_tri.is_finite() || !(0.0..=1.0).contains(&p_tri) {
        return Err(HyperError::InvalidParameter {
            field: "p_tri",
            reason: "must be finite in [0, 1]",
        });
    }

    let n_usize = n as usize;
    let mut rng = SplitMix64::new(seed);
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_usize];
    let mut edge_offsets = vec![0usize];
    let mut edge_nodes = Vec::new();

    // Sample 1-simplices (2-edges).
    for u in 0..n {
        for v in (u + 1)..n {
            if p_edge == 1.0 || (p_edge > 0.0 && rng.next_f64() < p_edge) {
                adj[u as usize].push(v);
                edge_nodes.push(u);
                edge_nodes.push(v);
                edge_offsets.push(edge_nodes.len());
            }
        }
    }

    // Enumerate open triangles {u, v, w} via sorted-slice intersection on upper adjacency lists
    // and fill each with probability `p_tri`.
    if p_tri > 0.0 {
        for u in 0..n_usize {
            let nu = &adj[u];
            for i in 0..nu.len() {
                let v = nu[i];
                let nv = &adj[v as usize];
                let mut a = i + 1;
                let mut b = 0;
                while a < nu.len() && b < nv.len() {
                    match nu[a].cmp(&nv[b]) {
                        std::cmp::Ordering::Less => a += 1,
                        std::cmp::Ordering::Greater => b += 1,
                        std::cmp::Ordering::Equal => {
                            let w = nu[a];
                            if p_tri == 1.0 || rng.next_f64() < p_tri {
                                edge_nodes.push(u as u32);
                                edge_nodes.push(v);
                                edge_nodes.push(w);
                                edge_offsets.push(edge_nodes.len());
                            }
                            a += 1;
                            b += 1;
                        }
                    }
                }
            }
        }
    }

    let m = edge_offsets.len() - 1;
    let topology = build_hyper_topology(n_usize, edge_offsets, edge_nodes)?;
    Ok(Hypergraph::from_topology(
        topology,
        vec![(); n_usize],
        vec![(); m],
    ))
}

fn build_from_sorted_vecs(n: usize, edges: Vec<Vec<u32>>) -> Result<Hypergraph<(), ()>, HyperError> {
    let m = edges.len();
    let total: usize = edges.iter().map(Vec::len).sum();
    let mut edge_offsets = Vec::with_capacity(m + 1);
    edge_offsets.push(0);
    let mut edge_nodes = Vec::with_capacity(total);
    for e in edges {
        edge_nodes.extend_from_slice(&e);
        edge_offsets.push(edge_nodes.len());
    }
    let topology = build_hyper_topology(n, edge_offsets, edge_nodes)?;
    Ok(Hypergraph::from_topology(topology, vec![(); n], vec![(); m]))
}

/// Robert Floyd's unbiased O(k) algorithm for sampling a sorted `k`-subset of `lo..hi`.
fn sample_k_subset(rng: &mut SplitMix64, lo: u32, hi: u32, k: usize) -> Vec<u32> {
    let span = (hi - lo) as usize;
    let mut out = Vec::with_capacity(k);
    for j in (span - k)..span {
        let t = (rng.next_u64() as usize) % (j + 1);
        let candidate = lo + t as u32;
        if out.contains(&candidate) {
            out.push(lo + j as u32);
        } else {
            out.push(candidate);
        }
    }
    out.sort_unstable();
    out
}

fn enumerate_combinations(
    start: u32,
    end: u32,
    k: usize,
    cur: &mut Vec<u32>,
    out: &mut Vec<Vec<u32>>,
) {
    if cur.len() == k {
        out.push(cur.clone());
        return;
    }
    let need = k - cur.len();
    if (end - start) as usize >= need {
        for v in start..=(end - need as u32) {
            cur.push(v);
            enumerate_combinations(v + 1, end, k, cur, out);
            cur.pop();
        }
    }
}

fn saturating_binom(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut res: u128 = 1;
    for i in 1..=k {
        res = res.saturating_mul((n - k + i) as u128) / (i as u128);
        if res >= usize::MAX as u128 {
            return usize::MAX;
        }
    }
    res as usize
}

fn ln_binom(n: usize, k: usize) -> f64 {
    let k = k.min(n - k);
    let mut s = 0.0;
    for i in 1..=k {
        s += ((n - k + i) as f64).ln() - (i as f64).ln();
    }
    s
}

/// Deterministic SplitMix64 PRNG.
struct SplitMix64(u64);

impl SplitMix64 {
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

    #[inline]
    fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) using top 53 bits.
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}
