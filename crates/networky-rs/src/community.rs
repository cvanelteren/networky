//! Leiden community detection and modularity evaluation.
//!
//! Implements the exact Leiden algorithm (Traag, Waltman & van Eck, *Scientific Reports*
//! 2019) for undirected simple [`Network`] graphs under either Newman–Girvan modularity
//! (Reichardt–Bornholdt configuration model) or the Constant Potts Model (CPM):
//!
//! 1. **Fast local moving**: queue-based greedy node relocation that only re-queues
//!    neighbours outside the moved node's new community.
//! 2. **Partition refinement**: refines each community independently into well-connected
//!    sub-communities via deterministic seeded Boltzmann selection (or greedy selection when
//!    `theta == 0.0`), guaranteeing that every refined sub-community and every final
//!    community induces a connected subgraph.
//! 3. **Graph aggregation**: contracts the refined partition into a weighted super-graph
//!    (preserving internal self-loop weights and parallel-edge sums) while preserving the
//!    unrefined community assignment as the initial partition on the aggregated graph.
//!
//! Outputs are canonically relabeled `0..community_count` in order of first appearance
//! (ascending node ID) and are strictly deterministic for a fixed [`LeidenOptions::seed`].

use crate::{Network, NetworkError};
use std::collections::HashMap;

const EPS: f64 = 1e-12;
const EMPTY_COMMUNITY: u32 = u32::MAX;

/// Quality objective maximized by Leiden community detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommunityObjective {
    /// Newman–Girvan / Reichardt–Bornholdt configuration-model modularity:
    /// `Q = sum_c (e_c / m - resolution * (K_c / (2m))^2)`.
    Modularity,
    /// Constant Potts Model:
    /// `H = sum_c (e_c - resolution * n_c * (n_c - 1) / 2)`.
    Cpm,
}

/// Configuration for [`leiden_with`] and [`leiden_by`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeidenOptions {
    pub objective: CommunityObjective,
    pub resolution: f64,
    pub theta: f64,
    pub max_iterations: usize,
    pub seed: u64,
}

impl Default for LeidenOptions {
    fn default() -> Self {
        Self {
            objective: CommunityObjective::Modularity,
            resolution: 1.0,
            theta: 0.01,
            max_iterations: 20,
            seed: 0,
        }
    }
}

/// Result of Leiden community detection on a [`Network`].
#[derive(Clone, Debug, PartialEq)]
pub struct CommunityPartition {
    /// Community ID for each node (`0..community_count`), canonically ordered by first
    /// appearance in ascending node-ID order.
    pub membership: Vec<u32>,
    /// Number of non-empty communities.
    pub community_count: usize,
    /// Final quality score under the selected [`CommunityObjective`].
    pub quality: f64,
    /// Number of outer Leiden iterations executed.
    pub iterations: usize,
}

/// Detect communities using Leiden with [`LeidenOptions::default`].
pub fn leiden<N, E>(g: &Network<N, E>) -> CommunityPartition {
    leiden_with(g, LeidenOptions::default()).expect("default LeidenOptions are always valid")
}

/// Detect communities on an unweighted graph using explicit [`LeidenOptions`].
pub fn leiden_with<N, E>(
    g: &Network<N, E>,
    options: LeidenOptions,
) -> Result<CommunityPartition, NetworkError> {
    leiden_impl(g, None, options)
}

/// Detect communities on a weighted graph using an explicit non-negative edge-strength
/// extractor and [`LeidenOptions`].
pub fn leiden_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
    options: LeidenOptions,
) -> Result<CommunityPartition, NetworkError> {
    let weights = collect_edge_weights(g, strength)?;
    leiden_impl(g, Some(&weights), options)
}

/// Evaluate Newman–Girvan modularity at the given `resolution` on an unweighted graph.
pub fn modularity<N, E>(
    g: &Network<N, E>,
    membership: &[u32],
    resolution: f64,
) -> Result<f64, NetworkError> {
    modularity_impl(g, None, membership, resolution)
}

/// Evaluate Newman–Girvan modularity at the given `resolution` on a weighted graph.
pub fn modularity_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
    membership: &[u32],
    resolution: f64,
) -> Result<f64, NetworkError> {
    let weights = collect_edge_weights(g, strength)?;
    modularity_impl(g, Some(&weights), membership, resolution)
}

fn collect_edge_weights<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, NetworkError> {
    let mut weights = Vec::with_capacity(g.edge_count());
    let mut total = 0.0;
    for data in g.edges() {
        let w = strength(data);
        if !w.is_finite() || w < 0.0 {
            return Err(NetworkError::InvalidParameter {
                field: "strength",
                reason: "must be finite and non-negative",
            });
        }
        total += w;
        if !total.is_finite() {
            return Err(NetworkError::InvalidParameter {
                field: "strength",
                reason: "sum of edge strengths must remain finite",
            });
        }
        weights.push(w);
    }
    Ok(weights)
}

fn validate_options(options: LeidenOptions) -> Result<(), NetworkError> {
    if !options.resolution.is_finite() || options.resolution < 0.0 {
        return Err(NetworkError::InvalidParameter {
            field: "resolution",
            reason: "must be finite and non-negative",
        });
    }
    if !options.theta.is_finite() || options.theta < 0.0 {
        return Err(NetworkError::InvalidParameter {
            field: "theta",
            reason: "must be finite and non-negative",
        });
    }
    if options.max_iterations == 0 {
        return Err(NetworkError::InvalidParameter {
            field: "max_iterations",
            reason: "must be at least 1",
        });
    }
    Ok(())
}

fn modularity_impl<N, E>(
    g: &Network<N, E>,
    weights: Option<&[f64]>,
    membership: &[u32],
    resolution: f64,
) -> Result<f64, NetworkError> {
    if !resolution.is_finite() || resolution < 0.0 {
        return Err(NetworkError::InvalidParameter {
            field: "resolution",
            reason: "must be finite and non-negative",
        });
    }
    let n = g.node_count();
    if membership.len() != n {
        return Err(NetworkError::InvalidParameter {
            field: "membership",
            reason: "length must match node_count",
        });
    }
    if n == 0 || g.edge_count() == 0 {
        return Ok(0.0);
    }

    let (dense, comm_count) = dense_relabel_arbitrary(membership);
    let mut internal = vec![0.0f64; comm_count];
    let mut comm_deg = vec![0.0f64; comm_count];
    let mut total_weight = 0.0f64;

    for (edge_id, &(u, v)) in g.endpoints().iter().enumerate() {
        let w = weights.map_or(1.0, |ws| ws[edge_id]);
        if w == 0.0 {
            continue;
        }
        total_weight += w;
        let cu = dense[u as usize] as usize;
        let cv = dense[v as usize] as usize;
        comm_deg[cu] += w;
        comm_deg[cv] += w;
        if cu == cv {
            internal[cu] += w;
        }
    }

    if total_weight == 0.0 {
        return Ok(0.0);
    }
    let two_m = 2.0 * total_weight;
    let mut q = 0.0f64;
    for c in 0..comm_count {
        let frac_deg = comm_deg[c] / two_m;
        q += internal[c] / total_weight - resolution * frac_deg * frac_deg;
    }
    Ok(q)
}

fn cpm_quality<N, E>(
    g: &Network<N, E>,
    weights: Option<&[f64]>,
    membership: &[u32],
    comm_count: usize,
    resolution: f64,
) -> f64 {
    let mut internal = vec![0.0f64; comm_count];
    let mut counts = vec![0usize; comm_count];
    for &c in membership {
        counts[c as usize] += 1;
    }
    for (edge_id, &(u, v)) in g.endpoints().iter().enumerate() {
        let w = weights.map_or(1.0, |ws| ws[edge_id]);
        if w == 0.0 {
            continue;
        }
        let cu = membership[u as usize] as usize;
        if cu == membership[v as usize] as usize {
            internal[cu] += w;
        }
    }
    let mut h = 0.0f64;
    for c in 0..comm_count {
        let nc = counts[c] as f64;
        h += internal[c] - resolution * nc * (nc - 1.0) * 0.5;
    }
    h
}

/// Deterministic 64-bit SplitMix64 PRNG (zero external dependencies).
#[derive(Clone, Copy, Debug)]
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

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let n = bound as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % n) as usize;
            }
        }
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Weighted undirected CSR super-graph used across Leiden coarsening levels.
///
/// Each neighbor row holds distinct off-diagonal neighbors `(neighbor_id, weight)` with
/// strictly positive weight. Internal edge weight inside a super-node is tracked in
/// `self_loop_weight`, and `node_size` tracks either total incident strength (for
/// Modularity) or original vertex count (for CPM).
#[derive(Clone)]
struct WeightedGraph {
    offsets: Vec<usize>,
    neighbors: Vec<(u32, f64)>,
    node_size: Vec<f64>,
    self_loop_weight: Vec<f64>,
}

impl WeightedGraph {
    #[inline]
    fn node_count(&self) -> usize {
        self.node_size.len()
    }

    #[inline]
    fn neighbors(&self, u: usize) -> &[(u32, f64)] {
        &self.neighbors[self.offsets[u]..self.offsets[u + 1]]
    }

    fn from_network<N, E>(
        g: &Network<N, E>,
        weights: Option<&[f64]>,
        objective: CommunityObjective,
    ) -> (Self, f64) {
        let n = g.node_count();
        let mut offsets = Vec::with_capacity(n + 1);
        let mut neighbors = Vec::with_capacity(g.edge_count() * 2);
        let mut node_size = vec![0.0f64; n];
        let mut total_edge_weight = 0.0f64;

        offsets.push(0);
        for (u, row) in g.rows().enumerate() {
            let mut deg = 0.0f64;
            for link in row {
                let w = weights.map_or(1.0, |ws| ws[link.edge as usize]);
                if w > 0.0 {
                    neighbors.push((link.node, w));
                    deg += w;
                }
            }
            offsets.push(neighbors.len());
            total_edge_weight += deg;
            node_size[u] = match objective {
                CommunityObjective::Modularity => deg,
                CommunityObjective::Cpm => 1.0,
            };
        }
        // Each undirected edge was summed twice across rows.
        total_edge_weight *= 0.5;

        (
            Self {
                offsets,
                neighbors,
                node_size,
                self_loop_weight: vec![0.0; n],
            },
            total_edge_weight,
        )
    }
}

fn leiden_impl<N, E>(
    g: &Network<N, E>,
    weights: Option<&[f64]>,
    options: LeidenOptions,
) -> Result<CommunityPartition, NetworkError> {
    validate_options(options)?;
    let n = g.node_count();
    if n == 0 {
        return Ok(CommunityPartition {
            membership: Vec::new(),
            community_count: 0,
            quality: 0.0,
            iterations: 0,
        });
    }

    let (base_graph, total_edge_weight) = WeightedGraph::from_network(g, weights, options.objective);
    if total_edge_weight == 0.0 {
        let membership: Vec<u32> = (0..n as u32).collect();
        return Ok(CommunityPartition {
            membership,
            community_count: n,
            quality: 0.0,
            iterations: 0,
        });
    }

    let gamma_eff = match options.objective {
        CommunityObjective::Modularity => options.resolution / (2.0 * total_edge_weight),
        CommunityObjective::Cpm => options.resolution,
    };

    let mut rng = SplitMix64::new(options.seed);
    let mut best_membership: Vec<u32> = (0..n as u32).collect();
    let mut best_comm_count = n;
    let mut best_quality = evaluate_quality(
        g,
        weights,
        &best_membership,
        best_comm_count,
        options.objective,
        options.resolution,
    );
    let mut iterations_run = 0usize;

    for iter in 0..options.max_iterations {
        iterations_run = iter + 1;
        let (candidate, any_move) =
            run_leiden_iteration(&base_graph, &best_membership, gamma_eff, options.theta, &mut rng);
        let (canon, comm_count) = canonical_relabel(&candidate);
        let quality = evaluate_quality(
            g,
            weights,
            &canon,
            comm_count,
            options.objective,
            options.resolution,
        );

        let improved = quality > best_quality + EPS;
        if iter == 0 || quality > best_quality {
            best_membership = canon;
            best_comm_count = comm_count;
            best_quality = quality;
        }
        if !any_move || (iter > 0 && !improved) {
            break;
        }
    }

    Ok(CommunityPartition {
        membership: best_membership,
        community_count: best_comm_count,
        quality: best_quality,
        iterations: iterations_run,
    })
}

fn evaluate_quality<N, E>(
    g: &Network<N, E>,
    weights: Option<&[f64]>,
    membership: &[u32],
    comm_count: usize,
    objective: CommunityObjective,
    resolution: f64,
) -> f64 {
    match objective {
        CommunityObjective::Modularity => {
            modularity_impl(g, weights, membership, resolution).unwrap_or(0.0)
        }
        CommunityObjective::Cpm => cpm_quality(g, weights, membership, comm_count, resolution),
    }
}

/// One full outer Leiden coarsening pass starting from `initial_membership` on `base_graph`.
///
/// Returns `(final_membership, any_move_occurred)`. Every community in `final_membership`
/// is guaranteed to induce a connected subgraph of `base_graph`.
fn run_leiden_iteration(
    base_graph: &WeightedGraph,
    initial_membership: &[u32],
    gamma_eff: f64,
    theta: f64,
    rng: &mut SplitMix64,
) -> (Vec<u32>, bool) {
    let orig_n = base_graph.node_count();
    let mut cur_graph = base_graph.clone();
    let mut cur_comm = initial_membership.to_vec();
    // Maps each original node `0..orig_n` to its current super-node ID in `cur_graph`.
    let mut orig_to_cur: Vec<u32> = (0..orig_n as u32).collect();
    let mut any_move = false;

    loop {
        let moved = move_nodes_fast(&cur_graph, &mut cur_comm, gamma_eff, rng);
        any_move |= moved;

        let (dense_comm, num_comms) = canonical_relabel(&cur_comm);
        cur_comm = dense_comm;

        // Every super-node in `cur_graph` is its own community: converged and connected.
        if num_comms == cur_graph.node_count() {
            let final_membership: Vec<u32> = orig_to_cur
                .iter()
                .map(|&sn| cur_comm[sn as usize])
                .collect();
            return (final_membership, any_move);
        }

        // Signature Leiden refinement: split each community into well-connected
        // sub-communities, each guaranteed to induce a connected subgraph.
        let refined = refine_partition(&cur_graph, &cur_comm, num_comms, gamma_eff, theta, rng);
        let (dense_refined, num_refined) = canonical_relabel(&refined);

        // If refinement left every super-node as a singleton (e.g. disconnected community
        // under gamma == 0), stopping with `dense_refined` guarantees both termination
        // and strict connectedness of every returned community.
        if num_refined == cur_graph.node_count() {
            let final_membership: Vec<u32> = orig_to_cur
                .iter()
                .map(|&sn| dense_refined[sn as usize])
                .collect();
            return (final_membership, any_move);
        }

        // Aggregate `cur_graph` according to `dense_refined`, preserving `cur_comm`
        // as the initial community assignment on the aggregated super-nodes.
        let (next_graph, next_comm) =
            aggregate_graph(&cur_graph, &cur_comm, &dense_refined, num_refined);

        for sn in &mut orig_to_cur {
            *sn = dense_refined[*sn as usize];
        }

        cur_graph = next_graph;
        cur_comm = next_comm;
    }
}

/// Queue-based fast local moving (Traag et al. 2019, `MoveNodesFast`).
///
/// Only re-queues neighbors of a moved node that belong to communities other than the
/// node's new community. Considers moving into an empty community when the node is not
/// already alone in its current community.
fn move_nodes_fast(
    g: &WeightedGraph,
    comm: &mut [u32],
    gamma_eff: f64,
    rng: &mut SplitMix64,
) -> bool {
    let n = g.node_count();
    if n <= 1 {
        return false;
    }

    let mut comm_size = vec![0.0f64; n];
    let mut comm_count = vec![0u32; n];
    for (v, &c) in comm.iter().enumerate() {
        let idx = c as usize;
        comm_size[idx] += g.node_size[v];
        comm_count[idx] += 1;
    }

    let mut empty_comms = Vec::new();
    for (c, &cnt) in comm_count.iter().enumerate() {
        if cnt == 0 {
            empty_comms.push(c as u32);
        }
    }

    // Ring-buffer queue of capacity `n` (each node appears at most once).
    let mut queue: Vec<u32> = (0..n as u32).collect();
    rng.shuffle(&mut queue);
    let mut in_queue = vec![true; n];
    let mut q_head = 0usize;
    let mut q_len = n;

    // Sparse accumulator for edge weights from current node `v` to adjacent communities.
    let mut comm_weight = vec![0.0f64; n];
    let mut touched = Vec::new();
    let mut any_moved = false;

    while q_len > 0 {
        let v_id = queue[q_head];
        q_head += 1;
        if q_head == n {
            q_head = 0;
        }
        q_len -= 1;
        let v = v_id as usize;
        in_queue[v] = false;

        let old_c = comm[v];
        let size_v = g.node_size[v];
        let mut w_to_old = 0.0f64;

        for &(u_id, w) in g.neighbors(v) {
            let c = comm[u_id as usize];
            if c == old_c {
                w_to_old += w;
            } else {
                let c_idx = c as usize;
                if comm_weight[c_idx] == 0.0 {
                    touched.push(c);
                }
                comm_weight[c_idx] += w;
            }
        }

        let old_size_without_v = (comm_size[old_c as usize] - size_v).max(0.0);
        let remove_score = w_to_old - gamma_eff * size_v * old_size_without_v;

        let mut best_c = old_c;
        let mut best_gain = 0.0f64;

        // Consider moving into an empty community if `v` is not already a singleton.
        if comm_count[old_c as usize] > 1 {
            let empty_gain = -remove_score;
            if empty_gain > best_gain + EPS {
                best_gain = empty_gain;
                best_c = EMPTY_COMMUNITY;
            }
        }

        for &c in &touched {
            let c_idx = c as usize;
            let w_c = comm_weight[c_idx];
            comm_weight[c_idx] = 0.0;

            let gain = (w_c - gamma_eff * size_v * comm_size[c_idx]) - remove_score;
            if gain > best_gain + EPS
                || (best_c != old_c
                    && best_c != EMPTY_COMMUNITY
                    && (gain - best_gain).abs() <= EPS
                    && c < best_c)
            {
                best_gain = gain;
                best_c = c;
            }
        }
        touched.clear();

        if best_c != old_c {
            any_moved = true;
            let dest_c = if best_c == EMPTY_COMMUNITY {
                empty_comms
                    .pop()
                    .expect("empty community always exists when comm_count[old_c] > 1")
            } else {
                best_c
            };

            comm[v] = dest_c;
            comm_count[old_c as usize] -= 1;
            if comm_count[old_c as usize] == 0 {
                comm_size[old_c as usize] = 0.0;
                empty_comms.push(old_c);
            } else {
                comm_size[old_c as usize] = old_size_without_v;
            }
            comm_size[dest_c as usize] += size_v;
            comm_count[dest_c as usize] += 1;

            // Re-queue neighbors not in `v`'s new community.
            for &(u_id, _) in g.neighbors(v) {
                let u = u_id as usize;
                if comm[u] != dest_c && !in_queue[u] {
                    in_queue[u] = true;
                    let tail = (q_head + q_len) % n;
                    queue[tail] = u_id;
                    q_len += 1;
                }
            }
        }
    }

    any_moved
}

/// Leiden refinement phase (Traag et al. 2019, `RefinePartition` / `MergeNodesSubset`).
///
/// Refines each community `S` independently from singletons by merging well-connected
/// singleton nodes into well-connected adjacent sub-communities within `S`. Because a
/// singleton only merges across an existing positive-weight edge inside `S`, every
/// refined sub-community is guaranteed to induce a connected subgraph.
fn refine_partition(
    g: &WeightedGraph,
    comm: &[u32],
    num_comms: usize,
    gamma_eff: f64,
    theta: f64,
    rng: &mut SplitMix64,
) -> Vec<u32> {
    let n = g.node_count();

    // Bucket nodes by their parent community `S` in O(n).
    let mut offsets = vec![0usize; num_comms + 1];
    for &c in comm {
        offsets[c as usize + 1] += 1;
    }
    for i in 1..=num_comms {
        offsets[i] += offsets[i - 1];
    }
    let mut cursor = offsets[..num_comms].to_vec();
    let mut bucket_nodes = vec![0u32; n];
    for (v, &c) in comm.iter().enumerate() {
        let pos = cursor[c as usize];
        bucket_nodes[pos] = v as u32;
        cursor[c as usize] = pos + 1;
    }

    // Initially every node is its own singleton refined sub-community.
    let mut refined: Vec<u32> = (0..n as u32).collect();
    let mut ref_size = g.node_size.clone();
    let mut ref_count = vec![1u32; n];
    let mut ref_ext = vec![0.0f64; n];
    let mut node_ext = vec![0.0f64; n];

    let mut w_to_ref = vec![0.0f64; n];
    let mut touched = Vec::new();
    let mut candidates: Vec<(u32, f64, f64)> = Vec::new();

    for s_id in 0..num_comms {
        let start = offsets[s_id];
        let end = offsets[s_id + 1];
        if end - start <= 1 {
            continue;
        }
        let s_u32 = s_id as u32;
        let subset = &mut bucket_nodes[start..end];

        let mut size_s = 0.0f64;
        for &v_id in subset.iter() {
            let v = v_id as usize;
            size_s += g.node_size[v];
            let mut ext = 0.0f64;
            for &(u_id, w) in g.neighbors(v) {
                if comm[u_id as usize] == s_u32 {
                    ext += w;
                }
            }
            node_ext[v] = ext;
            ref_ext[v] = ext;
        }

        rng.shuffle(subset);

        for &v_id in subset.iter() {
            let v = v_id as usize;
            let cur_r = refined[v] as usize;
            // Only merge nodes that are still singletons.
            if ref_count[cur_r] != 1 {
                continue;
            }
            // Must be well-connected to parent community `S` and have positive internal degree.
            let size_v = g.node_size[v];
            let ext_v = node_ext[v];
            if ext_v <= 0.0 || ext_v + EPS < gamma_eff * size_v * (size_s - size_v) {
                continue;
            }

            // Collect edge weights to adjacent refined sub-communities within `S`.
            for &(u_id, w) in g.neighbors(v) {
                if comm[u_id as usize] != s_u32 {
                    continue;
                }
                let r = refined[u_id as usize];
                let r_idx = r as usize;
                if w_to_ref[r_idx] == 0.0 {
                    touched.push(r);
                }
                w_to_ref[r_idx] += w;
            }

            candidates.clear();
            for &r in &touched {
                let r_idx = r as usize;
                let w_vr = w_to_ref[r_idx];
                w_to_ref[r_idx] = 0.0;

                // Target sub-community `r` must be well-connected to `S`.
                let size_r = ref_size[r_idx];
                if ref_ext[r_idx] + EPS < gamma_eff * size_r * (size_s - size_r) {
                    continue;
                }
                let gain = w_vr - gamma_eff * size_v * size_r;
                if gain >= -EPS {
                    candidates.push((r, gain.max(0.0), w_vr));
                }
            }
            touched.clear();

            if candidates.is_empty() {
                continue;
            }

            let chosen_idx = if theta == 0.0 || candidates.len() == 1 {
                let mut best_i = 0usize;
                for i in 1..candidates.len() {
                    let (r_i, g_i, _) = candidates[i];
                    let (r_b, g_b, _) = candidates[best_i];
                    if g_i > g_b + EPS || ((g_i - g_b).abs() <= EPS && r_i < r_b) {
                        best_i = i;
                    }
                }
                best_i
            } else {
                let max_gain = candidates
                    .iter()
                    .map(|&(_, gain, _)| gain)
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut total_prob = 0.0f64;
                for &(_, gain, _) in &candidates {
                    total_prob += ((gain - max_gain) / theta).exp();
                }
                let draw = rng.next_f64() * total_prob;
                let mut acc = 0.0f64;
                let mut picked = candidates.len() - 1;
                for (i, &(_, gain, _)) in candidates.iter().enumerate() {
                    acc += ((gain - max_gain) / theta).exp();
                    if draw < acc {
                        picked = i;
                        break;
                    }
                }
                picked
            };

            let (chosen_r, _, w_vr) = candidates[chosen_idx];
            let chosen_idx_u = chosen_r as usize;
            refined[v] = chosen_r;
            ref_count[cur_r] = 0;
            ref_size[cur_r] = 0.0;
            ref_ext[cur_r] = 0.0;
            ref_count[chosen_idx_u] += 1;
            ref_size[chosen_idx_u] += size_v;
            ref_ext[chosen_idx_u] = (ref_ext[chosen_idx_u] + ext_v - 2.0 * w_vr).max(0.0);
        }
    }

    refined
}

/// Contract `g` by `dense_refined` (`0..num_refined`) while preserving `parent_comm`
/// as the initial community assignment on the aggregated super-nodes.
fn aggregate_graph(
    g: &WeightedGraph,
    parent_comm: &[u32],
    dense_refined: &[u32],
    num_refined: usize,
) -> (WeightedGraph, Vec<u32>) {
    let old_n = g.node_count();

    // Bucket old nodes by their new super-node ID in O(old_n).
    let mut bucket_offsets = vec![0usize; num_refined + 1];
    for &r in dense_refined {
        bucket_offsets[r as usize + 1] += 1;
    }
    for i in 1..=num_refined {
        bucket_offsets[i] += bucket_offsets[i - 1];
    }
    let mut cursor = bucket_offsets[..num_refined].to_vec();
    let mut bucket_nodes = vec![0u32; old_n];
    for (v, &r) in dense_refined.iter().enumerate() {
        let pos = cursor[r as usize];
        bucket_nodes[pos] = v as u32;
        cursor[r as usize] = pos + 1;
    }

    let mut new_offsets = Vec::with_capacity(num_refined + 1);
    let mut new_neighbors = Vec::new();
    let mut new_node_size = vec![0.0f64; num_refined];
    let mut new_self_loop = vec![0.0f64; num_refined];
    let mut next_comm = vec![0u32; num_refined];

    let mut edge_acc = vec![0.0f64; num_refined];
    let mut touched = Vec::new();

    new_offsets.push(0);
    for r in 0..num_refined {
        let start = bucket_offsets[r];
        let end = bucket_offsets[r + 1];
        let members = &bucket_nodes[start..end];
        next_comm[r] = parent_comm[members[0] as usize];

        let r_u32 = r as u32;
        for &v_id in members {
            let v = v_id as usize;
            new_node_size[r] += g.node_size[v];
            new_self_loop[r] += g.self_loop_weight[v];
            for &(u_id, w) in g.neighbors(v) {
                let r_u = dense_refined[u_id as usize];
                if r_u == r_u32 {
                    if v_id < u_id {
                        new_self_loop[r] += w;
                    }
                } else {
                    let r_u_idx = r_u as usize;
                    if edge_acc[r_u_idx] == 0.0 {
                        touched.push(r_u);
                    }
                    edge_acc[r_u_idx] += w;
                }
            }
        }

        touched.sort_unstable();
        for &r_u in &touched {
            let r_u_idx = r_u as usize;
            new_neighbors.push((r_u, edge_acc[r_u_idx]));
            edge_acc[r_u_idx] = 0.0;
        }
        touched.clear();
        new_offsets.push(new_neighbors.len());
    }

    let (dense_next_comm, _) = canonical_relabel(&next_comm);
    (
        WeightedGraph {
            offsets: new_offsets,
            neighbors: new_neighbors,
            node_size: new_node_size,
            self_loop_weight: new_self_loop,
        },
        dense_next_comm,
    )
}

/// Canonically relabel community IDs in `0..n` to `0..count` in order of first appearance.
fn canonical_relabel(labels: &[u32]) -> (Vec<u32>, usize) {
    let n = labels.len();
    let mut map = vec![u32::MAX; n];
    let mut out = Vec::with_capacity(n);
    let mut next_id = 0u32;
    for &c in labels {
        let slot = &mut map[c as usize];
        if *slot == u32::MAX {
            *slot = next_id;
            next_id += 1;
        }
        out.push(*slot);
    }
    (out, next_id as usize)
}

/// Relabel arbitrary `u32` community labels (e.g. caller-supplied to [`modularity`]) to
/// dense `0..count` IDs in order of first appearance.
fn dense_relabel_arbitrary(labels: &[u32]) -> (Vec<u32>, usize) {
    let n = labels.len();
    let max_label = labels.iter().copied().max().unwrap_or(0) as usize;
    if max_label < n {
        return canonical_relabel(labels);
    }
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    let mut next_id = 0u32;
    for &c in labels {
        let mapped = *map.entry(c).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        out.push(mapped);
    }
    (out, next_id as usize)
}
