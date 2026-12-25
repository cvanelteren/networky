//! Hypergraph modularity (*Kamiński, Poulin, Prałat, Szufel & Théberge, J. Complex Networks
//! 2019*) and deterministic modularity-maximizing hypergraph community detection.

use crate::{CliqueWeightMode, HyperTopology, Hypergraph};
use networky::{CommunityObjective, LeidenOptions, leiden_by};

const EPS: f64 = 1e-12;

/// Cut-cost weighting scheme for Kamiński et al. (2019) hypergraph modularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperModularityMode {
    /// Strict all-or-nothing weighting: `w(d, j) = 1` iff `j == d`.
    Strict,
    /// Linear strict-majority weighting: `w(d, j) = j / d` for `j > d / 2`, else `0`.
    Linear,
    /// Binary strict-majority weighting: `w(d, j) = 1` for `j > d / 2`, else `0`.
    Majority,
}

/// Configuration for [`hyper_communities`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HyperCommunityOptions {
    /// Hypergraph modularity objective to maximize. Default [`HyperModularityMode::Linear`].
    pub mode: HyperModularityMode,
    /// Maximum number of outer local-moving + refinement + merging passes. Default `20`.
    pub max_iterations: usize,
    /// Deterministic PRNG seed for node visit order and warm-start initialization. Default `0`.
    pub seed: u64,
}

impl Default for HyperCommunityOptions {
    fn default() -> Self {
        Self {
            mode: HyperModularityMode::Linear,
            max_iterations: 20,
            seed: 0,
        }
    }
}

/// Result of hypergraph community detection from [`hyper_communities`].
#[derive(Clone, Debug, PartialEq)]
pub struct HyperPartition {
    /// Community ID for each vertex `0..node_count()`, canonically ordered `0..community_count`
    /// by first appearance in ascending vertex ID order.
    pub membership: Vec<usize>,
    /// Number of non-empty communities.
    pub community_count: usize,
    /// Exact [`hyper_modularity`] score under the chosen [`HyperModularityMode`].
    pub modularity: f64,
    /// Number of outer refinement iterations executed.
    pub iterations: usize,
}

#[inline]
fn edge_weight(mode: HyperModularityMode, d: usize, max_cnt: usize) -> f64 {
    match mode {
        HyperModularityMode::Strict => {
            if max_cnt == d {
                1.0
            } else {
                0.0
            }
        }
        HyperModularityMode::Majority => {
            if max_cnt * 2 > d {
                1.0
            } else {
                0.0
            }
        }
        HyperModularityMode::Linear => {
            if max_cnt * 2 > d {
                max_cnt as f64 / d as f64
            } else {
                0.0
            }
        }
    }
}

/// Precomputed edge-size stratification and log-factorials for exact O(distinct_sizes)
/// configuration null-model evaluation without overflow for arbitrarily large hyperedges.
struct NullModel {
    mode: HyperModularityMode,
    /// Distinct `(edge_size, count_of_edges_of_that_size)` pairs.
    size_counts: Vec<(usize, f64)>,
    ln_fact: Vec<f64>,
    inv_vol: f64,
    total_vol: usize,
    m_f64: f64,
}

impl NullModel {
    fn new(topo: &HyperTopology, mode: HyperModularityMode) -> Self {
        let m = topo.edge_count();
        let max_d = (0..m).map(|e| topo.edge_size(e)).max().unwrap_or(0);
        let mut counts = vec![0usize; max_d + 1];
        let mut total_vol = 0usize;
        for e in 0..m {
            let d = topo.edge_size(e);
            counts[d] += 1;
            total_vol += d;
        }
        let mut size_counts = Vec::new();
        for (d, &c) in counts.iter().enumerate() {
            if c > 0 {
                size_counts.push((d, c as f64));
            }
        }
        let mut ln_fact = vec![0.0; max_d + 1];
        for k in 1..=max_d {
            ln_fact[k] = ln_fact[k - 1] + (k as f64).ln();
        }
        let inv_vol = if total_vol > 0 {
            1.0 / total_vol as f64
        } else {
            0.0
        };
        Self {
            mode,
            size_counts,
            ln_fact,
            inv_vol,
            total_vol,
            m_f64: m as f64,
        }
    }

    /// Unnormalized null-model expectation contribution for a single community of volume `vol`.
    #[inline]
    fn community_null(&self, vol: usize) -> f64 {
        if vol == 0 || self.total_vol == 0 {
            return 0.0;
        }
        if vol >= self.total_vol {
            return self.m_f64;
        }
        let p = vol as f64 * self.inv_vol;
        let q = 1.0 - p;
        let mut total = 0.0;

        match self.mode {
            HyperModularityMode::Strict => {
                for &(d, md) in &self.size_counts {
                    total += md * p.powi(d as i32);
                }
            }
            HyperModularityMode::Majority | HyperModularityMode::Linear => {
                let ln_p = p.ln();
                let ln_q = q.ln();
                let linear = self.mode == HyperModularityMode::Linear;
                for &(d, md) in &self.size_counts {
                    if d == 1 {
                        total += md * p;
                    } else if d == 2 {
                        total += md * (p * p);
                    } else {
                        let start = d / 2 + 1;
                        let ln_df = self.ln_fact[d];
                        let inv_d = 1.0 / d as f64;
                        let mut sum_j = 0.0;
                        for j in start..=d {
                            let prob = if j == d {
                                p.powi(d as i32)
                            } else {
                                (ln_df - self.ln_fact[j] - self.ln_fact[d - j]
                                    + (j as f64) * ln_p
                                    + ((d - j) as f64) * ln_q)
                                    .exp()
                            };
                            let w = if linear { j as f64 * inv_d } else { 1.0 };
                            sum_j += w * prob;
                        }
                        total += md * sum_j;
                    }
                }
            }
        }
        total
    }
}

/// Evaluate Kamiński et al. (2019) hypergraph modularity with exact edge-size-stratified
/// configuration null model.
///
/// On 2-uniform hypergraphs (simple graphs), all three modes (`Strict`, `Linear`, `Majority`)
/// reduce exactly to Newman–Girvan modularity [`networky::modularity`] at resolution `1.0`.
///
/// # Panics
/// Panics if `membership.len() != hg.node_count()`.
pub fn hyper_modularity<N, E>(
    hg: &Hypergraph<N, E>,
    membership: &[usize],
    mode: HyperModularityMode,
) -> f64 {
    let n = hg.node_count();
    assert_eq!(
        membership.len(),
        n,
        "membership length must match node_count"
    );
    let m = hg.edge_count();
    if n == 0 || m == 0 {
        return 0.0;
    }

    let topo = hg.topology();
    let (dense, comm_count) = canonical_relabel(membership);
    let null_model = NullModel::new(topo, mode);

    let mut comm_vol = vec![0usize; comm_count];
    for u in 0..n {
        comm_vol[dense[u]] += topo.node_degree(u);
    }

    let mut edge_sum = 0.0;
    if mode == HyperModularityMode::Strict {
        for e in 0..m {
            let members = topo.edge_members(e);
            let first = dense[members[0] as usize];
            if members[1..].iter().all(|&u| dense[u as usize] == first) {
                edge_sum += 1.0;
            }
        }
    } else {
        let mut counts = vec![0usize; comm_count];
        let mut touched = Vec::new();
        for e in 0..m {
            let members = topo.edge_members(e);
            let d = members.len();
            touched.clear();
            let mut max_cnt = 0usize;
            for &u in members {
                let c = dense[u as usize];
                if counts[c] == 0 {
                    touched.push(c);
                }
                counts[c] += 1;
                if counts[c] > max_cnt {
                    max_cnt = counts[c];
                }
            }
            for &c in &touched {
                counts[c] = 0;
            }
            edge_sum += edge_weight(mode, d, max_cnt);
        }
    }

    let mut null_sum = 0.0;
    for &vol in &comm_vol {
        null_sum += null_model.community_null(vol);
    }

    (edge_sum - null_sum) / m as f64
}

/// Detect hypergraph communities by directly maximizing Kamiński et al. (2019)
/// [`hyper_modularity`] using deterministic Leiden-style local moving, connected-component
/// refinement, and community-pair merging.
pub fn hyper_communities<N, E>(
    hg: &Hypergraph<N, E>,
    options: HyperCommunityOptions,
) -> HyperPartition {
    let n = hg.node_count();
    let m = hg.edge_count();
    if n == 0 {
        return HyperPartition {
            membership: Vec::new(),
            community_count: 0,
            modularity: 0.0,
            iterations: 0,
        };
    }
    if m == 0 {
        return HyperPartition {
            membership: (0..n).collect(),
            community_count: n,
            modularity: 0.0,
            iterations: 0,
        };
    }

    let max_iter = options.max_iterations.max(1);
    let topo = hg.topology();
    let null_model = NullModel::new(topo, options.mode);

    // Candidate 1: warm-start from Leiden on degree-preserving weighted clique expansion,
    // then refine directly under exact hypergraph modularity.
    let clique = hg.weighted_clique_expansion(CliqueWeightMode::InverseOrderMinusOne);
    let leiden_opts = LeidenOptions {
        objective: CommunityObjective::Modularity,
        resolution: 1.0,
        theta: 0.01,
        max_iterations: max_iter,
        seed: options.seed,
    };
    let warm = leiden_by(&clique, |&w| w, leiden_opts)
        .expect("weighted clique expansion has valid non-negative weights");
    let mut cand1: Vec<usize> = warm.membership.into_iter().map(|c| c as usize).collect();
    let iters1 = optimize_partition(topo, &null_model, &mut cand1, max_iter, options.seed);
    let q1 = hyper_modularity(hg, &cand1, options.mode);

    // Candidate 2: direct hypergraph optimization from singletons (with a Linear warm pass
    // first when Strict mode has edges of size >= 3 so singletons can bootstrap cleanly).
    let mut cand2: Vec<usize> = (0..n).collect();
    if options.mode == HyperModularityMode::Strict && hg.max_edge_size() >= 3 {
        let linear_null = NullModel::new(topo, HyperModularityMode::Linear);
        optimize_partition(
            topo,
            &linear_null,
            &mut cand2,
            max_iter,
            options.seed.wrapping_add(1),
        );
    }
    let iters2 = optimize_partition(
        topo,
        &null_model,
        &mut cand2,
        max_iter,
        options.seed.wrapping_add(2),
    );
    let q2 = hyper_modularity(hg, &cand2, options.mode);

    let (best_raw, best_q, best_iters) = if q2 > q1 + EPS {
        (cand2, q2, iters2)
    } else {
        (cand1, q1, iters1)
    };

    // Never return a partition worse than the single-community baseline (Q = 0.0).
    if best_q < -EPS {
        let single = vec![0usize; n];
        let q0 = hyper_modularity(hg, &single, options.mode);
        return HyperPartition {
            membership: single,
            community_count: 1,
            modularity: q0,
            iterations: best_iters,
        };
    }

    let (membership, community_count) = canonical_relabel(&best_raw);
    let modularity = hyper_modularity(hg, &membership, options.mode);
    HyperPartition {
        membership,
        community_count,
        modularity,
        iterations: best_iters,
    }
}

fn optimize_partition(
    topo: &HyperTopology,
    null_model: &NullModel,
    membership: &mut [usize],
    max_iter: usize,
    seed: u64,
) -> usize {
    let mut rng = SplitMix64::new(seed);
    let mut total_iters = 0;

    for iter in 0..max_iter {
        total_iters = iter + 1;
        let moved = local_move_pass(topo, null_model, membership, &mut rng);
        let split = refine_connected_components(topo, membership);
        let merged = merge_adjacent_communities(topo, null_model, membership);
        if !moved && !split && !merged {
            break;
        }
    }
    total_iters
}

/// Queue-based Leiden-style local moving maximizing exact incremental `hyper_modularity`.
fn local_move_pass(
    topo: &HyperTopology,
    null_model: &NullModel,
    membership: &mut [usize],
    rng: &mut SplitMix64,
) -> bool {
    let n = topo.node_count();
    let (dense, mut comm_count) = canonical_relabel(membership);
    membership.copy_from_slice(&dense);

    // Reserve up to n community slots (since moving into an empty slot may create a new ID).
    let max_slots = comm_count.max(n);
    let mut comm_vol = vec![0usize; max_slots];
    let mut comm_size = vec![0usize; max_slots];
    let mut comm_null = vec![0.0f64; max_slots];
    for (u, &c) in membership.iter().enumerate().take(n) {
        comm_vol[c] += topo.node_degree(u);
        comm_size[c] += 1;
    }
    for c in 0..comm_count {
        comm_null[c] = null_model.community_null(comm_vol[c]);
    }
    let mut empty_slots: Vec<usize> = (comm_count..max_slots).rev().collect();

    // Deterministic seeded initial visit order.
    let mut queue: Vec<u32> = (0..n as u32).collect();
    rng.shuffle(&mut queue);
    let mut in_queue = vec![true; n];
    let mut head = 0usize;

    // Preallocated scratch for zero-allocation move evaluation.
    let mut edge_cnt = vec![0usize; max_slots];
    let mut edge_touched = Vec::new();
    let mut extra_delta = vec![0.0f64; max_slots];
    let mut cand_seen = vec![0u32; max_slots];
    let mut cand_list = Vec::new();
    let mut stamp = 0u32;

    let mut any_moved = false;
    let max_visits = n.saturating_mul(16).max(64);
    let mut visits = 0usize;

    while head < queue.len() && visits < max_visits {
        let u_u32 = queue[head];
        head += 1;
        let u = u_u32 as usize;
        in_queue[u] = false;
        visits += 1;

        let du = topo.node_degree(u);
        if du == 0 {
            continue;
        }
        let c_old = membership[u];
        let old_vol = comm_vol[c_old];
        let old_null_delta = null_model.community_null(old_vol - du) - comm_null[c_old];

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            cand_seen.fill(0);
            stamp = 1;
        }
        cand_list.clear();
        let mut base_edge_delta = 0.0f64;

        for &e in topo.incident_edges(u) {
            let members = topo.edge_members(e as usize);
            let d = members.len();
            if d < 2 {
                continue;
            }
            edge_touched.clear();
            let mut top1_cnt = 0usize;
            for &v in members {
                if v == u_u32 {
                    continue;
                }
                let cv = membership[v as usize];
                if edge_cnt[cv] == 0 {
                    edge_touched.push(cv);
                }
                edge_cnt[cv] += 1;
                if edge_cnt[cv] > top1_cnt {
                    top1_cnt = edge_cnt[cv];
                }
            }

            let cnt_old = edge_cnt[c_old];
            let w_cur = edge_weight(null_model.mode, d, top1_cnt.max(cnt_old + 1));
            let w_base = edge_weight(null_model.mode, d, top1_cnt);
            base_edge_delta += w_base - w_cur;

            for &c in &edge_touched {
                let cnt_c = edge_cnt[c];
                edge_cnt[c] = 0;
                if c == c_old {
                    continue;
                }
                if cand_seen[c] != stamp {
                    cand_seen[c] = stamp;
                    extra_delta[c] = 0.0;
                    cand_list.push(c);
                }
                let w_new = edge_weight(null_model.mode, d, top1_cnt.max(cnt_c + 1));
                extra_delta[c] += w_new - w_base;
            }
        }

        // Evaluate all neighboring candidate communities.
        let mut best_c = c_old;
        let mut best_gain = 0.0f64;
        for &c in &cand_list {
            let edge_gain = base_edge_delta + extra_delta[c];
            let new_null_delta = null_model.community_null(comm_vol[c] + du) - comm_null[c];
            let gain = edge_gain - (old_null_delta + new_null_delta);
            if gain > best_gain + EPS || (gain > EPS && (gain - best_gain).abs() <= EPS && c < best_c)
            {
                best_gain = gain;
                best_c = c;
            }
        }

        // Also evaluate isolating `u` into an empty community (if not already alone).
        if comm_size[c_old] > 1
            && let Some(&empty_c) = empty_slots.last()
        {
            let new_null_delta = null_model.community_null(du);
            let gain = base_edge_delta - (old_null_delta + new_null_delta);
            if gain > best_gain + EPS {
                best_c = empty_c;
            }
        }

        if best_c != c_old {
            any_moved = true;
            if comm_size[best_c] == 0 {
                empty_slots.pop();
                if best_c >= comm_count {
                    comm_count = best_c + 1;
                }
            }
            membership[u] = best_c;
            comm_vol[c_old] -= du;
            comm_size[c_old] -= 1;
            comm_null[c_old] = null_model.community_null(comm_vol[c_old]);
            if comm_size[c_old] == 0 {
                empty_slots.push(c_old);
            }

            comm_vol[best_c] += du;
            comm_size[best_c] += 1;
            comm_null[best_c] = null_model.community_null(comm_vol[best_c]);

            // Re-enqueue co-occurring neighbors outside `u`'s new community.
            for &e in topo.incident_edges(u) {
                for &v in topo.edge_members(e as usize) {
                    let vi = v as usize;
                    if membership[vi] != best_c && !in_queue[vi] {
                        in_queue[vi] = true;
                        queue.push(v);
                    }
                }
            }
        }
    }

    any_moved
}

/// Leiden-style refinement: split any disconnected community into its hypergraph-connected
/// components. Splitting disconnected communities loses zero internal hyperedges while
/// reducing the super-additive configuration null penalty.
fn refine_connected_components(topo: &HyperTopology, membership: &mut [usize]) -> bool {
    let n = topo.node_count();
    let (dense, comm_count) = canonical_relabel(membership);
    membership.copy_from_slice(&dense);

    let mut visited = vec![false; n];
    let mut queue = Vec::new();
    let mut new_membership = vec![0usize; n];
    let mut next_comm = 0usize;

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let target_c = membership[start];
        visited[start] = true;
        queue.clear();
        queue.push(start as u32);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            new_membership[u] = next_comm;
            for &e in topo.incident_edges(u) {
                for &v in topo.edge_members(e as usize) {
                    let vi = v as usize;
                    if !visited[vi] && membership[vi] == target_c {
                        visited[vi] = true;
                        queue.push(v);
                    }
                }
            }
        }
        next_comm += 1;
    }

    if next_comm > comm_count {
        membership.copy_from_slice(&new_membership);
        true
    } else {
        false
    }
}

/// Coarse community-level greedy merging: repeatedly merges the highest-gain pair of
/// communities sharing at least one hyperedge until no merge strictly increases modularity.
fn merge_adjacent_communities(
    topo: &HyperTopology,
    null_model: &NullModel,
    membership: &mut [usize],
) -> bool {
    let mut merged_any = false;
    while merge_best_pair_once(topo, null_model, membership) {
        merged_any = true;
    }
    merged_any
}

fn merge_best_pair_once(
    topo: &HyperTopology,
    null_model: &NullModel,
    membership: &mut [usize],
) -> bool {
    let n = topo.node_count();
    let m = topo.edge_count();
    let (dense, comm_count) = canonical_relabel(membership);
    membership.copy_from_slice(&dense);
    if comm_count <= 1 {
        return false;
    }

    let mut comm_vol = vec![0usize; comm_count];
    for u in 0..n {
        comm_vol[membership[u]] += topo.node_degree(u);
    }
    let comm_null: Vec<f64> = comm_vol
        .iter()
        .map(|&v| null_model.community_null(v))
        .collect();

    // Accumulate exact edge-term gain of merging pair (c1, c2) across all hyperedges
    // containing vertices from both c1 and c2.
    let mut pair_edge_gain: std::collections::HashMap<(usize, usize), f64> =
        std::collections::HashMap::new();
    let mut counts = vec![0usize; comm_count];
    let mut touched = Vec::new();

    for e in 0..m {
        let members = topo.edge_members(e);
        let d = members.len();
        if d < 2 {
            continue;
        }
        touched.clear();
        let mut max_cnt = 0usize;
        for &u in members {
            let c = membership[u as usize];
            if counts[c] == 0 {
                touched.push(c);
            }
            counts[c] += 1;
            if counts[c] > max_cnt {
                max_cnt = counts[c];
            }
        }
        if touched.len() >= 2 {
            // Fast skip when no pair merge can improve this hyperedge's weight:
            // - Strict mode requires exactly 2 distinct communities in `e`.
            // - Linear/Majority requires the sum of the two largest counts to exceed d/2.
            let can_improve = if null_model.mode == HyperModularityMode::Strict {
                touched.len() == 2
            } else {
                let mut second_cnt = 0usize;
                let mut saw_max = false;
                for &c in &touched {
                    let k = counts[c];
                    if k == max_cnt && !saw_max {
                        saw_max = true;
                    } else if k > second_cnt {
                        second_cnt = k;
                    }
                }
                (max_cnt + second_cnt) * 2 > d
            };

            if can_improve {
                let w_cur = edge_weight(null_model.mode, d, max_cnt);
                if touched.len() > 1 {
                    touched.sort_unstable();
                }
                for i in 0..touched.len() {
                    let c1 = touched[i];
                    let k1 = counts[c1];
                    for &c2 in &touched[i + 1..] {
                        let combined = k1 + counts[c2];
                        if combined > max_cnt {
                            let w_new = edge_weight(null_model.mode, d, combined);
                            let delta = w_new - w_cur;
                            if delta != 0.0 {
                                *pair_edge_gain.entry((c1, c2)).or_insert(0.0) += delta;
                            }
                        }
                    }
                }
            }
        }
        for &c in &touched {
            counts[c] = 0;
        }
    }

    let mut best_pair: Option<(usize, usize)> = None;
    let mut best_gain = 0.0f64;
    let mut candidates: Vec<((usize, usize), f64)> = pair_edge_gain.into_iter().collect();
    candidates.sort_unstable_by_key(|&(pair, _)| pair);

    for ((c1, c2), edge_gain) in candidates {
        let null_delta =
            null_model.community_null(comm_vol[c1] + comm_vol[c2]) - comm_null[c1] - comm_null[c2];
        let gain = edge_gain - null_delta;
        if gain > best_gain + EPS {
            best_gain = gain;
            best_pair = Some((c1, c2));
        }
    }

    if let Some((c1, c2)) = best_pair {
        for slot in membership.iter_mut() {
            if *slot == c2 {
                *slot = c1;
            }
        }
        true
    } else {
        false
    }
}

fn canonical_relabel(membership: &[usize]) -> (Vec<usize>, usize) {
    let mut map = std::collections::HashMap::new();
    let mut dense = Vec::with_capacity(membership.len());
    let mut next_id = 0usize;
    for &c in membership {
        let id = *map.entry(c).or_insert_with(|| {
            let assigned = next_id;
            next_id += 1;
            assigned
        });
        dense.push(id);
    }
    (dense, next_id)
}

/// Deterministic SplitMix64 PRNG (zero external dependencies).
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

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}
