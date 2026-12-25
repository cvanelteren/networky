//! Directed closeness and harmonic centralities (64-lane bit-parallel MS-BFS).

use super::*;

/// Directed closeness centrality using **inward** shortest-path distances
/// (`d(u, v)` into `v`) with Wasserman–Faust scaling, matching NetworkX 3.5
/// default `nx.closeness_centrality(DG)`.
pub fn directed_closeness<N, E>(g: &DiNetwork<N, E>) -> Vec<f64> {
    if g.node_count() <= 1 || g.edge_count() == 0 {
        return vec![0.0; g.node_count()];
    }
    let adj = g.topology().compact_in_adj();
    di_hop_scores::<false>(&adj)
}

/// Directed closeness centrality using **outward** shortest-path distances
/// (`d(u, v)` from `u`) with Wasserman–Faust scaling, matching NetworkX 3.5
/// `nx.closeness_centrality(DG.reverse())`.
pub fn directed_closeness_outward<N, E>(g: &DiNetwork<N, E>) -> Vec<f64> {
    if g.node_count() <= 1 || g.edge_count() == 0 {
        return vec![0.0; g.node_count()];
    }
    let adj = g.topology().compact_out_adj();
    di_hop_scores::<false>(&adj)
}

/// Directed harmonic centrality using **inward** shortest-path distances
/// (`sum_{v != u} 1 / d(v, u)`), matching NetworkX 3.5 `nx.harmonic_centrality(DG)`.
pub fn directed_harmonic_hops<N, E>(g: &DiNetwork<N, E>) -> Vec<f64> {
    if g.node_count() <= 1 || g.edge_count() == 0 {
        return vec![0.0; g.node_count()];
    }
    let adj = g.topology().compact_in_adj();
    di_hop_scores::<true>(&adj)
}

/// Directed harmonic centrality using **outward** shortest-path distances
/// (`sum_{v != u} 1 / d(u, v)`), matching NetworkX 3.5
/// `nx.harmonic_centrality(DG.reverse())`.
pub fn directed_harmonic_outward_hops<N, E>(g: &DiNetwork<N, E>) -> Vec<f64> {
    if g.node_count() <= 1 || g.edge_count() == 0 {
        return vec![0.0; g.node_count()];
    }
    let adj = g.topology().compact_out_adj();
    di_hop_scores::<true>(&adj)
}

/// 64-lane bit-parallel MS-BFS scratch for closeness and harmonic centrality.
struct DiMsBfsScratch {
    visited: Vec<u64>,
    frontier: Vec<u64>,
    next_frontier: Vec<u64>,
    active: Vec<u32>,
    next_active: Vec<u32>,
}

impl DiMsBfsScratch {
    fn new(n: usize) -> Self {
        Self {
            visited: vec![0u64; n],
            frontier: vec![0u64; n],
            next_frontier: vec![0u64; n],
            active: Vec::with_capacity(n),
            next_active: Vec::with_capacity(n),
        }
    }

    fn run_batch<const HARMONIC: bool>(
        &mut self,
        adj: &CompactDiAdj<'_>,
        base: usize,
        scores_out: &mut [f64],
    ) {
        let n = adj.node_count();
        let width = scores_out.len();
        debug_assert!(width <= 64);

        self.visited.fill(0);
        self.active.clear();
        for lane in 0..width {
            let s = base + lane;
            if adj.degree(s) > 0 {
                let bit = 1u64 << lane;
                self.visited[s] = bit;
                self.frontier[s] = bit;
                self.active.push(s as u32);
            }
        }
        if self.active.is_empty() {
            return;
        }

        let mut reached = [0u64; 64];
        let mut total_dist = [0u64; 64];
        let mut lane_counts = [0u32; 64];
        let mut d = 0u64;

        while !self.active.is_empty() {
            d += 1;
            self.next_active.clear();
            for &u_u32 in &self.active {
                let u = u_u32 as usize;
                let bits = self.frontier[u];
                self.frontier[u] = 0;
                for &v_u32 in adj.neighbors(u) {
                    let v = v_u32 as usize;
                    let newly = bits & !self.visited[v];
                    if newly != 0 {
                        if self.next_frontier[v] == 0 {
                            self.next_active.push(v_u32);
                        }
                        self.next_frontier[v] |= newly;
                        self.visited[v] |= newly;
                    }
                }
            }

            if self.next_active.is_empty() {
                break;
            }

            let mut touched_lanes = 0u64;
            for &v_u32 in &self.next_active {
                let mut mask = self.next_frontier[v_u32 as usize];
                touched_lanes |= mask;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    lane_counts[lane] += 1;
                }
            }

            let recip = if HARMONIC { 1.0 / d as f64 } else { 0.0 };
            while touched_lanes != 0 {
                let lane = touched_lanes.trailing_zeros() as usize;
                touched_lanes &= touched_lanes - 1;
                let count = lane_counts[lane];
                lane_counts[lane] = 0;
                if HARMONIC {
                    for _ in 0..count {
                        scores_out[lane] += recip;
                    }
                } else {
                    reached[lane] += u64::from(count);
                    total_dist[lane] += u64::from(count) * d;
                }
            }

            std::mem::swap(&mut self.frontier, &mut self.next_frontier);
            std::mem::swap(&mut self.active, &mut self.next_active);
        }

        if !HARMONIC {
            let denom_n = (n - 1) as f64;
            for lane in 0..width {
                let tot = total_dist[lane];
                if tot > 0 {
                    let r = reached[lane] as f64;
                    scores_out[lane] = (r / tot as f64) * (r / denom_n);
                }
            }
        }
    }
}

fn di_hop_scores<const HARMONIC: bool>(adj: &CompactDiAdj<'_>) -> Vec<f64> {
    let n = adj.node_count();
    let mut scores = vec![0.0f64; n];

    #[cfg(feature = "parallel")]
    {
        if n > 64 && rayon::current_num_threads() > 1 {
            scores
                .par_chunks_mut(64)
                .enumerate()
                .for_each_init(
                    || DiMsBfsScratch::new(n),
                    |scratch, (chunk_idx, out)| {
                        scratch.run_batch::<HARMONIC>(adj, chunk_idx * 64, out);
                    },
                );
            return scores;
        }
    }

    let mut scratch = DiMsBfsScratch::new(n);
    for (chunk_idx, out) in scores.chunks_mut(64).enumerate() {
        scratch.run_batch::<HARMONIC>(adj, chunk_idx * 64, out);
    }
    scores
}
