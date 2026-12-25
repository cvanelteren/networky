//! Exact all-pairs and deduplicated pivot-sparse stress constraint generation
//! plus the exponential SGD cooling schedule.

use super::{StressSgdOptions, select_maxmin_pivots};
use crate::geometry::CompactGraph;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct StressPair {
    pub(super) u: u32,
    pub(super) v: u32,
    pub(super) d: f32,
    /// Fraction of the pairwise adjustment applied to `u` (`0.5` for local/symmetric pairs;
    /// damped to `0.5 * k / N` when `u` is a high-incidence sparse landmark pivot paired with a non-pivot).
    pub(super) u_ratio: f32,
    /// Fraction of the pairwise adjustment applied to `v` (`0.5` for local/symmetric pairs;
    /// damped to `0.5 * k / N` when `v` is a high-incidence sparse landmark pivot paired with a non-pivot).
    pub(super) v_ratio: f32,
}

pub(super) fn build_stress_pairs(
    graph: &CompactGraph,
    options: StressSgdOptions<'_>,
) -> (Vec<StressPair>, bool) {
    let nc = graph.n;
    if nc <= options.exact_threshold {
        // Exact all-pairs BFS.
        #[cfg(feature = "parallel")]
        if nc >= 128 {
            let rows: Vec<Vec<StressPair>> = (0..nc)
                .into_par_iter()
                .map(|s| {
                    let mut dist = Vec::with_capacity(nc);
                    let mut queue = Vec::with_capacity(nc);
                    graph.bfs_distances(s, &mut dist, &mut queue);
                    let mut row = Vec::with_capacity(nc - s - 1);
                    for (t, &d) in dist.iter().enumerate().take(nc).skip(s + 1) {
                        if d > 0 && d != u32::MAX {
                            row.push(StressPair {
                                u: s as u32,
                                v: t as u32,
                                d: d as f32,
                                u_ratio: 0.5,
                                v_ratio: 0.5,
                            });
                        }
                    }
                    row
                })
                .collect();
            let total: usize = rows.iter().map(Vec::len).sum();
            let mut pairs = Vec::with_capacity(total);
            for row in rows {
                pairs.extend(row);
            }
            return (pairs, false);
        }

        let mut pairs = Vec::with_capacity(nc * (nc - 1) / 2);
        let mut dist = Vec::with_capacity(nc);
        let mut queue = Vec::with_capacity(nc);
        for s in 0..nc {
            graph.bfs_distances(s, &mut dist, &mut queue);
            for (t, &d) in dist.iter().enumerate().take(nc).skip(s + 1) {
                if d > 0 && d != u32::MAX {
                    pairs.push(StressPair {
                        u: s as u32,
                        v: t as u32,
                        d: d as f32,
                        u_ratio: 0.5,
                        v_ratio: 0.5,
                    });
                }
            }
        }
        (pairs, false)
    } else {
        // Deduplicated pivot-sparse landmark stress (inspired by Zheng et al. 2019, Section 4.1):
        // - All 1-hop graph edges (symmetric 0.5 / 0.5)
        // - Deterministic 2-hop local repulsion sample (up to 4 distinct pairs per vertex, 0.5 / 0.5)
        // - Maxmin pivots to all vertices with incidence-balanced pivot step `0.5 * k / N`
        //   on the pivot endpoint and `0.5` on the non-pivot endpoint
        // All constraints are canonicalized to unordered pairs `(u < v)` and merged so no pair
        // is emitted multiple times with inflated update frequency; overlapping local or
        // pivot-pivot pairs retain symmetric `(0.5, 0.5)` step ratios.
        let k = options.sparse_pivots.clamp(2, nc);
        let (pivots, dists_col) = select_maxmin_pivots(graph, k, options.seed);
        let pivot_ratio = (0.5 * (k as f64) / (nc as f64)).clamp(1e-4, 0.5) as f32;

        let mut pairs = Vec::with_capacity(graph.endpoints.len() + 4 * nc + k * nc);
        for &(a, b) in &graph.endpoints {
            let (u, v) = if a < b { (a, b) } else { (b, a) };
            pairs.push(StressPair {
                u,
                v,
                d: 1.0,
                u_ratio: 0.5,
                v_ratio: 0.5,
            });
        }

        // Local 2-hop pairs prevent non-adjacent neighbors from collapsing onto each other.
        // Binary search `mid_nbrs` past `u` so high-degree hubs (e.g. star graphs) stay O(N log N).
        for u in 0..nc {
            let u_u32 = u as u32;
            let nbrs = graph.neighbors(u);
            let mut local_seen = [0u32; 4];
            let mut added = 0usize;
            for &mid in nbrs {
                let mid_nbrs = graph.neighbors(mid as usize);
                let start = mid_nbrs.partition_point(|&w| w <= u_u32);
                for &w_u32 in &mid_nbrs[start..] {
                    if !local_seen[..added].contains(&w_u32) && nbrs.binary_search(&w_u32).is_err() {
                        local_seen[added] = w_u32;
                        pairs.push(StressPair {
                            u: u_u32,
                            v: w_u32,
                            d: 2.0,
                            u_ratio: 0.5,
                            v_ratio: 0.5,
                        });
                        added += 1;
                        if added >= 4 {
                            break;
                        }
                    }
                }
                if added >= 4 {
                    break;
                }
            }
        }

        for (j, &p) in pivots.iter().enumerate() {
            let p_u32 = p as u32;
            let col = &dists_col[j * nc..(j + 1) * nc];
            for (v, &d) in col.iter().enumerate().take(nc) {
                if d > 1 && d != u32::MAX {
                    let v_u32 = v as u32;
                    let (lo, hi, u_ratio, v_ratio) = if p_u32 < v_u32 {
                        (p_u32, v_u32, pivot_ratio, 0.5)
                    } else {
                        (v_u32, p_u32, 0.5, pivot_ratio)
                    };
                    pairs.push(StressPair {
                        u: lo,
                        v: hi,
                        d: d as f32,
                        u_ratio,
                        v_ratio,
                    });
                }
            }
        }

        // Canonicalize and merge duplicate unordered pairs `(u < v)` deterministically.
        pairs.sort_unstable_by_key(|p| (u64::from(p.u) << 32) | u64::from(p.v));
        if !pairs.is_empty() {
            let mut write = 0usize;
            for read in 1..pairs.len() {
                let cur = pairs[read];
                if cur.u == pairs[write].u && cur.v == pairs[write].v {
                    pairs[write].d = pairs[write].d.min(cur.d);
                    pairs[write].u_ratio = pairs[write].u_ratio.max(cur.u_ratio);
                    pairs[write].v_ratio = pairs[write].v_ratio.max(cur.v_ratio);
                } else {
                    write += 1;
                    pairs[write] = cur;
                }
            }
            pairs.truncate(write + 1);
        }

        (pairs, true)
    }
}

pub(super) fn sgd_schedule(
    pairs: &[StressPair],
    iterations: usize,
    eps: f64,
    is_sparse: bool,
) -> (f64, f64) {
    let mut w_min = f64::INFINITY;
    let mut w_max = 0.0_f64;
    for pair in pairs {
        let d = f64::from(pair.d);
        let w = 1.0 / (d * d);
        if w < w_min {
            w_min = w;
        }
        if w > w_max {
            w_max = w;
        }
    }
    if !w_min.is_finite() || w_max <= 0.0 {
        return (1.0, 0.0);
    }
    let mut eta_max = 1.0 / w_min;
    if is_sparse {
        // Warm-started sparse landmark SGD uses a gentler initial step to refine
        // PivotMDS without scrambling global structure on epoch 0.
        eta_max = eta_max.min(4.0);
    }
    let eta_min = (eps.clamp(1e-6, 1.0) / w_max).min(eta_max);
    let lambda = if iterations > 1 && eta_max > eta_min {
        (eta_max / eta_min).ln() / ((iterations - 1) as f64)
    } else {
        0.0
    };
    (eta_max, lambda)
}
