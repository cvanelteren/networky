//! Collective Influence, LCC dismantling curves, and Onion Decomposition.
//!
//! - [`collective_influence`] and [`collective_influence_dismantle`] implement
//!   Morone & Makse (*Nature* 524, 65–68, 2015) optimal percolation scores and
//!   exact adaptive dismantling with `(radius + 1)`-hop local recomputation.
//! - [`dismantling_curve`] evaluates the exact largest connected component (LCC)
//!   trajectory across an arbitrary node-removal order in `O((n + m) alpha(n))`
//!   time via reverse Union-Find, together with Schneider's robustness index `R`.
//! - [`onion_decomposition`] and [`core_number`] compute exact `k`-core shell
//!   numbers and Hébert-Dufresne et al. (*Sci. Rep.* 6, 31708, 2016) onion
//!   layer depths in `O(n + m)` time and `O(n)` space.
//!
//! Every routine is strictly deterministic and bit-exact across serial and
//! `--features parallel` builds.

use crate::centrality::Error;
use crate::centrality::distance::membership;
use crate::{CompactAdj, Network};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
const PARALLEL_MIN_NODES: usize = 256;

/// Largest connected component (LCC) trajectory and Schneider robustness `R`-index
/// along a node-removal order.
#[derive(Clone, Debug, PartialEq)]
pub struct DismantlingCurve {
    /// Exact LCC node count after removing `0, 1, ..., removal_order.len()` nodes.
    /// Length is `removal_order.len() + 1`.
    pub lcc_sizes: Vec<usize>,
    /// `lcc_sizes[q] as f64 / n as f64` (`0.0` for an empty graph).
    /// Length is `removal_order.len() + 1`.
    pub lcc_fractions: Vec<f64>,
    /// Schneider robustness index `R = (1 / N) * sum_{q = 1..=k} lcc_fractions[q]`,
    /// where `k = removal_order.len()` and `N = g.node_count()` (`0.0` when `N == 0`
    /// or `k == 0`). When `removal_order` removes all `N` nodes, this equals the
    /// full Schneider index `R = (1 / N) * sum_{q = 1..=N} s(q)` in `[0, 0.5)`.
    pub robustness_r: f64,
}

/// Exact `k`-core and onion-layer decomposition of an undirected network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnionDecomposition {
    /// Core number `k` of each node (`0` for isolated nodes).
    pub core: Vec<u32>,
    /// Onion peeling wave of each node (`0` for isolated nodes; 1-core leaves start at `1`).
    pub layer: Vec<u32>,
    /// Maximum core number across all nodes (`0` for empty or edgeless graphs).
    pub max_core: u32,
    /// Maximum onion layer across all nodes (`0` for empty or edgeless graphs).
    pub max_layer: u32,
}

/// Collective Influence `CI_l(i)` at ball radius `radius >= 1` (Morone & Makse, *Nature* 2015).
///
/// For each node `i`, computes:
/// `CI_l(i) = (deg(i) - 1) * sum_{j in partial_ball(i, radius)} (deg(j) - 1)`
/// where `partial_ball(i, radius)` is the set of nodes at exact shortest-path hop
/// distance `radius` from `i`. Nodes with `deg(i) <= 1` score `0`.
///
/// Uses timestamped BFS scratch (zero per-node allocations) and a direct `O(n + m)`
/// neighbour pass for `radius == 1`. Under `--features parallel`, work is partitioned
/// across nodes with bit-exact deterministic output.
///
/// Returns [`Error::InvalidParameter`] when `radius == 0`, and [`Error::Overflow`]
/// if an intermediate sum or product exceeds `u64::MAX`.
pub fn collective_influence<N, E>(g: &Network<N, E>, radius: usize) -> Result<Vec<u64>, Error> {
    if radius == 0 {
        return Err(Error::InvalidParameter("radius must be at least 1"));
    }
    let n = g.node_count();
    if n == 0 {
        return Ok(Vec::new());
    }

    let adj = g.compact_adj();
    let mut scores = vec![0u64; n];

    if radius == 1 {
        #[cfg(feature = "parallel")]
        {
            let workers = rayon::current_num_threads().min(n).max(1);
            if workers > 1 && n >= PARALLEL_MIN_NODES {
                let chunk_size = n.div_ceil(workers);
                scores
                    .par_chunks_mut(chunk_size)
                    .enumerate()
                    .try_for_each(|(chunk_idx, out_chunk)| -> Result<(), Error> {
                        let base = chunk_idx * chunk_size;
                        for (offset, slot) in out_chunk.iter_mut().enumerate() {
                            *slot = node_ci_radius1(&adj, base + offset)?;
                        }
                        Ok(())
                    })?;
                return Ok(scores);
            }
        }
        for (i, slot) in scores.iter_mut().enumerate() {
            *slot = node_ci_radius1(&adj, i)?;
        }
        return Ok(scores);
    }

    #[cfg(feature = "parallel")]
    {
        let workers = rayon::current_num_threads().min(n).max(1);
        if workers > 1 && n >= PARALLEL_MIN_NODES {
            let chunk_size = n.div_ceil(workers);
            scores
                .par_chunks_mut(chunk_size)
                .enumerate()
                .try_for_each(|(chunk_idx, out_chunk)| -> Result<(), Error> {
                    let mut scratch = BfsScratch::new(n);
                    let base = chunk_idx * chunk_size;
                    for (offset, slot) in out_chunk.iter_mut().enumerate() {
                        *slot = node_ci(&adj, base + offset, radius, &mut scratch)?;
                    }
                    Ok(())
                })?;
            return Ok(scores);
        }
    }

    let mut scratch = BfsScratch::new(n);
    for (i, slot) in scores.iter_mut().enumerate() {
        *slot = node_ci(&adj, i, radius, &mut scratch)?;
    }
    Ok(scores)
}

/// Greedy adaptive Collective Influence dismantling order (Morone & Makse, *Nature* 2015).
///
/// Repeatedly removes the remaining node with the largest current `CI_l` score,
/// breaking ties by ascending node ID for strict determinism, and recomputes `CI_l`
/// for all remaining nodes within `radius + 1` hops of the removed node (the exact
/// set whose residual `CI_l` can change). Returns `limit.min(g.node_count())` node IDs.
///
/// Returns [`Error::InvalidParameter`] when `radius == 0`.
pub fn collective_influence_dismantle<N, E>(
    g: &Network<N, E>,
    radius: usize,
    limit: usize,
) -> Result<Vec<u32>, Error> {
    if radius == 0 {
        return Err(Error::InvalidParameter("radius must be at least 1"));
    }
    let n = g.node_count();
    let target = limit.min(n);
    if target == 0 {
        return Ok(Vec::new());
    }

    let mut ci = collective_influence(g, radius)?;
    let adj = g.compact_adj();
    let mut deg: Vec<u32> = (0..n).map(|u| adj.degree(u) as u32).collect();
    let mut removed = vec![false; n];

    let mut heap: BinaryHeap<(u64, Reverse<u32>)> = BinaryHeap::with_capacity(n);
    for (u, &score) in ci.iter().enumerate() {
        heap.push((score, Reverse(u as u32)));
    }

    let mut ball_scratch = BfsScratch::new(n);
    let mut ci_scratch = BfsScratch::new(n);
    let mut affected: Vec<u32> = Vec::new();
    let mut order = Vec::with_capacity(target);
    let recompute_hops = radius.saturating_add(1);

    for _ in 0..target {
        let best = loop {
            let (score, Reverse(u)) = heap
                .pop()
                .expect("every active node has a current entry in the heap");
            let ui = u as usize;
            if !removed[ui] && ci[ui] == score {
                break u;
            }
        };
        order.push(best);
        if order.len() == target {
            break;
        }

        let best_idx = best as usize;
        if deg[best_idx] == 0 {
            removed[best_idx] = true;
            continue;
        }

        // Every active node whose residual CI_l can change lies within (radius + 1)
        // hops of `best` in the pre-removal residual graph.
        collect_residual_ball(
            &adj,
            &removed,
            best,
            recompute_hops,
            &mut ball_scratch,
            &mut affected,
        );

        removed[best_idx] = true;
        deg[best_idx] = 0;
        for &nbr in adj.neighbors(best_idx) {
            let ni = nbr as usize;
            if !removed[ni] {
                deg[ni] -= 1;
            }
        }

        for &w in &affected {
            let wi = w as usize;
            let new_ci = if radius == 1 {
                node_ci_radius1_residual(&adj, &removed, &deg, wi)?
            } else {
                node_ci_residual(&adj, &removed, &deg, wi, radius, &mut ci_scratch)?
            };
            if new_ci != ci[wi] {
                ci[wi] = new_ci;
                heap.push((new_ci, Reverse(w)));
            }
        }
    }

    Ok(order)
}

/// Exact LCC dismantling curve and Schneider robustness `R`-index along `removal_order`.
///
/// Validates that all node IDs in `removal_order` are in bounds and unique, then computes
/// exact LCC sizes after `0, 1, ..., removal_order.len()` removals in `O((n + m) alpha(n))`
/// time via reverse Union-Find (activating surviving nodes first, then re-inserting
/// removed nodes in reverse order).
///
/// Returns [`Error::InvalidParameter`] if any node ID is out of bounds or duplicated.
pub fn dismantling_curve<N, E>(
    g: &Network<N, E>,
    removal_order: &[u32],
) -> Result<DismantlingCurve, Error> {
    let n = g.node_count();
    let in_order = membership(n, removal_order)?;
    let k = removal_order.len();

    if n == 0 {
        return Ok(DismantlingCurve {
            lcc_sizes: vec![0],
            lcc_fractions: vec![0.0],
            robustness_r: 0.0,
        });
    }

    let mut lcc_sizes = vec![0usize; k + 1];
    let mut active = vec![false; n];
    let mut uf = UnionFind::new(n);
    let mut max_comp = 0usize;

    for (u, &removed) in in_order.iter().enumerate() {
        if !removed {
            active[u] = true;
            max_comp = max_comp.max(1);
        }
    }
    for &(u, v) in g.endpoints() {
        let (ui, vi) = (u as usize, v as usize);
        if active[ui] && active[vi] {
            max_comp = max_comp.max(uf.union(ui, vi));
        }
    }
    lcc_sizes[k] = max_comp;

    for step in (0..k).rev() {
        let u = removal_order[step] as usize;
        active[u] = true;
        max_comp = max_comp.max(1);
        for link in g.neighbors(u as u32).unwrap() {
            let v = link.node as usize;
            if active[v] {
                max_comp = max_comp.max(uf.union(u, v));
            }
        }
        lcc_sizes[step] = max_comp;
    }

    let n_f64 = n as f64;
    let lcc_fractions: Vec<f64> = lcc_sizes.iter().map(|&s| s as f64 / n_f64).collect();
    let robustness_r = lcc_fractions[1..].iter().sum::<f64>() / n_f64;

    Ok(DismantlingCurve {
        lcc_sizes,
        lcc_fractions,
        robustness_r,
    })
}

/// Exact `k`-core and onion-layer decomposition (Hébert-Dufresne et al., *Sci. Rep.* 2016).
///
/// Repeatedly peels all remaining nodes with residual degree `<= current_core` in
/// simultaneous waves, incrementing `layer` on each wave and raising `current_core`
/// to the minimum remaining residual degree whenever the current shell is exhausted.
///
/// Convention: isolated nodes receive `core = 0, layer = 0`; 1-core leaves start at
/// `layer = 1`. On graphs without isolated nodes, `layer` matches NetworkX `onion_layers`
/// exactly; `core` matches NetworkX `core_number` on all graphs.
///
/// Runs in strict `O(n + m)` time and `O(n)` auxiliary memory using in-place
/// degree-bucket partitioning.
pub fn onion_decomposition<N, E>(g: &Network<N, E>) -> OnionDecomposition {
    let n = g.node_count();
    if n == 0 {
        return OnionDecomposition {
            core: Vec::new(),
            layer: Vec::new(),
            max_core: 0,
            max_layer: 0,
        };
    }

    let mut deg: Vec<u32> = Vec::with_capacity(n);
    let mut max_deg = 0usize;
    for row in g.rows() {
        let d = row.len();
        if d > max_deg {
            max_deg = d;
        }
        deg.push(d as u32);
    }

    let mut core = vec![0u32; n];
    let mut layer = vec![0u32; n];
    if max_deg == 0 {
        return OnionDecomposition {
            core,
            layer,
            max_core: 0,
            max_layer: 0,
        };
    }

    let mut counts = vec![0usize; max_deg + 2];
    for &d in &deg {
        counts[d as usize + 1] += 1;
    }
    for d in 1..=(max_deg + 1) {
        counts[d] += counts[d - 1];
    }

    let mut bin = counts.clone();
    let mut fill = counts;
    let mut vert = vec![0u32; n];
    let mut pos = vec![0usize; n];
    for (u, &d) in deg.iter().enumerate() {
        let slot = fill[d as usize];
        vert[slot] = u as u32;
        pos[u] = slot;
        fill[d as usize] = slot + 1;
    }

    // Isolates occupy vert[0..bin[1]] and keep core = 0, layer = 0.
    let mut cursor = bin[1];
    let mut current_core = 1usize;
    let mut current_layer = 0u32;

    while cursor < n {
        current_layer += 1;
        let min_d = deg[vert[cursor] as usize] as usize;
        if min_d > current_core {
            current_core = min_d;
        }
        let wave_end = bin[current_core + 1];
        debug_assert!(wave_end > cursor);

        for &u in &vert[cursor..wave_end] {
            let ui = u as usize;
            core[ui] = current_core as u32;
            layer[ui] = current_layer;
        }

        for idx in cursor..wave_end {
            let u = vert[idx];
            for link in g.neighbors(u).unwrap() {
                let w = link.node as usize;
                let pw = pos[w];
                if pw >= wave_end {
                    let dw = deg[w] as usize;
                    if dw > current_core {
                        let start = bin[dw];
                        let first = vert[start] as usize;
                        if first != w {
                            vert[pw] = first as u32;
                            vert[start] = w as u32;
                            pos[first] = pw;
                            pos[w] = start;
                        }
                        bin[dw] = start + 1;
                        deg[w] = (dw - 1) as u32;
                    }
                }
            }
        }

        cursor = wave_end;
    }

    OnionDecomposition {
        core,
        layer,
        max_core: current_core as u32,
        max_layer: current_layer,
    }
}

/// Core number (`k`-core shell index) of every node.
///
/// Equivalent to `onion_decomposition(g).core`, matching NetworkX `core_number`.
pub fn core_number<N, E>(g: &Network<N, E>) -> Vec<u32> {
    onion_decomposition(g).core
}

struct BfsScratch {
    visited: Vec<u32>,
    stamp: u32,
    cur: Vec<u32>,
    next: Vec<u32>,
}

impl BfsScratch {
    fn new(n: usize) -> Self {
        Self {
            visited: vec![0u32; n],
            stamp: 0,
            cur: Vec::new(),
            next: Vec::new(),
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        if self.stamp == u32::MAX {
            self.visited.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        self.stamp
    }
}

#[inline]
fn node_ci_radius1(adj: &CompactAdj<'_>, src: usize) -> Result<u64, Error> {
    let deg_src = adj.degree(src);
    if deg_src <= 1 {
        return Ok(0);
    }
    let mut sum = 0u64;
    for &v in adj.neighbors(src) {
        let dv = adj.degree(v as usize);
        if dv > 1 {
            sum = sum.checked_add((dv - 1) as u64).ok_or(Error::Overflow)?;
        }
    }
    ((deg_src - 1) as u64)
        .checked_mul(sum)
        .ok_or(Error::Overflow)
}

fn node_ci(
    adj: &CompactAdj<'_>,
    src: usize,
    radius: usize,
    scratch: &mut BfsScratch,
) -> Result<u64, Error> {
    let deg_src = adj.degree(src);
    if deg_src <= 1 {
        return Ok(0);
    }
    let stamp = scratch.next_stamp();
    scratch.visited[src] = stamp;
    scratch.cur.clear();
    scratch.cur.push(src as u32);

    for _ in 0..(radius - 1) {
        scratch.next.clear();
        for &u in &scratch.cur {
            for &v in adj.neighbors(u as usize) {
                let vi = v as usize;
                if scratch.visited[vi] != stamp {
                    scratch.visited[vi] = stamp;
                    scratch.next.push(v);
                }
            }
        }
        if scratch.next.is_empty() {
            return Ok(0);
        }
        std::mem::swap(&mut scratch.cur, &mut scratch.next);
    }

    let mut sum = 0u64;
    for &u in &scratch.cur {
        for &v in adj.neighbors(u as usize) {
            let vi = v as usize;
            if scratch.visited[vi] != stamp {
                scratch.visited[vi] = stamp;
                let dv = adj.degree(vi);
                if dv > 1 {
                    sum = sum.checked_add((dv - 1) as u64).ok_or(Error::Overflow)?;
                }
            }
        }
    }

    ((deg_src - 1) as u64)
        .checked_mul(sum)
        .ok_or(Error::Overflow)
}

#[inline]
fn node_ci_radius1_residual(
    adj: &CompactAdj<'_>,
    removed: &[bool],
    deg: &[u32],
    src: usize,
) -> Result<u64, Error> {
    let deg_src = deg[src];
    if deg_src <= 1 {
        return Ok(0);
    }
    let mut sum = 0u64;
    for &v in adj.neighbors(src) {
        let vi = v as usize;
        if !removed[vi] {
            let dv = deg[vi];
            if dv > 1 {
                sum = sum.checked_add((dv - 1) as u64).ok_or(Error::Overflow)?;
            }
        }
    }
    ((deg_src - 1) as u64)
        .checked_mul(sum)
        .ok_or(Error::Overflow)
}

fn node_ci_residual(
    adj: &CompactAdj<'_>,
    removed: &[bool],
    deg: &[u32],
    src: usize,
    radius: usize,
    scratch: &mut BfsScratch,
) -> Result<u64, Error> {
    let deg_src = deg[src];
    if deg_src <= 1 {
        return Ok(0);
    }
    let stamp = scratch.next_stamp();
    scratch.visited[src] = stamp;
    scratch.cur.clear();
    scratch.cur.push(src as u32);

    for _ in 0..(radius - 1) {
        scratch.next.clear();
        for &u in &scratch.cur {
            for &v in adj.neighbors(u as usize) {
                let vi = v as usize;
                if !removed[vi] && scratch.visited[vi] != stamp {
                    scratch.visited[vi] = stamp;
                    scratch.next.push(v);
                }
            }
        }
        if scratch.next.is_empty() {
            return Ok(0);
        }
        std::mem::swap(&mut scratch.cur, &mut scratch.next);
    }

    let mut sum = 0u64;
    for &u in &scratch.cur {
        for &v in adj.neighbors(u as usize) {
            let vi = v as usize;
            if !removed[vi] && scratch.visited[vi] != stamp {
                scratch.visited[vi] = stamp;
                let dv = deg[vi];
                if dv > 1 {
                    sum = sum.checked_add((dv - 1) as u64).ok_or(Error::Overflow)?;
                }
            }
        }
    }

    ((deg_src - 1) as u64)
        .checked_mul(sum)
        .ok_or(Error::Overflow)
}

fn collect_residual_ball(
    adj: &CompactAdj<'_>,
    removed: &[bool],
    src: u32,
    max_hops: usize,
    scratch: &mut BfsScratch,
    out: &mut Vec<u32>,
) {
    out.clear();
    let stamp = scratch.next_stamp();
    scratch.visited[src as usize] = stamp;
    scratch.cur.clear();
    scratch.cur.push(src);

    for _ in 0..max_hops {
        scratch.next.clear();
        for &u in &scratch.cur {
            for &v in adj.neighbors(u as usize) {
                let vi = v as usize;
                if !removed[vi] && scratch.visited[vi] != stamp {
                    scratch.visited[vi] = stamp;
                    scratch.next.push(v);
                    out.push(v);
                }
            }
        }
        if scratch.next.is_empty() {
            break;
        }
        std::mem::swap(&mut scratch.cur, &mut scratch.next);
    }
}

struct UnionFind {
    parent: Vec<u32>,
    size: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            size: vec![1; n],
        }
    }

    #[inline]
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] as usize != x {
            let p = self.parent[x] as usize;
            let gp = self.parent[p];
            self.parent[x] = gp;
            x = gp as usize;
        }
        x
    }

    #[inline]
    fn union(&mut self, a: usize, b: usize) -> usize {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return self.size[ra];
        }
        if self.size[ra] < self.size[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra as u32;
        self.size[ra] += self.size[rb];
        self.size[ra]
    }
}
