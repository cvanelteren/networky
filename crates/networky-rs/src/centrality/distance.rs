//! Shortest-path scratch space is reused across sources, including in
//! disconnected networks. Costs and the finite-distance sentinel never collide.
//! A simple path with an extra edge fits in u64 even at both u32 limits.
use crate::centrality::{Error, forest};
use crate::{Neighbor, Network};
use std::{cmp::Reverse, collections::BinaryHeap};

pub(crate) fn costs<E>(edges: &[E], cost: impl Fn(&E) -> u32) -> Result<Vec<u32>, Error> {
    edges
        .iter()
        .enumerate()
        .map(|(i, e)| match cost(e) {
            0 => Err(Error::ZeroDistance(i as u32)),
            c => Ok(c),
        })
        .collect()
}

pub(crate) fn membership(n: usize, ids: &[u32]) -> Result<Vec<bool>, Error> {
    let mut mask = vec![false; n];
    for &id in ids {
        let slot = mask
            .get_mut(id as usize)
            .ok_or(Error::InvalidParameter("node ID outside network"))?;
        if *slot {
            return Err(Error::InvalidParameter("duplicate node ID"));
        }
        *slot = true;
    }
    Ok(mask)
}

/// Fixed-size CSR slots sized by degree. Every shortest-path predecessor
/// must be a neighbour. A better Dijkstra candidate resets just the affected
/// row, and tied candidates append without allocation.
pub(crate) struct Predecessors {
    starts: Vec<usize>,
    ends: Vec<usize>,
    links: Vec<Neighbor>,
}

impl Predecessors {
    pub fn new<N, E>(g: &Network<N, E>) -> Self {
        let mut starts = Vec::with_capacity(g.node_count());
        let mut total = 0;
        for row in g.rows() {
            starts.push(total);
            total += row.len();
        }
        Self {
            ends: starts.clone(),
            starts,
            links: vec![Neighbor { node: 0, edge: 0 }; total],
        }
    }
    pub fn row(&self, v: usize) -> &[Neighbor] {
        &self.links[self.starts[v]..self.ends[v]]
    }
    #[inline]
    fn record(&mut self, v: usize, u: usize, edge: u32, first: bool) {
        let next = if first { self.starts[v] } else { self.ends[v] };
        self.links[next] = Neighbor {
            node: u as u32,
            edge,
        };
        self.ends[v] = next + 1;
    }
}

/// Dial's circular queue for small integer lengths. At distance d every
/// outstanding entry is in [d, d + max_cost], so no two live distances
/// collide. Larger costs use a binary heap to avoid scanning long empty gaps.
enum Frontier {
    Heap(BinaryHeap<Reverse<(u64, usize)>>),
    Buckets {
        bins: Vec<Vec<usize>>,
        distance: u64,
        len: usize,
    },
}

impl Frontier {
    fn new(lengths: Option<&[u32]>) -> Self {
        if let Some(max) = lengths.and_then(|c| c.iter().max())
            && *max <= 32
        {
            Self::Buckets {
                bins: vec![Vec::new(); *max as usize + 1],
                distance: 0,
                len: 0,
            }
        } else {
            Self::Heap(BinaryHeap::new())
        }
    }

    fn push(&mut self, d: u64, u: usize) {
        match self {
            Self::Heap(heap) => heap.push(Reverse((d, u))),
            Self::Buckets {
                bins,
                distance,
                len,
            } => {
                if d == 0 {
                    *distance = 0;
                }
                let slot = (d % bins.len() as u64) as usize;
                bins[slot].push(u);
                *len += 1;
            }
        }
    }

    fn pop(&mut self) -> Option<(u64, usize)> {
        match self {
            Self::Heap(heap) => heap.pop().map(|x| x.0),
            Self::Buckets {
                bins,
                distance,
                len,
            } => {
                if *len == 0 {
                    return None;
                }
                *len -= 1;
                loop {
                    let slot = (*distance % bins.len() as u64) as usize;
                    if let Some(u) = bins[slot].pop() {
                        return Some((*distance, u));
                    }
                    *distance += 1;
                }
            }
        }
    }
}

pub(crate) struct Search<'a> {
    pub distance: Vec<u64>,
    pub order: Vec<usize>,
    pub paths: Vec<f64>,
    frontier: Frontier,
    lengths: Option<&'a [u32]>,
}

impl<'a> Search<'a> {
    pub fn new(n: usize, count: bool, lengths: Option<&'a [u32]>) -> Self {
        Self {
            distance: vec![u64::MAX; n],
            order: Vec::with_capacity(n),
            paths: if count { vec![0.0; n] } else { Vec::new() },
            frontier: Frontier::new(lengths),
            lengths,
        }
    }

    /// The initial nodes must be distinct and in range. Sources in one call
    /// start at distance zero together, as in group closeness.
    pub fn run<const COUNT: bool, N, E>(&mut self, g: &Network<N, E>, sources: &[u32]) {
        self.traverse::<COUNT, _, _>(g, sources, None);
    }

    pub fn traverse<const COUNT: bool, N, E>(
        &mut self,
        g: &Network<N, E>,
        sources: &[u32],
        mut pred: Option<&mut Predecessors>,
    ) {
        let lengths = self.lengths;
        if self.order.len() > self.distance.len() / 4 {
            self.distance.fill(u64::MAX);
        } else {
            for &i in &self.order {
                self.distance[i] = u64::MAX;
            }
        }
        self.order.clear();
        for &source in sources {
            let s = source as usize;
            self.distance[s] = 0;
            if COUNT {
                self.paths[s] = 1.0;
            }
            if lengths.is_some() {
                self.frontier.push(0, s);
            } else {
                self.order.push(s);
            }
        }
        if let Some(lengths) = lengths {
            while let Some((d, u)) = self.frontier.pop() {
                if self.distance[u] != d {
                    continue;
                }
                self.order.push(u);
                for link in g.neighbors(u as u32).unwrap() {
                    let v = link.node as usize;
                    let candidate = d + u64::from(lengths[link.edge as usize]);
                    if candidate < self.distance[v] {
                        self.distance[v] = candidate;
                        if COUNT {
                            self.paths[v] = self.paths[u];
                        }
                        if let Some(p) = &mut pred {
                            p.record(v, u, link.edge, true);
                        }
                        self.frontier.push(candidate, v);
                    } else if candidate == self.distance[v] {
                        if COUNT {
                            self.paths[v] += self.paths[u];
                        }
                        if let Some(p) = &mut pred {
                            p.record(v, u, link.edge, false);
                        }
                    }
                }
            }
        } else {
            let mut head = 0;
            while head < self.order.len() {
                let u = self.order[head];
                head += 1;
                let next = self.distance[u] + 1;
                for link in g.neighbors(u as u32).unwrap() {
                    let v = link.node as usize;
                    if self.distance[v] == u64::MAX {
                        self.distance[v] = next;
                        self.order.push(v);
                        if let Some(p) = &mut pred {
                            p.record(v, u, link.edge, true);
                        }
                        if COUNT {
                            self.paths[v] = self.paths[u];
                        }
                    } else if self.distance[v] == next {
                        if COUNT {
                            self.paths[v] += self.paths[u];
                        }
                        if let Some(p) = &mut pred {
                            p.record(v, u, link.edge, false);
                        }
                    }
                }
            }
        }
    }
}

/// Reciprocal mean hop distance among reachable peers, multiplied by the
/// fraction reachable (Wasserman–Faust). Isolates score zero.
pub fn closeness<N, E>(g: &Network<N, E>) -> Vec<f64> {
    hop_scores::<false, _, _>(g, &mut [])
}

/// Raw sum of reciprocal hop distances to reachable peers.
pub fn harmonic_hops<N, E>(g: &Network<N, E>) -> Vec<f64> {
    hop_scores::<true, _, _>(g, &mut [])
}

/// No distance array is needed when all neighbours in a frontier have equal
/// distance. Uses 64-source bit-parallel multi-source BFS (MS-BFS) over a
/// compact `u32` adjacency for medium/large graphs while preserving bit-for-bit
/// identical distance totals and left-to-right harmonic summation order.
pub(crate) fn hop_scores<const HARMONIC: bool, N, E>(
    g: &Network<N, E>,
    totals: &mut [u64],
) -> Vec<f64> {
    let n = g.node_count();
    if !HARMONIC
        && let Some(scores) = forest::scores_into(g, forest::Score::Closeness(None), totals)
    {
        return scores;
    }
    if n == 0 || g.edge_count() == 0 {
        return vec![0.0; n];
    }
    if n >= 32 {
        return hop_scores_msbfs::<HARMONIC, _, _>(g, totals);
    }
    let mut seen = vec![u32::MAX; n];
    let mut queue = Vec::with_capacity(n);
    let mut scores = vec![0.0; n];
    for (s, score) in scores.iter_mut().enumerate() {
        let source = s as u32;
        seen[s] = source;
        queue.clear();
        queue.push(source);
        let mut start = 0;
        let mut d = 0_u64;
        let mut total = 0_u64;
        while start < queue.len() && queue.len() < n {
            d += 1;
            let end = queue.len();
            for i in start..end {
                for link in g.neighbors(queue[i]).unwrap() {
                    let stamp = &mut seen[link.node as usize];
                    if *stamp != source {
                        *stamp = source;
                        queue.push(link.node);
                    }
                }
                if queue.len() == n {
                    break;
                }
            }
            let count = queue.len() - end;
            if HARMONIC {
                // Preserve the established left-to-right sum for replay.
                let reciprocal = 1.0 / d as f64;
                for _ in 0..count {
                    *score += reciprocal;
                }
            } else {
                // The largest possible sum is n(n-1)/2 for a path.
                total += count as u64 * d;
            }
            start = end;
        }
        if !totals.is_empty() {
            totals[s] = total;
        }
        if !HARMONIC && total != 0 {
            let reachable = (queue.len() - 1) as f64;
            *score = (reachable / total as f64) * (reachable / (n - 1) as f64);
        }
    }
    scores
}

struct MsBfsScratch<const W: usize> {
    visited: Vec<[u64; W]>,
    frontier: Vec<[u64; W]>,
    next_frontier: Vec<[u64; W]>,
    active: Vec<u32>,
    next_active: Vec<u32>,
}

impl<const W: usize> MsBfsScratch<W> {
    fn new(n: usize) -> Self {
        Self {
            visited: vec![[0u64; W]; n],
            frontier: vec![[0u64; W]; n],
            next_frontier: vec![[0u64; W]; n],
            active: Vec::with_capacity(n),
            next_active: Vec::with_capacity(n),
        }
    }

    fn run_batch<const HARMONIC: bool>(
        &mut self,
        adj: &crate::CompactAdj<'_>,
        base: usize,
        scores_out: &mut [f64],
        totals_out: Option<&mut [u64]>,
    ) {
        let n = adj.node_count();
        let width = scores_out.len();
        debug_assert!(width <= W * 64);

        self.visited.fill([0u64; W]);
        self.active.clear();
        let mut active_mask = [0u64; W];
        let mut any_active = 0u64;
        for lane in 0..width {
            let s = base + lane;
            if adj.degree(s) > 0 {
                let w = lane >> 6;
                let bit = 1u64 << (lane & 63);
                self.visited[s][w] = bit;
                self.frontier[s][w] = bit;
                self.active.push(s as u32);
                active_mask[w] |= bit;
                any_active |= bit;
            }
        }
        if any_active == 0 {
            return;
        }

        let target_peers = (n - 1) as u64;
        let mut total = [[0u64; 64]; W];
        let mut reachable = [[0u64; 64]; W];
        let mut harmonic = [[0.0f64; 64]; W];
        let mut d = 0u64;

        while !self.active.is_empty() {
            d += 1;
            self.next_active.clear();
            for &u_id in &self.active {
                let u = u_id as usize;
                let mut f = [0u64; W];
                let mut f_any = 0u64;
                for w in 0..W {
                    let masked = self.frontier[u][w] & active_mask[w];
                    self.frontier[u][w] = 0;
                    f[w] = masked;
                    f_any |= masked;
                }
                if f_any == 0 {
                    continue;
                }
                for &v_id in adj.neighbors(u) {
                    let v = v_id as usize;
                    let vis = self.visited[v];
                    let mut newly = [0u64; W];
                    let mut any = 0u64;
                    for w in 0..W {
                        let n_w = f[w] & !vis[w];
                        newly[w] = n_w;
                        any |= n_w;
                    }
                    if any != 0 {
                        let next = &mut self.next_frontier[v];
                        let mut prev_any = 0u64;
                        for w in 0..W {
                            prev_any |= next[w];
                            next[w] |= newly[w];
                        }
                        if prev_any == 0 {
                            self.next_active.push(v_id);
                        }
                    }
                }
            }
            if self.next_active.is_empty() {
                break;
            }
            let mut counts = [[0u32; 64]; W];
            for &v_id in &self.next_active {
                let v = v_id as usize;
                let bits = self.next_frontier[v];
                self.next_frontier[v] = [0u64; W];
                for w in 0..W {
                    let mut bw = bits[w];
                    self.visited[v][w] |= bw;
                    self.frontier[v][w] = bw;
                    while bw != 0 {
                        let lane = bw.trailing_zeros() as usize;
                        counts[w][lane] += 1;
                        bw &= bw - 1;
                    }
                }
            }
            let reciprocal = if HARMONIC { 1.0 / d as f64 } else { 0.0 };
            let mut still_active = 0u64;
            for w in 0..W {
                let mut rem = active_mask[w];
                while rem != 0 {
                    let lane = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let c = counts[w][lane];
                    if c == 0 {
                        continue;
                    }
                    let c64 = u64::from(c);
                    reachable[w][lane] += c64;
                    if HARMONIC {
                        // Preserve the established left-to-right sum for replay.
                        for _ in 0..c {
                            harmonic[w][lane] += reciprocal;
                        }
                    } else {
                        total[w][lane] += c64 * d;
                    }
                    if reachable[w][lane] == target_peers {
                        active_mask[w] &= !(1u64 << lane);
                    }
                }
                still_active |= active_mask[w];
            }
            if still_active == 0 {
                // Clean frontier entries set in the loop above before exiting early.
                for &v_id in &self.next_active {
                    self.frontier[v_id as usize] = [0u64; W];
                }
                break;
            }
            std::mem::swap(&mut self.active, &mut self.next_active);
        }

        if let Some(totals_slice) = totals_out {
            for (lane, slot) in totals_slice.iter_mut().enumerate().take(width) {
                *slot = total[lane >> 6][lane & 63];
            }
        }
        if HARMONIC {
            for (lane, slot) in scores_out.iter_mut().enumerate() {
                *slot = harmonic[lane >> 6][lane & 63];
            }
        } else {
            let denom = (n - 1) as f64;
            for (lane, slot) in scores_out.iter_mut().enumerate() {
                let w = lane >> 6;
                let b = lane & 63;
                if total[w][b] != 0 {
                    let r = reachable[w][b] as f64;
                    *slot = (r / total[w][b] as f64) * (r / denom);
                }
            }
        }
    }
}

fn run_msbfs_serial<const HARMONIC: bool, const W: usize>(
    adj: &crate::CompactAdj<'_>,
    scores: &mut [f64],
    totals: &mut [u64],
) {
    let n = adj.node_count();
    let stride = W * 64;
    let mut scratch = MsBfsScratch::<W>::new(n);
    for base in (0..n).step_by(stride) {
        let end = (base + stride).min(n);
        let tot = if totals.is_empty() {
            None
        } else {
            Some(&mut totals[base..end])
        };
        scratch.run_batch::<HARMONIC>(adj, base, &mut scores[base..end], tot);
    }
}

#[cfg(feature = "parallel")]
fn run_msbfs_parallel<const HARMONIC: bool, const W: usize>(
    adj: &crate::CompactAdj<'_>,
    scores: &mut [f64],
    totals: &mut [u64],
) {
    use rayon::prelude::*;
    let n = adj.node_count();
    let stride = W * 64;
    if totals.is_empty() {
        scores
            .par_chunks_mut(stride)
            .enumerate()
            .for_each_init(|| MsBfsScratch::<W>::new(n), |scratch, (batch_idx, out)| {
                scratch.run_batch::<HARMONIC>(adj, batch_idx * stride, out, None);
            });
    } else {
        scores
            .par_chunks_mut(stride)
            .zip(totals.par_chunks_mut(stride))
            .enumerate()
            .for_each_init(
                || MsBfsScratch::<W>::new(n),
                |scratch, (batch_idx, (out, tot))| {
                    scratch.run_batch::<HARMONIC>(adj, batch_idx * stride, out, Some(tot));
                },
            );
    }
}

fn hop_scores_msbfs<const HARMONIC: bool, N, E>(
    g: &Network<N, E>,
    totals: &mut [u64],
) -> Vec<f64> {
    let n = g.node_count();
    let adj = g.compact_adj();
    let mut scores = vec![0.0; n];

    #[cfg(feature = "parallel")]
    if n >= 256 && rayon::current_num_threads() > 1 {
        if n >= 4_096 {
            run_msbfs_parallel::<HARMONIC, 2>(&adj, &mut scores, totals);
        } else {
            run_msbfs_parallel::<HARMONIC, 1>(&adj, &mut scores, totals);
        }
        return scores;
    }

    if n >= 256 {
        run_msbfs_serial::<HARMONIC, 2>(&adj, &mut scores, totals);
    } else {
        run_msbfs_serial::<HARMONIC, 1>(&adj, &mut scores, totals);
    }
    scores
}

/// Closeness with positive integer path lengths. Unreachable peers reduce the
/// score just as they do for [closeness].
pub fn closeness_by_distance<N, E>(
    g: &Network<N, E>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    weighted_scores::<false, _, _>(g, cost)
}

/// Raw harmonic centrality with positive integer path lengths.
pub fn harmonic_by_distance<N, E>(
    g: &Network<N, E>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    weighted_scores::<true, _, _>(g, cost)
}

fn weighted_scores<const HARMONIC: bool, N, E>(
    g: &Network<N, E>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, Error> {
    let costs = costs(g.edges(), cost)?;
    if costs.iter().all(|&x| x == 1) {
        return Ok(hop_scores::<HARMONIC, _, _>(g, &mut []));
    }
    if !HARMONIC && let Some(scores) = forest::scores(g, forest::Score::Closeness(Some(&costs))) {
        return Ok(scores);
    }
    let n = g.node_count();
    let mut search = Search::new(n, false, Some(&costs));
    let mut scores = vec![0.0; n];
    for (s, score) in scores.iter_mut().enumerate() {
        if g.degree_of(s as u32) == Some(0) {
            continue;
        }
        search.run::<false, _, _>(g, &[s as u32]);
        let peers = &search.order[1..];
        if HARMONIC {
            *score = peers.iter().map(|&v| 1.0 / search.distance[v] as f64).sum();
        } else {
            let sum: u128 = peers.iter().map(|&v| u128::from(search.distance[v])).sum();
            let reachable = peers.len() as f64;
            *score = (reachable / sum as f64) * (reachable / (n - 1) as f64);
        }
    }
    Ok(scores)
}
