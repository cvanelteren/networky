//! Directed node and edge betweenness (predecessor-free dual-CSR Brandes).

use super::*;

// ============================================================================
// 6. Directed Path Centralities (Betweenness, Edge Betweenness, Closeness, Harmonic)
// ============================================================================

/// Reusable Brandes scratch for unweighted directed shortest-path traversals.
/// Predecessor lists are avoided completely by scanning `in_neighbors` during
/// back-propagation and testing `dist[p] + 1 == dist[w]`.
struct UnweightedBrandesScratch {
    dist: Vec<u32>,
    order: Vec<u32>,
    sigma: Vec<f64>,
    delta: Vec<f64>,
    edge_contribs: Vec<(u32, f64)>,
    overflowed: bool,
}

impl UnweightedBrandesScratch {
    fn new(n: usize, track_edges: bool) -> Self {
        Self {
            dist: vec![u32::MAX; n],
            order: Vec::with_capacity(n),
            sigma: vec![0.0; n],
            delta: vec![0.0; n],
            edge_contribs: if track_edges {
                Vec::with_capacity(n)
            } else {
                Vec::new()
            },
            overflowed: false,
        }
    }

    fn compute_node_source(&mut self, topo: &DiTopology, s: u32) {
        self.overflowed = false;
        self.order.clear();
        let s_idx = s as usize;
        if topo.out_degree(s_idx) == 0 {
            return;
        }
        self.dist[s_idx] = 0;
        self.sigma[s_idx] = 1.0;
        self.order.push(s);

        let mut head = 0;
        while head < self.order.len() {
            let v = self.order[head] as usize;
            head += 1;
            let next_d = self.dist[v] + 1;
            let sv = self.sigma[v];
            for link in topo.out_neighbors(v) {
                let w = link.node as usize;
                let dw = self.dist[w];
                if dw == u32::MAX {
                    self.dist[w] = next_d;
                    self.sigma[w] = sv;
                    self.order.push(link.node);
                } else if dw == next_d {
                    self.sigma[w] += sv;
                }
            }
        }

        // Back-propagation in reverse BFS discovery order (skipping source at index 0).
        for &w_u32 in self.order[1..].iter().rev() {
            let w = w_u32 as usize;
            let sw = self.sigma[w];
            if !sw.is_finite() {
                self.overflowed = true;
            }
            let prev_d = self.dist[w] - 1;
            let coeff = (1.0 + self.delta[w]) / sw;
            for link in topo.in_neighbors(w) {
                let p = link.node as usize;
                if self.dist[p] == prev_d {
                    self.delta[p] += self.sigma[p] * coeff;
                }
            }
        }
    }

    fn merge_nodes_into(&mut self, scores: &mut [f64]) -> Result<(), CentralityError> {
        if self.overflowed {
            self.reset_touched();
            return Err(CentralityError::Overflow);
        }
        if self.order.is_empty() {
            return Ok(());
        }
        for &v_u32 in &self.order[1..] {
            let v = v_u32 as usize;
            scores[v] += self.delta[v];
            if !scores[v].is_finite() {
                self.reset_touched();
                return Err(CentralityError::Overflow);
            }
        }
        self.reset_touched();
        Ok(())
    }

    fn compute_edge_source(&mut self, topo: &DiTopology, s: u32) {
        self.overflowed = false;
        self.order.clear();
        self.edge_contribs.clear();
        let s_idx = s as usize;
        if topo.out_degree(s_idx) == 0 {
            return;
        }
        self.dist[s_idx] = 0;
        self.sigma[s_idx] = 1.0;
        self.order.push(s);

        let mut head = 0;
        while head < self.order.len() {
            let v = self.order[head] as usize;
            head += 1;
            let next_d = self.dist[v] + 1;
            let sv = self.sigma[v];
            for link in topo.out_neighbors(v) {
                let w = link.node as usize;
                let dw = self.dist[w];
                if dw == u32::MAX {
                    self.dist[w] = next_d;
                    self.sigma[w] = sv;
                    self.order.push(link.node);
                } else if dw == next_d {
                    self.sigma[w] += sv;
                }
            }
        }

        for &w_u32 in self.order[1..].iter().rev() {
            let w = w_u32 as usize;
            let sw = self.sigma[w];
            if !sw.is_finite() {
                self.overflowed = true;
            }
            let prev_d = self.dist[w] - 1;
            let coeff = (1.0 + self.delta[w]) / sw;
            for link in topo.in_neighbors(w) {
                let p = link.node as usize;
                if self.dist[p] == prev_d {
                    let c = self.sigma[p] * coeff;
                    self.edge_contribs.push((link.edge, c));
                    self.delta[p] += c;
                }
            }
        }
    }

    fn merge_edges_into(&mut self, edge_scores: &mut [f64]) -> Result<(), CentralityError> {
        if self.overflowed {
            self.reset_touched();
            return Err(CentralityError::Overflow);
        }
        for &(edge_id, c) in &self.edge_contribs {
            let slot = &mut edge_scores[edge_id as usize];
            *slot += c;
            if !slot.is_finite() {
                self.reset_touched();
                return Err(CentralityError::Overflow);
            }
        }
        self.reset_touched();
        Ok(())
    }

    #[inline]
    fn reset_touched(&mut self) {
        for &v_u32 in &self.order {
            let v = v_u32 as usize;
            self.dist[v] = u32::MAX;
            self.sigma[v] = 0.0;
            self.delta[v] = 0.0;
        }
        self.order.clear();
        self.edge_contribs.clear();
    }
}

/// Priority queue for weighted directed Dijkstra: Dial's circular buckets for
/// small positive integer costs (`<= 32`), binary heap for larger costs.
enum WeightedFrontier {
    Heap(BinaryHeap<Reverse<(u64, u32)>>),
    Buckets {
        bins: Vec<Vec<u32>>,
        distance: u64,
        len: usize,
    },
}

impl WeightedFrontier {
    fn new(max_cost: u32) -> Self {
        if max_cost <= 32 {
            Self::Buckets {
                bins: vec![Vec::new(); max_cost as usize + 1],
                distance: 0,
                len: 0,
            }
        } else {
            Self::Heap(BinaryHeap::new())
        }
    }

    #[inline]
    fn push(&mut self, d: u64, u: u32) {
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

    #[inline]
    fn pop(&mut self) -> Option<(u64, u32)> {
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
                let width = bins.len() as u64;
                loop {
                    let slot = (*distance % width) as usize;
                    if let Some(u) = bins[slot].pop() {
                        *len -= 1;
                        return Some((*distance, u));
                    }
                    *distance += 1;
                }
            }
        }
    }
}

struct WeightedBrandesScratch {
    dist: Vec<u64>,
    order: Vec<u32>,
    sigma: Vec<f64>,
    delta: Vec<f64>,
    frontier: WeightedFrontier,
    edge_contribs: Vec<(u32, f64)>,
    overflowed: bool,
}

impl WeightedBrandesScratch {
    fn new(n: usize, max_cost: u32, track_edges: bool) -> Self {
        Self {
            dist: vec![u64::MAX; n],
            order: Vec::with_capacity(n),
            sigma: vec![0.0; n],
            delta: vec![0.0; n],
            frontier: WeightedFrontier::new(max_cost),
            edge_contribs: if track_edges {
                Vec::with_capacity(n)
            } else {
                Vec::new()
            },
            overflowed: false,
        }
    }

    fn compute_source(&mut self, topo: &DiTopology, costs: &[u32], s: u32, track_edges: bool) {
        self.overflowed = false;
        self.order.clear();
        self.edge_contribs.clear();
        let s_idx = s as usize;
        if topo.out_degree(s_idx) == 0 {
            return;
        }
        self.dist[s_idx] = 0;
        self.sigma[s_idx] = 1.0;
        self.frontier.push(0, s);

        while let Some((d, v_u32)) = self.frontier.pop() {
            let v = v_u32 as usize;
            if d != self.dist[v] {
                continue;
            }
            self.order.push(v_u32);
            let sv = self.sigma[v];
            for link in topo.out_neighbors(v) {
                let w = link.node as usize;
                let cand = d + u64::from(costs[link.edge as usize]);
                let dw = self.dist[w];
                if cand < dw {
                    self.dist[w] = cand;
                    self.sigma[w] = sv;
                    self.frontier.push(cand, link.node);
                } else if cand == dw {
                    self.sigma[w] += sv;
                }
            }
        }

        for &w_u32 in self.order[1..].iter().rev() {
            let w = w_u32 as usize;
            let sw = self.sigma[w];
            if !sw.is_finite() {
                self.overflowed = true;
            }
            let dw = self.dist[w];
            let coeff = (1.0 + self.delta[w]) / sw;
            for link in topo.in_neighbors(w) {
                let p = link.node as usize;
                let dp = self.dist[p];
                if dp != u64::MAX && dp + u64::from(costs[link.edge as usize]) == dw {
                    let c = self.sigma[p] * coeff;
                    if track_edges {
                        self.edge_contribs.push((link.edge, c));
                    }
                    self.delta[p] += c;
                }
            }
        }
    }

    fn merge_nodes_into(&mut self, scores: &mut [f64]) -> Result<(), CentralityError> {
        if self.overflowed {
            self.reset_touched();
            return Err(CentralityError::Overflow);
        }
        if self.order.is_empty() {
            return Ok(());
        }
        for &v_u32 in &self.order[1..] {
            let v = v_u32 as usize;
            scores[v] += self.delta[v];
            if !scores[v].is_finite() {
                self.reset_touched();
                return Err(CentralityError::Overflow);
            }
        }
        self.reset_touched();
        Ok(())
    }

    fn merge_edges_into(&mut self, edge_scores: &mut [f64]) -> Result<(), CentralityError> {
        if self.overflowed {
            self.reset_touched();
            return Err(CentralityError::Overflow);
        }
        for &(edge_id, c) in &self.edge_contribs {
            let slot = &mut edge_scores[edge_id as usize];
            *slot += c;
            if !slot.is_finite() {
                self.reset_touched();
                return Err(CentralityError::Overflow);
            }
        }
        self.reset_touched();
        Ok(())
    }

    #[inline]
    fn reset_touched(&mut self) {
        for &v_u32 in &self.order {
            let v = v_u32 as usize;
            self.dist[v] = u64::MAX;
            self.sigma[v] = 0.0;
            self.delta[v] = 0.0;
        }
        self.order.clear();
        self.edge_contribs.clear();
    }
}

/// Normalized directed node betweenness centrality (hop count), matching
/// NetworkX 3.5 `nx.betweenness_centrality(DG, normalized=True)` (`1 / ((n - 1)(n - 2))`).
///
/// Under `#[cfg(feature = "parallel")]`, computes source traversals in parallel
/// and merges in ascending source order for bit-exact serial/parallel parity.
pub fn directed_betweenness_hops<N, E>(g: &DiNetwork<N, E>) -> Result<Vec<f64>, CentralityError> {
    let n = g.node_count();
    if n <= 2 || g.edge_count() == 0 {
        return Ok(vec![0.0; n]);
    }
    let topo = g.topology();
    let mut scores = vec![0.0f64; n];

    #[cfg(feature = "parallel")]
    {
        let workers_n = rayon::current_num_threads().min(n).max(1);
        if workers_n > 1 {
            let mut workers: Vec<UnweightedBrandesScratch> = (0..workers_n)
                .map(|_| UnweightedBrandesScratch::new(n, false))
                .collect();
            let mut base = 0usize;
            while base < n {
                let batch_len = (n - base).min(workers_n);
                workers[..batch_len]
                    .par_iter_mut()
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(i, w)| w.compute_node_source(topo, (base + i) as u32));
                for w in &mut workers[..batch_len] {
                    w.merge_nodes_into(&mut scores)?;
                }
                base += batch_len;
            }
        } else {
            let mut scratch = UnweightedBrandesScratch::new(n, false);
            for s in 0..n as u32 {
                scratch.compute_node_source(topo, s);
                scratch.merge_nodes_into(&mut scores)?;
            }
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = UnweightedBrandesScratch::new(n, false);
        for s in 0..n as u32 {
            scratch.compute_node_source(topo, s);
            scratch.merge_nodes_into(&mut scores)?;
        }
    }

    let scale = 1.0 / ((n - 1) as f64 * (n - 2) as f64);
    for score in &mut scores {
        *score *= scale;
    }
    Ok(scores)
}

/// Normalized directed node betweenness centrality with positive integer edge
/// distances, matching NetworkX 3.5 `nx.betweenness_centrality(DG, weight=..., normalized=True)`.
pub fn directed_betweenness_by_distance<N, E>(
    g: &DiNetwork<N, E>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, CentralityError> {
    let costs = collect_positive_costs(g.edges(), cost)?;
    let n = g.node_count();
    if n <= 2 || g.edge_count() == 0 {
        return Ok(vec![0.0; n]);
    }
    let topo = g.topology();
    let max_cost = costs.iter().copied().max().unwrap_or(1);
    let mut scores = vec![0.0f64; n];

    #[cfg(feature = "parallel")]
    {
        let workers_n = rayon::current_num_threads().min(n).max(1);
        if workers_n > 1 {
            let mut workers: Vec<WeightedBrandesScratch> = (0..workers_n)
                .map(|_| WeightedBrandesScratch::new(n, max_cost, false))
                .collect();
            let mut base = 0usize;
            while base < n {
                let batch_len = (n - base).min(workers_n);
                workers[..batch_len]
                    .par_iter_mut()
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(i, w)| w.compute_source(topo, &costs, (base + i) as u32, false));
                for w in &mut workers[..batch_len] {
                    w.merge_nodes_into(&mut scores)?;
                }
                base += batch_len;
            }
        } else {
            let mut scratch = WeightedBrandesScratch::new(n, max_cost, false);
            for s in 0..n as u32 {
                scratch.compute_source(topo, &costs, s, false);
                scratch.merge_nodes_into(&mut scores)?;
            }
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = WeightedBrandesScratch::new(n, max_cost, false);
        for s in 0..n as u32 {
            scratch.compute_source(topo, &costs, s, false);
            scratch.merge_nodes_into(&mut scores)?;
        }
    }

    let scale = 1.0 / ((n - 1) as f64 * (n - 2) as f64);
    for score in &mut scores {
        *score *= scale;
    }
    Ok(scores)
}

/// Normalized directed edge betweenness centrality (hop count) in canonical
/// [`DiNetwork::endpoints`] order, matching NetworkX 3.5
/// `nx.edge_betweenness_centrality(DG, normalized=True)` (`1 / (n * (n - 1))`).
pub fn directed_edge_betweenness_hops<N, E>(
    g: &DiNetwork<N, E>,
) -> Result<Vec<f64>, CentralityError> {
    let n = g.node_count();
    let m = g.edge_count();
    if n <= 1 || m == 0 {
        return Ok(vec![0.0; m]);
    }
    let topo = g.topology();
    let mut edge_scores = vec![0.0f64; m];

    #[cfg(feature = "parallel")]
    {
        let workers_n = rayon::current_num_threads().min(n).max(1);
        if workers_n > 1 {
            let mut workers: Vec<UnweightedBrandesScratch> = (0..workers_n)
                .map(|_| UnweightedBrandesScratch::new(n, true))
                .collect();
            let mut base = 0usize;
            while base < n {
                let batch_len = (n - base).min(workers_n);
                workers[..batch_len]
                    .par_iter_mut()
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(i, w)| w.compute_edge_source(topo, (base + i) as u32));
                for w in &mut workers[..batch_len] {
                    w.merge_edges_into(&mut edge_scores)?;
                }
                base += batch_len;
            }
        } else {
            let mut scratch = UnweightedBrandesScratch::new(n, true);
            for s in 0..n as u32 {
                scratch.compute_edge_source(topo, s);
                scratch.merge_edges_into(&mut edge_scores)?;
            }
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = UnweightedBrandesScratch::new(n, true);
        for s in 0..n as u32 {
            scratch.compute_edge_source(topo, s);
            scratch.merge_edges_into(&mut edge_scores)?;
        }
    }

    let scale = 1.0 / (n as f64 * (n - 1) as f64);
    for score in &mut edge_scores {
        *score *= scale;
    }
    Ok(edge_scores)
}

/// Normalized directed edge betweenness centrality with positive integer edge
/// distances, matching NetworkX 3.5 `nx.edge_betweenness_centrality(DG, weight=..., normalized=True)`.
pub fn directed_edge_betweenness_by_distance<N, E>(
    g: &DiNetwork<N, E>,
    cost: impl Fn(&E) -> u32,
) -> Result<Vec<f64>, CentralityError> {
    let costs = collect_positive_costs(g.edges(), cost)?;
    let n = g.node_count();
    let m = g.edge_count();
    if n <= 1 || m == 0 {
        return Ok(vec![0.0; m]);
    }
    let topo = g.topology();
    let max_cost = costs.iter().copied().max().unwrap_or(1);
    let mut edge_scores = vec![0.0f64; m];

    #[cfg(feature = "parallel")]
    {
        let workers_n = rayon::current_num_threads().min(n).max(1);
        if workers_n > 1 {
            let mut workers: Vec<WeightedBrandesScratch> = (0..workers_n)
                .map(|_| WeightedBrandesScratch::new(n, max_cost, true))
                .collect();
            let mut base = 0usize;
            while base < n {
                let batch_len = (n - base).min(workers_n);
                workers[..batch_len]
                    .par_iter_mut()
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(i, w)| w.compute_source(topo, &costs, (base + i) as u32, true));
                for w in &mut workers[..batch_len] {
                    w.merge_edges_into(&mut edge_scores)?;
                }
                base += batch_len;
            }
        } else {
            let mut scratch = WeightedBrandesScratch::new(n, max_cost, true);
            for s in 0..n as u32 {
                scratch.compute_source(topo, &costs, s, true);
                scratch.merge_edges_into(&mut edge_scores)?;
            }
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = WeightedBrandesScratch::new(n, max_cost, true);
        for s in 0..n as u32 {
            scratch.compute_source(topo, &costs, s, true);
            scratch.merge_edges_into(&mut edge_scores)?;
        }
    }

    let scale = 1.0 / (n as f64 * (n - 1) as f64);
    for score in &mut edge_scores {
        *score *= scale;
    }
    Ok(edge_scores)
}
