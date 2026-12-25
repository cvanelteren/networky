//! Local and global reaching centralities for simple undirected graphs
//! matching NetworkX 3.5 (`local_reaching_centrality` and `global_reaching_centrality`).

use crate::centrality::Error;
use crate::Network;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Unweighted local reaching centrality for every node ID in `g`.
///
/// On an unweighted undirected graph, NetworkX 3.5 defines a node's local reaching
/// centrality as the sum of reciprocal hop distances to all reachable peers divided
/// by `n - 1`, which equals `crate::centrality::harmonic_hops(g)[v] / (n - 1)`.
///
/// Returns [`Error::EmptyGraph`] for an empty graph and [`Error::InvalidParameter`]
/// when the graph has zero edges (non-positive size).
pub fn local_reaching<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    if n == 0 {
        return Err(Error::EmptyGraph);
    }
    if g.edge_count() == 0 {
        return Err(Error::InvalidParameter("graph size must be positive"));
    }
    let denom = (n - 1) as f64;
    let mut scores = crate::centrality::harmonic_hops(g);
    for value in &mut scores {
        *value /= denom;
    }
    Ok(scores)
}

/// Unweighted global reaching centrality of `g` (NetworkX 3.5 parity).
///
/// Defined as `sum_v (max_u lrc[u] - lrc[v]) / (n - 1)` over [`local_reaching`].
/// Returns [`Error::EmptyGraph`] for an empty graph and [`Error::InvalidParameter`]
/// when the graph has zero edges.
pub fn global_reaching<N, E>(g: &Network<N, E>) -> Result<f64, Error> {
    let lrc = local_reaching(g)?;
    global_from_local(&lrc)
}

/// Weighted local reaching centrality for every node ID using strictly positive edge strengths.
///
/// Matches NetworkX 3.5 `local_reaching_centrality(G, v, weight=..., normalized=True)`:
/// higher edge strength implies a shorter effective path length `total_strength / strength`,
/// shortest-path ties keep the first-discovered path (sorted CSR neighbour order with a
/// monotonic heap insertion counter), each reachable peer contributes the mean edge strength
/// along its chosen shortest path, and the sum is normalized by average edge strength and `n - 1`.
///
/// Weighted ties use the same summation of endpoint strengths as NetworkX
/// on CPython 3.13. Even the last bit of the total can affect which of two
/// routes wins. The heap and edge lengths require up to `O(n + m)` space.
/// Returns [`Error::EmptyGraph`] for an empty graph, [`Error::InvalidParameter`] when
/// `g.edge_count() == 0`, [`Error::InvalidStrength`] if any edge strength is non-positive
/// or non-finite, and [`Error::Overflow`] on numeric overflow.
pub fn local_reaching_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    if n == 0 {
        return Err(Error::EmptyGraph);
    }
    let m = g.edge_count();
    if m == 0 {
        return Err(Error::InvalidParameter("graph size must be positive"));
    }

    let weights = crate::centrality::collect_strengths(g.edges(), strength)?;
    if let Some(i) = weights.iter().position(|&w| w == 0.0) {
        return Err(Error::InvalidStrength(i as u32));
    }
    // Graph.size(weight) sums the weighted degrees, then halves the total.
    // Neumaier summation matches CPython's float sum on nonnegative values.
    let total_strength = compensated(
        g.rows()
            .map(|row| compensated(row.iter().map(|edge| weights[edge.edge as usize]))),
    ) / 2.0;
    if !total_strength.is_finite() {
        return Err(Error::Overflow);
    }

    let mut lengths = Vec::with_capacity(m);
    for &w in &weights {
        let len = total_strength / w;
        if !len.is_finite() {
            return Err(Error::Overflow);
        }
        lengths.push(len);
    }

    let avg_strength = total_strength / m as f64;
    if !avg_strength.is_finite() || avg_strength <= 0.0 {
        return Err(Error::Overflow);
    }
    let denom = (n - 1) as f64;

    let mut scores = vec![0.0; n];
    let mut seen = vec![f64::INFINITY; n];
    let mut settled = vec![false; n];
    let mut hops = vec![0u32; n];
    let mut path_strength = vec![0.0; n];
    let mut heap = BinaryHeap::new();
    let mut touched = Vec::with_capacity(n);

    for (source, slot) in scores.iter_mut().enumerate() {
        if g.degree_of(source as u32) == Some(0) {
            continue;
        }
        for u in touched.drain(..) {
            seen[u] = f64::INFINITY;
            settled[u] = false;
        }
        hops[source] = 0;
        path_strength[source] = 0.0;

        seen[source] = 0.0;
        let mut counter = 0u64;
        heap.push(Reverse(HeapEntry {
            dist: 0.0,
            order: counter,
            node: source as u32,
        }));
        counter += 1;

        let mut sum_avg = 0.0;
        while let Some(Reverse(entry)) = heap.pop() {
            let u = entry.node as usize;
            if settled[u] {
                continue;
            }
            settled[u] = true;
            touched.push(u);
            if u != source {
                sum_avg += path_strength[u] / f64::from(hops[u]);
            }

            for link in g.neighbors(entry.node).unwrap() {
                let v = link.node as usize;
                if settled[v] {
                    continue;
                }
                let e = link.edge as usize;
                let vu_dist = entry.dist + lengths[e];
                if !vu_dist.is_finite() {
                    return Err(Error::Overflow);
                }
                if vu_dist < seen[v] {
                    let next_strength = path_strength[u] + weights[e];
                    if !next_strength.is_finite() {
                        return Err(Error::Overflow);
                    }
                    seen[v] = vu_dist;
                    hops[v] = hops[u] + 1;
                    path_strength[v] = next_strength;
                    heap.push(Reverse(HeapEntry {
                        dist: vu_dist,
                        order: counter,
                        node: link.node,
                    }));
                    counter += 1;
                }
            }
        }

        let score = (sum_avg / avg_strength) / denom;
        if !score.is_finite() {
            return Err(Error::Overflow);
        }
        *slot = score;
    }

    Ok(scores)
}

/// Weighted global reaching centrality of `g` using strictly positive edge strengths.
///
/// Matches NetworkX 3.5 `global_reaching_centrality(G, weight=..., normalized=True)`.
pub fn global_reaching_by<N, E>(
    g: &Network<N, E>,
    strength: impl Fn(&E) -> f64,
) -> Result<f64, Error> {
    let lrc = local_reaching_by(g, strength)?;
    global_from_local(&lrc)
}

fn global_from_local(lrc: &[f64]) -> Result<f64, Error> {
    let max_lrc = lrc.iter().copied().fold(0.0_f64, f64::max);
    let sum = compensated(lrc.iter().map(|&c| max_lrc - c));
    let value = sum / (lrc.len() - 1) as f64;
    if !value.is_finite() {
        return Err(Error::Overflow);
    }
    Ok(value)
}

#[derive(Clone, Copy)]
struct HeapEntry {
    dist: f64,
    order: u64,
    node: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.order == other.order
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.order.cmp(&other.order))
    }
}

fn compensated(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0.0, 0.0);
    for value in values {
        let next = sum + value;
        correction += if sum >= value {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}
