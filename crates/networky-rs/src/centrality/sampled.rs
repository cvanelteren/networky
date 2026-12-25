//! Compact 24-byte-per-node Brandes traversal for unweighted sampled-source
//! betweenness.
//!
//! Shared between the serial large-graph path in [`crate::centrality::paths`] (no Rayon,
//! no `Sync` bound) and the optional parallel path in `crate::centrality::parallel_paths`.
//! Eliminates predecessor-edge storage (`16 * m` bytes) by scanning neighbours
//! directly in reverse BFS order and testing `distance[v] == distance[w] - 1`.

use crate::centrality::{Error, distance::membership, forest};
use crate::Network;

const UNVISITED: u32 = u32::MAX;

/// Per-worker traversal scratch in logical element bytes per node:
/// `distance` (`u32`) + `order` (`u32`) + `sigma` (`f64`) + `dependency` (`f64`).
pub(crate) const SCRATCH_BYTES_PER_NODE: usize =
    size_of::<u32>() + size_of::<u32>() + size_of::<f64>() + size_of::<f64>();

const _: () = assert!(SCRATCH_BYTES_PER_NODE == 24);

/// Node-count threshold above which serial [`crate::centrality::betweenness_sampled`]
/// switches from the predecessor-table traversal to the compact 24 B/node
/// traversal. Below this cutoff, predecessor lists stay cache-resident and
/// avoid rescanning non-predecessor neighbours on small and dense graphs; at
/// and above it, omitting predecessor writes and halving `distance`/`order`
/// width cuts memory traffic and avoids `O(m)` scratch allocation.
pub(crate) const COMPACT_SERIAL_MIN_NODES: usize = 8_192;

pub(crate) fn validate_sources(n: usize, sources: &[u32]) -> Result<Vec<bool>, Error> {
    if sources.len() < 2 {
        return Err(Error::InvalidParameter("need at least two sampled nodes"));
    }
    membership(n, sources)
}

pub(crate) fn fast_path<N, E>(
    g: &Network<N, E>,
    sampled: &[bool],
    source_count: usize,
) -> Option<Vec<f64>> {
    let n = g.node_count();
    if g.edge_count() == 0 || n <= 2 {
        return Some(vec![0.0; n]);
    }
    if g.edge_count() < n {
        return forest::scores(
            g,
            forest::Score::Sampled {
                sources: sampled,
                count: source_count,
            },
        );
    }
    None
}

pub(crate) fn normalize_scores(
    scores: &mut [f64],
    sampled: &[bool],
    source_count: usize,
) -> Result<(), Error> {
    let other_nodes = (scores.len() - 2) as f64;
    for (v, value) in scores.iter_mut().enumerate() {
        let denominator = (source_count - usize::from(sampled[v])) as f64 * other_nodes;
        *value /= denominator;
        if !value.is_finite() {
            return Err(Error::Overflow);
        }
    }
    Ok(())
}

/// Serial unweighted sampled-source betweenness using one 24-byte-per-node
/// [`TraversalScratch`] buffer and no `Sync` bound on graph payloads.
pub(crate) fn betweenness_sampled_compact<N, E>(
    g: &Network<N, E>,
    sources: &[u32],
) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    let sampled = validate_sources(n, sources)?;
    if let Some(scores) = fast_path(g, &sampled, sources.len()) {
        return Ok(scores);
    }
    if !sources.iter().any(|&s| g.degree_of(s) != Some(0)) {
        return Ok(vec![0.0; n]);
    }

    let mut scratch = TraversalScratch::new(n);
    let mut scores = vec![0.0; n];
    for &s in sources {
        if g.degree_of(s) == Some(0) {
            continue;
        }
        scratch.accumulate_source(g, s, &mut scores)?;
    }
    normalize_scores(&mut scores, &sampled, sources.len())?;
    Ok(scores)
}

pub(crate) struct TraversalScratch {
    distance: Vec<u32>,
    order: Vec<u32>,
    sigma: Vec<f64>,
    dependency: Vec<f64>,
    overflow: bool,
}

impl TraversalScratch {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            distance: vec![UNVISITED; n],
            order: Vec::with_capacity(n),
            sigma: vec![0.0; n],
            dependency: vec![0.0; n],
            overflow: false,
        }
    }

    fn reset_distances(&mut self) {
        if self.order.len() > self.distance.len() / 4 {
            self.distance.fill(UNVISITED);
        } else {
            for &u in &self.order {
                self.distance[u as usize] = UNVISITED;
            }
        }
        self.order.clear();
    }

    /// Run BFS and reverse dependency accumulation for `source`, leaving each
    /// visited node's contribution in `dependency` for later ordered merging.
    #[cfg(feature = "parallel")]
    pub(crate) fn compute_source<N, E>(&mut self, g: &Network<N, E>, source: u32) {
        self.run_source::<false, _, _>(g, source, None);
    }

    /// Merge the dependency vector produced by [`Self::compute_source`] into
    /// `scores` and reset touched entries to zero.
    #[cfg(feature = "parallel")]
    pub(crate) fn merge_into(&mut self, scores: &mut [f64]) -> Result<(), Error> {
        if self.overflow {
            return Err(Error::Overflow);
        }
        for &w_id in self.order.iter().skip(1) {
            let w = w_id as usize;
            let delta = self.dependency[w];
            if delta != 0.0 {
                scores[w] += delta;
                self.dependency[w] = 0.0;
            }
        }
        Ok(())
    }

    /// Run BFS and reverse dependency accumulation for `source`, fusing score
    /// accumulation and dependency reset directly into the backward pass.
    pub(crate) fn accumulate_source<N, E>(
        &mut self,
        g: &Network<N, E>,
        source: u32,
        scores: &mut [f64],
    ) -> Result<(), Error> {
        self.run_source::<true, _, _>(g, source, Some(scores));
        if self.overflow {
            return Err(Error::Overflow);
        }
        Ok(())
    }

    fn run_source<const FUSE: bool, N, E>(
        &mut self,
        g: &Network<N, E>,
        source: u32,
        mut scores: Option<&mut [f64]>,
    ) {
        self.overflow = false;
        self.reset_distances();

        let n = self.distance.len();
        let s = source as usize;
        self.distance[s] = 0;
        self.sigma[s] = 1.0;
        self.order.push(source);

        let mut head = 0;
        let mut stop_dist = UNVISITED;
        while head < self.order.len() {
            let u_id = self.order[head];
            head += 1;
            let u = u_id as usize;
            let d_u = self.distance[u];
            if d_u == stop_dist {
                break;
            }
            let next = d_u + 1;
            let sigma_u = self.sigma[u];
            if stop_dist == UNVISITED {
                for link in g.neighbors(u_id).unwrap() {
                    let v = link.node as usize;
                    let dist_v = self.distance[v];
                    if dist_v == UNVISITED {
                        self.distance[v] = next;
                        self.order.push(link.node);
                        self.sigma[v] = sigma_u;
                        if self.order.len() == n {
                            stop_dist = next;
                        }
                    } else if dist_v == next {
                        self.sigma[v] += sigma_u;
                    }
                }
            } else {
                for link in g.neighbors(u_id).unwrap() {
                    let v = link.node as usize;
                    if self.distance[v] == next {
                        self.sigma[v] += sigma_u;
                    }
                }
            }
        }

        // Accumulate dependencies in reverse BFS order. Every predecessor v of w
        // is a distinct neighbour at distance[w] - 1, so each w updates any
        // given dependency[v] at most once and all additions to dependency[v]
        // occur in the exact reverse-BFS order of w.
        for &w_id in self.order[1..].iter().rev() {
            let w = w_id as usize;
            let sigma_w = self.sigma[w];
            if !sigma_w.is_finite() {
                self.overflow = true;
                return;
            }
            let delta = self.dependency[w];
            if FUSE && delta != 0.0 {
                self.dependency[w] = 0.0;
                scores.as_deref_mut().unwrap()[w] += delta;
            }
            let prev_dist = self.distance[w] - 1;
            if prev_dist == 0 {
                continue;
            }
            let factor = 1.0 + delta;
            for link in g.neighbors(w_id).unwrap() {
                let v = link.node as usize;
                if self.distance[v] == prev_dist {
                    let sigma_v = self.sigma[v];
                    self.dependency[v] += if sigma_v == sigma_w {
                        factor
                    } else {
                        (sigma_v / sigma_w) * factor
                    };
                }
            }
        }
        debug_assert_eq!(self.dependency[s], 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::centrality::betweenness_sampled_by_distance;
    use std::rc::Rc;

    impl TraversalScratch {
        fn allocated_bytes(&self) -> usize {
            self.distance.capacity() * size_of::<u32>()
                + self.order.capacity() * size_of::<u32>()
                + self.sigma.capacity() * size_of::<f64>()
                + self.dependency.capacity() * size_of::<f64>()
        }
    }

    #[test]
    fn scratch_buffers_match_24_bytes_per_node_without_reallocating() {
        let g = Network::from_edges(
            12,
            [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (3, 4),
                (4, 5),
                (5, 6),
                (6, 4),
                (8, 9),
            ],
        )
        .unwrap();
        let n = g.node_count();
        let mut scratch = TraversalScratch::new(n);
        assert_eq!(scratch.allocated_bytes(), n * SCRATCH_BYTES_PER_NODE);

        let mut scores = vec![0.0; n];
        // Alternate large (> n/4) and small (<= n/4) components to exercise both reset paths.
        for s in [0, 8, 5, 9, 2] {
            scratch.accumulate_source(&g, s, &mut scores).unwrap();
            assert_eq!(scratch.allocated_bytes(), n * SCRATCH_BYTES_PER_NODE);
            assert!(scratch.dependency.iter().all(|&d| d == 0.0));
        }
    }

    #[test]
    fn compact_serial_matches_unit_cost_reference_on_rc_payloads_and_large_counts() {
        // 38 layers of 3 nodes -> 3^37 > 2^53 shortest paths, exercising f64 rounding order.
        let layers = 38u32;
        let start = 0u32;
        let end = 1 + layers * 3;
        let mut edges = Vec::new();
        for k in 0..3u32 {
            edges.push((start, 1 + k));
            edges.push((1 + (layers - 1) * 3 + k, end));
        }
        for l in 0..(layers - 1) {
            let a = 1 + l * 3;
            let b = a + 3;
            for i in 0..3u32 {
                for j in 0..3u32 {
                    edges.push((a + i, b + j));
                }
            }
        }
        // Asymmetric extra links break power-of-three uniformity above 2^53.
        edges.push((1, 1 + 6));
        edges.push((2, 1 + 7));
        let g = Network::from_edges(end + 1, edges)
            .unwrap()
            .with_attributes(Rc::new, |u, v| Rc::new((u, v)));

        let sources = [start, end, 1, 20, 60, 100];
        let compact = betweenness_sampled_compact(&g, &sources).unwrap();
        let reference = betweenness_sampled_by_distance(&g, &sources, |_| 1).unwrap();
        assert_eq!(compact.len(), reference.len());
        for (i, (&a, &b)) in compact.iter().zip(&reference).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch at node {i}: {a} vs {b}");
        }
    }
}
