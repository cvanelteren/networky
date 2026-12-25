//! Exact hypothetical single-edge changes to unweighted closeness.
use crate::centrality::{Error, distance::hop_scores};
use crate::Network;

/// A closeness baseline tied to its source network. Each edit is evaluated
/// against the same snapshot. Use a new index after committing a batch of edits.
///
/// ```
/// use networky::Network;
/// use networky::Centrality;
/// let g=Network::from_edges(3,[(0,1),(1,2)])?;
/// let index=g.closeness_index();
/// assert_eq!(index.add_edge(0,2)?,[1.;3]);
/// assert_eq!(index.remove_edge(0,1)?,[0.,0.5,0.5]);
/// assert_eq!(g.edge_count(),2);
/// # Ok::<(),Box<dyn std::error::Error>>(())
/// ```
pub struct ClosenessIndex<'a, N, E> {
    g: &'a Network<N, E>,
    baseline: Vec<f64>,
    totals: Vec<u64>,
}

/// Prepare scores once for multiple independent single-edge counterfactuals.
pub fn closeness_index<N, E>(g: &Network<N, E>) -> ClosenessIndex<'_, N, E> {
    let mut totals = vec![0; g.node_count()];
    let baseline = hop_scores::<false, _, _>(g, &mut totals);
    ClosenessIndex {
        g,
        baseline,
        totals,
    }
}

impl<N, E> ClosenessIndex<'_, N, E> {
    /// Scores for the unmodified graph.
    pub fn scores(&self) -> &[f64] {
        &self.baseline
    }

    /// Scores after adding one currently absent edge.
    pub fn add_edge(&self, u: u32, v: u32) -> Result<Vec<f64>, Error> {
        self.after(u, v, true)
    }

    /// Scores after removing one currently present edge.
    pub fn remove_edge(&self, u: u32, v: u32) -> Result<Vec<f64>, Error> {
        self.after(u, v, false)
    }

    fn after(&self, u: u32, v: u32, insert: bool) -> Result<Vec<f64>, Error> {
        let n = self.g.node_count();
        if u == v || u.max(v) as usize >= n {
            return Err(Error::InvalidParameter("invalid edge endpoints"));
        }
        let pair = (u.min(v), u.max(v));
        if self.g.endpoints().binary_search(&pair).is_ok() == insert {
            return Err(Error::InvalidParameter(if insert {
                "edge already present"
            } else {
                "edge is absent"
            }));
        }
        let mut bfs = Bfs::new(n);
        // Compute endpoint distances in the graph without the edge in both
        // cases. If they differ by at most one, no shortest distance from
        // that source can improve by using the extra edge.
        let sum_u = bfs.visit(self.g, u, u, v, false);
        let size_u = bfs.queue.len();
        let du = bfs.distance.clone();
        let sum_v = bfs.visit(self.g, v, u, v, false);
        let size_v = bfs.queue.len();
        let mut result = self.baseline.clone();
        if du[v as usize] == u32::MAX {
            // All paths crossing a bridge use it exactly once. Update the
            // integer distance totals and reachable counts in O(n+m), even
            // if either side contains cycles. Other components stay untouched.
            for (s, value) in result.iter_mut().enumerate() {
                let (d, own, other, sum) = if du[s] != u32::MAX {
                    (du[s], size_u, size_v, sum_v)
                } else if bfs.distance[s] != u32::MAX {
                    (bfs.distance[s], size_v, size_u, sum_u)
                } else {
                    continue;
                };
                let delta = (u64::from(d) + 1) * other as u64 + sum;
                let (count, total) = if insert {
                    (own + other, self.totals[s] + delta)
                } else {
                    (own, self.totals[s] - delta)
                };
                *value = score(count, total, n);
            }
            return Ok(result);
        }
        let dv = bfs.distance.clone();
        for (s, value) in result.iter_mut().enumerate() {
            if du[s].abs_diff(dv[s]) <= 1 {
                continue;
            }
            let total = bfs.visit(self.g, s as u32, u, v, insert);
            *value = score(bfs.queue.len(), total, n);
        }
        Ok(result)
    }
}

fn score(reached: usize, total: u64, n: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let peers = (reached - 1) as f64;
    (peers / total as f64) * (peers / (n - 1) as f64)
}

struct Bfs {
    queue: Vec<u32>,
    distance: Vec<u32>,
}
impl Bfs {
    fn new(n: usize) -> Self {
        Self {
            queue: Vec::with_capacity(n),
            distance: vec![u32::MAX; n],
        }
    }

    fn discover(&mut self, v: u32, distance: u32) -> u64 {
        let d = &mut self.distance[v as usize];
        if *d != u32::MAX {
            return 0;
        }
        *d = distance;
        self.queue.push(v);
        u64::from(distance)
    }

    // Traverse a view of one changed edge without cloning attributes, rebuilding
    // the CSR or exposing a mutable graph to callers.
    fn visit<N, E>(
        &mut self,
        g: &Network<N, E>,
        source: u32,
        u: u32,
        v: u32,
        present: bool,
    ) -> u64 {
        for &id in &self.queue {
            self.distance[id as usize] = u32::MAX;
        }
        self.queue.clear();
        self.discover(source, 0);
        let mut head = 0;
        let mut sum = 0;
        while head < self.queue.len() {
            let a = self.queue[head];
            head += 1;
            let d = self.distance[a as usize] + 1;
            let other = if a == u {
                v
            } else if a == v {
                u
            } else {
                u32::MAX
            };
            for link in g.neighbors(a).unwrap() {
                if link.node != other {
                    sum += self.discover(link.node, d);
                }
            }
            if present && other != u32::MAX {
                sum += self.discover(other, d);
            }
        }
        sum
    }
}
