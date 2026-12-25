//! Fast unweighted Brandes accumulation for edge betweenness and combined `path_scores`.

use super::{BrandesDist, PathScores, UNVISITED, component_sizes_topo};
use crate::centrality::Error;
use crate::{Neighbor, Network, Topology};

/// Reusable two-tier Brandes scratch for unweighted edge betweenness and `path_scores`.
///
/// Uses `u16` distances for `n <= 65_534` with single-branch settled pruning
/// (`dist_v < next_dist`), Layer-0 specialization, layer-split backward accumulation,
/// and per-layer harmonic summation, operating directly on `&Topology` so
/// `--features parallel` workers require no `Sync` bound on `N` or `E`.
struct EdgeBrandesScratch<D: BrandesDist> {
    distance: Vec<D>,
    order: Vec<u32>,
    sigma: Vec<f64>,
    dependency: Vec<f64>,
    first_pred: Vec<Neighbor>,
    extra_head: Vec<u32>,
    extra_pool: Vec<(Neighbor, u32)>,
    #[cfg(feature = "parallel")]
    edge_ids: Vec<u32>,
    #[cfg(feature = "parallel")]
    edge_vals: Vec<f64>,
    #[cfg(feature = "parallel")]
    source_closeness: f64,
    #[cfg(feature = "parallel")]
    source_harmonic: f64,
    overflow: bool,
}

impl<D: BrandesDist> EdgeBrandesScratch<D> {
    fn new(n: usize) -> Self {
        Self {
            distance: vec![D::UNVISITED; n],
            order: Vec::with_capacity(n),
            sigma: vec![0.0; n],
            dependency: vec![0.0; n],
            first_pred: vec![Neighbor { node: 0, edge: 0 }; n],
            extra_head: vec![UNVISITED; n],
            extra_pool: Vec::new(),
            #[cfg(feature = "parallel")]
            edge_ids: Vec::with_capacity(n),
            #[cfg(feature = "parallel")]
            edge_vals: Vec::with_capacity(n),
            #[cfg(feature = "parallel")]
            source_closeness: 0.0,
            #[cfg(feature = "parallel")]
            source_harmonic: 0.0,
            overflow: false,
        }
    }

    fn reset(&mut self) {
        if self.overflow {
            self.distance.fill(D::UNVISITED);
            self.extra_head.fill(UNVISITED);
            self.dependency.fill(0.0);
            self.overflow = false;
        } else if self.order.len() > self.distance.len() / 4 {
            self.distance.fill(D::UNVISITED);
        } else {
            for &u in &self.order {
                self.distance[u as usize] = D::UNVISITED;
            }
        }
        self.order.clear();
        self.extra_pool.clear();
        #[cfg(feature = "parallel")]
        {
            self.edge_ids.clear();
            self.edge_vals.clear();
        }
    }

    fn run_source<const FUSE: bool, const WITH_NODE_SCORES: bool>(
        &mut self,
        topo: &Topology,
        source: u32,
        target_size: usize,
        mut edge_scores: Option<&mut [f64]>,
        mut path_scores: Option<&mut PathScores>,
    ) {
        self.reset();
        let n = topo.node_count();
        let s = source as usize;
        self.distance[s] = D::ZERO;
        self.sigma[s] = 1.0;
        self.order.push(source);

        for link in topo.neighbors(s) {
            let v = link.node as usize;
            self.distance[v] = D::ONE;
            self.order.push(link.node);
            self.sigma[v] = 1.0;
            self.first_pred[v] = Neighbor {
                node: source,
                edge: link.edge,
            };
        }
        let layer1_end = self.order.len();

        let mut total_dist = if WITH_NODE_SCORES {
            (layer1_end - 1) as u64
        } else {
            0
        };
        let mut harmonic = if WITH_NODE_SCORES {
            (layer1_end - 1) as f64
        } else {
            0.0
        };

        let mut layer_start = 1usize;
        let mut layer_end = layer1_end;
        let mut next_dist = D::ONE.next();
        if layer_end < target_size {
            while layer_start < layer_end {
                let mut hit_target = false;
                for idx in layer_start..layer_end {
                    let u_id = self.order[idx];
                    let u = u_id as usize;
                    let sigma_u = self.sigma[u];
                    if !hit_target {
                        for link in topo.neighbors(u) {
                            let v = link.node as usize;
                            let dist_v = self.distance[v];
                            if dist_v < next_dist {
                                continue;
                            }
                            if dist_v == D::UNVISITED {
                                self.distance[v] = next_dist;
                                self.order.push(link.node);
                                self.sigma[v] = sigma_u;
                                self.first_pred[v] = Neighbor {
                                    node: u_id,
                                    edge: link.edge,
                                };
                                if self.order.len() == target_size {
                                    hit_target = true;
                                }
                            } else {
                                self.sigma[v] += sigma_u;
                                let pool_idx = self.extra_pool.len() as u32;
                                self.extra_pool.push((
                                    Neighbor {
                                        node: u_id,
                                        edge: link.edge,
                                    },
                                    self.extra_head[v],
                                ));
                                self.extra_head[v] = pool_idx;
                            }
                        }
                    } else {
                        for link in topo.neighbors(u) {
                            let v = link.node as usize;
                            if self.distance[v] == next_dist {
                                self.sigma[v] += sigma_u;
                                let pool_idx = self.extra_pool.len() as u32;
                                self.extra_pool.push((
                                    Neighbor {
                                        node: u_id,
                                        edge: link.edge,
                                    },
                                    self.extra_head[v],
                                ));
                                self.extra_head[v] = pool_idx;
                            }
                        }
                    }
                }
                let next_end = self.order.len();
                let count = next_end - layer_end;
                if WITH_NODE_SCORES && count > 0 {
                    total_dist += (count as u64) * next_dist.as_u64();
                    let inv_d = 1.0 / next_dist.as_f64();
                    for _ in 0..count {
                        harmonic += inv_d;
                    }
                }
                if hit_target || count == 0 {
                    break;
                }
                layer_start = layer_end;
                layer_end = next_end;
                next_dist = next_dist.next();
            }
        }

        if WITH_NODE_SCORES {
            let peers = (self.order.len() - 1) as f64;
            let close = peers / total_dist as f64 * (peers / (n - 1) as f64);
            if FUSE {
                let ps = path_scores.as_deref_mut().unwrap();
                ps.closeness[s] = close;
                ps.harmonic[s] = harmonic;
            } else {
                #[cfg(feature = "parallel")]
                {
                    self.source_closeness = close;
                    self.source_harmonic = harmonic;
                }
            }
        }

        // Distance >= 2: propagate edge and node dependencies to predecessors.
        for &w_id in self.order[layer1_end..].iter().rev() {
            let w = w_id as usize;
            let sigma_w = self.sigma[w];
            if !sigma_w.is_finite() {
                self.overflow = true;
                return;
            }
            let delta = self.dependency[w];
            if FUSE || !WITH_NODE_SCORES {
                self.dependency[w] = 0.0;
            }
            let extra = self.extra_head[w];
            if extra == UNVISITED {
                let link = self.first_pred[w];
                let contribution = 1.0 + delta;
                if FUSE {
                    edge_scores.as_deref_mut().unwrap()[link.edge as usize] += contribution;
                } else {
                    #[cfg(feature = "parallel")]
                    {
                        self.edge_ids.push(link.edge);
                        self.edge_vals.push(contribution);
                    }
                }
                self.dependency[link.node as usize] += contribution;
            } else {
                self.extra_head[w] = UNVISITED;
                let factor = 1.0 + delta;
                let first = self.first_pred[w];
                let fp = first.node as usize;
                let c0 = (self.sigma[fp] / sigma_w) * factor;
                if FUSE {
                    edge_scores.as_deref_mut().unwrap()[first.edge as usize] += c0;
                } else {
                    #[cfg(feature = "parallel")]
                    {
                        self.edge_ids.push(first.edge);
                        self.edge_vals.push(c0);
                    }
                }
                self.dependency[fp] += c0;
                let mut cur = extra;
                while cur != UNVISITED {
                    let (link, next_idx) = self.extra_pool[cur as usize];
                    let v = link.node as usize;
                    let c = (self.sigma[v] / sigma_w) * factor;
                    if FUSE {
                        edge_scores.as_deref_mut().unwrap()[link.edge as usize] += c;
                    } else {
                        #[cfg(feature = "parallel")]
                        {
                            self.edge_ids.push(link.edge);
                            self.edge_vals.push(c);
                        }
                    }
                    self.dependency[v] += c;
                    cur = next_idx;
                }
            }
            if FUSE
                && WITH_NODE_SCORES
                && delta != 0.0
                && let Some(ps) = path_scores.as_deref_mut()
            {
                ps.betweenness[w] += delta;
            }
        }

        // Distance == 1: unique predecessor is `source`; only edge score and
        // (for `path_scores`) node betweenness need updating.
        for &w_id in self.order[1..layer1_end].iter().rev() {
            let w = w_id as usize;
            let delta = self.dependency[w];
            if FUSE || !WITH_NODE_SCORES {
                self.dependency[w] = 0.0;
            }
            let contribution = 1.0 + delta;
            let edge = self.first_pred[w].edge;
            if FUSE {
                edge_scores.as_deref_mut().unwrap()[edge as usize] += contribution;
            } else {
                #[cfg(feature = "parallel")]
                {
                    self.edge_ids.push(edge);
                    self.edge_vals.push(contribution);
                }
            }
            if FUSE
                && WITH_NODE_SCORES
                && delta != 0.0
                && let Some(ps) = path_scores.as_deref_mut()
            {
                ps.betweenness[w] += delta;
            }
        }
        debug_assert_eq!(self.dependency[s], 0.0);
    }

    #[cfg(feature = "parallel")]
    fn merge_into<const WITH_NODE_SCORES: bool>(
        &mut self,
        edge_scores: &mut [f64],
        path_scores: Option<&mut PathScores>,
    ) -> Result<(), Error> {
        if self.overflow {
            return Err(Error::Overflow);
        }
        for (&edge, &val) in self.edge_ids.iter().zip(&self.edge_vals) {
            edge_scores[edge as usize] += val;
        }
        if WITH_NODE_SCORES {
            let ps = path_scores.unwrap();
            let s = self.order[0] as usize;
            ps.closeness[s] = self.source_closeness;
            ps.harmonic[s] = self.source_harmonic;
            for &w_id in &self.order[1..] {
                let w = w_id as usize;
                let delta = self.dependency[w];
                self.dependency[w] = 0.0;
                if delta != 0.0 {
                    ps.betweenness[w] += delta;
                }
            }
        }
        Ok(())
    }
}

fn run_edges_unweighted<D: BrandesDist + Send, const WITH_NODE_SCORES: bool>(
    topo: &Topology,
    comp_sizes: &[u32],
    edge_scores: &mut [f64],
    mut path_scores: Option<&mut PathScores>,
) -> Result<(), Error> {
    let n = topo.node_count();

    #[cfg(feature = "parallel")]
    if n >= 256 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let threads = rayon::current_num_threads().max(1);
        let max_by_mem = (256 * 1024 * 1024 / (n * 64).max(1)).max(1);
        let worker_count = threads.min(n).min(max_by_mem).max(1);
        if worker_count > 1 {
            let mut workers: Vec<EdgeBrandesScratch<D>> = (0..worker_count)
                .map(|_| EdgeBrandesScratch::<D>::new(n))
                .collect();
            let mut batch = Vec::with_capacity(worker_count);
            let mut cursor = 0usize;
            while cursor < n {
                batch.clear();
                while batch.len() < worker_count && cursor < n {
                    let s = cursor;
                    cursor += 1;
                    if comp_sizes[s] > 1 {
                        batch.push(s as u32);
                    }
                }
                if batch.is_empty() {
                    break;
                }
                workers[..batch.len()]
                    .par_iter_mut()
                    .zip(batch.par_iter())
                    .with_max_len(1)
                    .for_each(|(w, &s)| {
                        w.run_source::<false, WITH_NODE_SCORES>(
                            topo,
                            s,
                            comp_sizes[s as usize] as usize,
                            None,
                            None,
                        )
                    });
                for w in &mut workers[..batch.len()] {
                    w.merge_into::<WITH_NODE_SCORES>(edge_scores, path_scores.as_deref_mut())?;
                }
            }
            return Ok(());
        }
    }

    let mut scratch = EdgeBrandesScratch::<D>::new(n);
    for (s, &csize_u32) in comp_sizes.iter().enumerate() {
        let csize = csize_u32 as usize;
        if csize <= 1 {
            continue;
        }
        scratch.run_source::<true, WITH_NODE_SCORES>(
            topo,
            s as u32,
            csize,
            Some(edge_scores),
            path_scores.as_deref_mut(),
        );
        if scratch.overflow {
            return Err(Error::Overflow);
        }
    }
    Ok(())
}

pub(super) fn edge_betweenness_unweighted<N, E>(g: &Network<N, E>) -> Result<Vec<f64>, Error> {
    let n = g.node_count();
    if g.edge_count() < n
        && let Some(result) =
            crate::centrality::forest::scores(g, crate::centrality::forest::Score::Edges)
    {
        return Ok(result);
    }
    let mut scores = vec![0.0; g.edge_count()];
    if g.edge_count() == 0 {
        return Ok(scores);
    }
    let topo = g.topology();
    let comp_sizes = component_sizes_topo(topo);
    if n <= u16::MAX as usize {
        run_edges_unweighted::<u16, false>(topo, &comp_sizes, &mut scores, None)?;
    } else {
        run_edges_unweighted::<u32, false>(topo, &comp_sizes, &mut scores, None)?;
    }
    let divisor = n as f64 * (n - 1) as f64;
    for value in &mut scores {
        *value /= divisor;
        if !value.is_finite() {
            return Err(Error::Overflow);
        }
    }
    Ok(scores)
}

pub(super) fn path_scores_unweighted<N, E>(g: &Network<N, E>) -> Result<PathScores, Error> {
    let n = g.node_count();
    let m = g.edge_count();
    let mut result = PathScores {
        closeness: vec![0.0; n],
        harmonic: vec![0.0; n],
        betweenness: vec![0.0; n],
        edge_betweenness: vec![0.0; m],
    };
    if m == 0 {
        return Ok(result);
    }
    let topo = g.topology();
    let comp_sizes = component_sizes_topo(topo);
    let mut edge_scores = std::mem::take(&mut result.edge_betweenness);

    if n <= u16::MAX as usize {
        run_edges_unweighted::<u16, true>(topo, &comp_sizes, &mut edge_scores, Some(&mut result))?;
    } else {
        run_edges_unweighted::<u32, true>(topo, &comp_sizes, &mut edge_scores, Some(&mut result))?;
    }

    let node_divisor = if n <= 2 {
        1.0
    } else {
        (n - 1) as f64 * (n - 2) as f64
    };
    for value in &mut result.betweenness {
        *value /= node_divisor;
        if !value.is_finite() {
            return Err(Error::Overflow);
        }
    }
    let edge_divisor = n as f64 * (n - 1) as f64;
    for value in &mut edge_scores {
        *value /= edge_divisor;
    }
    result.edge_betweenness = edge_scores;
    Ok(result)
}
