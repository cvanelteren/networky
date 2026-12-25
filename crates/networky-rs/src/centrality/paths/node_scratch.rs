//! Reusable two-tier Brandes scratch and degree-1 pendant caching for
//! unweighted node betweenness.

use super::{BrandesDist, UNVISITED};
use crate::CompactAdj;
use crate::centrality::Error;

/// Reusable two-tier Brandes scratch for unweighted node betweenness.
///
/// Uses `u16` distances for all graphs up to 65,534 nodes (2 B/node: 6 KiB at
/// `N = 3_000`, 20 KiB at `N = 10_000` — L1d-resident) with single-branch settled
/// pruning (`dist_v < next`), specialized Layer-0 expansion, layer-split backward
/// accumulation (zero `distance > 1` branch), inline first predecessor, and
/// tie-only `extra_pool`. Fixed per-worker state is 30 B/node (300 KiB at `N = 10_000`).
pub(super) struct NodeBrandesScratch<D: BrandesDist> {
    distance: Vec<D>,
    pub(super) order: Vec<u32>,
    sigma: Vec<f64>,
    dependency: Vec<f64>,
    first_pred: Vec<u32>,
    extra_head: Vec<u32>,
    extra_pool: Vec<(u32, u32)>,
    pub(super) overflow: bool,
}

impl<D: BrandesDist> NodeBrandesScratch<D> {
    pub(super) fn new(n: usize) -> Self {
        Self {
            distance: vec![D::UNVISITED; n],
            order: Vec::with_capacity(n),
            sigma: vec![0.0; n],
            dependency: vec![0.0; n],
            first_pred: vec![0; n],
            extra_head: vec![UNVISITED; n],
            extra_pool: Vec::new(),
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
    }

    pub(super) fn run_source<const FUSE: bool, const ENDPOINTS: bool>(
        &mut self,
        adj: &CompactAdj<'_>,
        source: u32,
        target_size: usize,
        mut scores: Option<&mut [f64]>,
    ) {
        self.reset();

        let s = source as usize;
        self.distance[s] = D::ZERO;
        self.sigma[s] = 1.0;
        self.order.push(source);

        // Layer 0 -> Layer 1: every neighbour of `source` is distinct and unvisited,
        // has sigma = 1.0, and enters layer 1 at distance 1.
        for &v_id in adj.neighbors(s) {
            let v = v_id as usize;
            self.distance[v] = D::ONE;
            self.order.push(v_id);
            self.sigma[v] = 1.0;
        }
        let layer1_end = self.order.len();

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
                        for &v_id in adj.neighbors(u) {
                            let v = v_id as usize;
                            let dist_v = self.distance[v];
                            // Single compare prunes 70-90% of edges (settled nodes with dist_v < next_dist).
                            if dist_v < next_dist {
                                continue;
                            }
                            if dist_v == D::UNVISITED {
                                self.distance[v] = next_dist;
                                self.order.push(v_id);
                                self.sigma[v] = sigma_u;
                                self.first_pred[v] = u_id;
                                if self.order.len() == target_size {
                                    hit_target = true;
                                }
                            } else {
                                self.sigma[v] += sigma_u;
                                let pool_idx = self.extra_pool.len() as u32;
                                self.extra_pool.push((u_id, self.extra_head[v]));
                                self.extra_head[v] = pool_idx;
                            }
                        }
                    } else {
                        // Every node in this component is already discovered; only ties
                        // into the final distance layer `next_dist` can still occur.
                        for &v_id in adj.neighbors(u) {
                            let v = v_id as usize;
                            if self.distance[v] == next_dist {
                                self.sigma[v] += sigma_u;
                                let pool_idx = self.extra_pool.len() as u32;
                                self.extra_pool.push((u_id, self.extra_head[v]));
                                self.extra_head[v] = pool_idx;
                            }
                        }
                    }
                }
                let next_end = self.order.len();
                if hit_target || next_end == layer_end {
                    break;
                }
                layer_start = layer_end;
                layer_end = next_end;
                next_dist = next_dist.next();
            }
        }

        if FUSE && ENDPOINTS {
            scores.as_deref_mut().unwrap()[s] += (self.order.len() - 1) as f64;
        }

        // Distance >= 2: push dependency back to predecessors.
        for &w_id in self.order[layer1_end..].iter().rev() {
            let w = w_id as usize;
            let sigma_w = self.sigma[w];
            if !sigma_w.is_finite() {
                self.overflow = true;
                return;
            }
            let delta = self.dependency[w];
            if FUSE {
                self.dependency[w] = 0.0;
                if ENDPOINTS {
                    scores.as_deref_mut().unwrap()[w] += delta + 1.0;
                } else if delta != 0.0 {
                    scores.as_deref_mut().unwrap()[w] += delta;
                }
            }
            let extra = self.extra_head[w];
            if extra == UNVISITED {
                // Unique predecessor implies sigma[first_pred[w]] == sigma[w],
                // so (sigma[v] / sigma[w]) * (1.0 + delta) == 1.0 + delta bit-for-bit.
                self.dependency[self.first_pred[w] as usize] += 1.0 + delta;
            } else {
                self.extra_head[w] = UNVISITED;
                let factor = 1.0 + delta;
                let fp = self.first_pred[w] as usize;
                self.dependency[fp] += (self.sigma[fp] / sigma_w) * factor;
                let mut cur = extra;
                while cur != UNVISITED {
                    let (v_id, next_idx) = self.extra_pool[cur as usize];
                    let v = v_id as usize;
                    self.dependency[v] += (self.sigma[v] / sigma_w) * factor;
                    cur = next_idx;
                }
            }
        }

        // Distance == 1: sigma is 1.0 and unique predecessor is `source`.
        if FUSE {
            let out = scores.unwrap();
            for &w_id in self.order[1..layer1_end].iter().rev() {
                let w = w_id as usize;
                let delta = self.dependency[w];
                self.dependency[w] = 0.0;
                if ENDPOINTS {
                    out[w] += delta + 1.0;
                } else if delta != 0.0 {
                    out[w] += delta;
                }
            }
        }
        debug_assert_eq!(self.dependency[s], 0.0);
    }

    #[cfg(feature = "parallel")]
    pub(super) fn merge_into<const ENDPOINTS: bool>(&mut self, scores: &mut [f64]) -> Result<(), Error> {
        if self.overflow {
            return Err(Error::Overflow);
        }
        if ENDPOINTS {
            scores[self.order[0] as usize] += (self.order.len() - 1) as f64;
        }
        for &w_id in &self.order[1..] {
            let w = w_id as usize;
            let delta = self.dependency[w];
            self.dependency[w] = 0.0;
            if ENDPOINTS {
                scores[w] += delta + 1.0;
            } else if delta != 0.0 {
                scores[w] += delta;
            }
        }
        Ok(())
    }

    /// Extract reusable dependency data for parent node `q` (which has >= 1
    /// degree-1 pendant neighbour) and reset `self.dependency` to zero.
    pub(super) fn extract_cached_parent<const ENDPOINTS: bool>(
        &mut self,
        adj: &CompactAdj<'_>,
    ) -> Result<CachedParent, Error> {
        if self.overflow {
            return Err(Error::Overflow);
        }
        let q = self.order[0] as usize;
        let nbrs = adj.neighbors(q);
        let mut nbr_deltas = Vec::with_capacity(nbrs.len());
        for &v_id in nbrs {
            nbr_deltas.push((v_id, self.dependency[v_id as usize]));
        }
        let comp_size = self.order.len();
        let mut nonzero = Vec::new();
        let mut order = Vec::new();
        let mut deltas = Vec::new();
        if ENDPOINTS {
            order.reserve_exact(comp_size - 1);
            deltas.reserve_exact(comp_size - 1);
            for &w_id in &self.order[1..] {
                let w = w_id as usize;
                let d = self.dependency[w];
                self.dependency[w] = 0.0;
                order.push(w_id);
                deltas.push(d);
            }
        } else {
            for &w_id in &self.order[1..] {
                let w = w_id as usize;
                let d = self.dependency[w];
                self.dependency[w] = 0.0;
                if d != 0.0 {
                    nonzero.push((w_id, d));
                }
            }
        }
        Ok(CachedParent {
            comp_size,
            nbr_deltas,
            nonzero,
            order,
            deltas,
        })
    }
}

/// Bit-exact cached Brandes dependencies for a non-pendant node `q` shared across
/// `q` itself and all its degree-1 pendant neighbours `p`.
///
/// For any degree-1 pendant `p` with unique neighbour `q` in a component of size >= 3:
/// - Every `w != p, q` has identical `sigma`, predecessor DAG, reverse-BFS order, and
///   `delta_p[w] == delta_q[w]` bit-for-bit.
/// - `delta_p[q]` is the exact reverse-CSR-order sum of `1.0 + delta_q[v]` over
///   `v in N(q) \ {p}`.
pub(super) struct CachedParent {
    comp_size: usize,
    nbr_deltas: Vec<(u32, f64)>,
    /// Used when `ENDPOINTS == false`: `(w, delta_q[w])` for non-zero deltas.
    nonzero: Vec<(u32, f64)>,
    /// Used when `ENDPOINTS == true`: `order_q[1..]` and corresponding `delta_q[w]`.
    order: Vec<u32>,
    deltas: Vec<f64>,
}

impl CachedParent {
    pub(super) fn merge_parent<const ENDPOINTS: bool>(&self, parent: u32, scores: &mut [f64]) {
        if ENDPOINTS {
            scores[parent as usize] += (self.comp_size - 1) as f64;
            for (&w_id, &delta) in self.order.iter().zip(&self.deltas) {
                scores[w_id as usize] += delta + 1.0;
            }
        } else {
            for &(w_id, delta) in &self.nonzero {
                scores[w_id as usize] += delta;
            }
        }
    }

    pub(super) fn merge_pendant<const ENDPOINTS: bool>(
        &self,
        pendant: u32,
        parent: u32,
        scores: &mut [f64],
    ) {
        let mut delta_p_q = 0.0f64;
        for &(v_id, d_v) in self.nbr_deltas.iter().rev() {
            if v_id != pendant {
                delta_p_q += 1.0 + d_v;
            }
        }
        if ENDPOINTS {
            scores[pendant as usize] += (self.comp_size - 1) as f64;
            scores[parent as usize] += delta_p_q + 1.0;
            for (&w_id, &delta) in self.order.iter().zip(&self.deltas) {
                if w_id != pendant {
                    scores[w_id as usize] += delta + 1.0;
                }
            }
        } else {
            for &(w_id, delta) in &self.nonzero {
                scores[w_id as usize] += delta;
            }
            scores[parent as usize] += delta_p_q;
        }
    }
}

/// Detect all degree-1 pendant vertices in components of size >= 3 and return
/// `(pendant_parent, uses_left, total_pendants)`.
pub(super) fn detect_pendants(
    adj: &CompactAdj<'_>,
    comp_sizes: &[u32],
) -> (Vec<u32>, Vec<u32>, usize) {
    let n = adj.node_count();
    let mut pendant_parent = vec![UNVISITED; n];
    let mut uses_left = vec![0u32; n];
    let mut total = 0usize;
    for u in 0..n {
        if comp_sizes[u] >= 3 && adj.degree(u) == 1 {
            let q = adj.neighbors(u)[0];
            pendant_parent[u] = q;
            let slot = &mut uses_left[q as usize];
            if *slot == 0 {
                *slot = 2; // 1 for q itself + 1 for this pendant
            } else {
                *slot += 1;
            }
            total += 1;
        }
    }
    (pendant_parent, uses_left, total)
}
