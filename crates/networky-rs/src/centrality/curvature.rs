//! Discrete graph curvature on simple undirected networks: Forman–Ricci,
//! augmented Forman–Ricci (with 2-simplices / triangles), and exact
//! Ollivier–Ricci curvature (Ollivier 2009 / Lin–Lu–Yau).
//!
//! Edge curvatures follow the canonical edge order of [`Network::endpoints`].
//! Node curvatures are the arithmetic mean of incident edge curvatures, with
//! `0.0` for isolated nodes. Every routine is deterministic and bit-identical
//! between serial and `--features parallel` builds.

use crate::centrality::Error;
use crate::{Neighbor, Network, Topology};
use std::cmp::Ordering;

/// Unweighted Forman–Ricci curvature per canonical edge `(u, v)`.
///
/// For each undirected edge `(u, v)` in [`Network::endpoints`]:
/// `F(u, v) = 4 - deg(u) - deg(v)`.
/// Returns an empty vector for an edgeless or empty graph.
pub fn forman_ricci<N, E>(g: &Network<N, E>) -> Vec<f64> {
    let topo = g.topology();
    g.endpoints()
        .iter()
        .map(|&(u, v)| {
            let du = topo.degree(u as usize) as f64;
            let dv = topo.degree(v as usize) as f64;
            4.0 - du - dv
        })
        .collect()
}

/// Augmented Forman–Ricci curvature including 2-simplices (triangles) per canonical edge `(u, v)`.
///
/// For each undirected edge `(u, v)` in [`Network::endpoints`]:
/// `F_aug(u, v) = 4 - deg(u) - deg(v) + 3 * |N(u) ∩ N(v)|`,
/// counting shared neighbours via an exact two-pointer merge over sorted CSR
/// adjacency slices in `O(deg(u) + deg(v))` time per edge.
/// Returns an empty vector for an edgeless or empty graph.
pub fn forman_ricci_augmented<N, E>(g: &Network<N, E>) -> Vec<f64> {
    let topo = g.topology();
    g.endpoints()
        .iter()
        .map(|&(u, v)| {
            let nu = topo.neighbors(u as usize);
            let nv = topo.neighbors(v as usize);
            let triangles = count_common_neighbors(nu, nv) as f64;
            4.0 - nu.len() as f64 - nv.len() as f64 + 3.0 * triangles
        })
        .collect()
}

/// Mean incident Forman–Ricci curvature per node (`0.0` for isolated nodes).
pub fn forman_ricci_node<N, E>(g: &Network<N, E>) -> Vec<f64> {
    let edge_curv = forman_ricci(g);
    node_mean_from_edges(g, &edge_curv)
}

/// Mean incident augmented Forman–Ricci curvature per node (`0.0` for isolated nodes).
pub fn forman_ricci_augmented_node<N, E>(g: &Network<N, E>) -> Vec<f64> {
    let edge_curv = forman_ricci_augmented(g);
    node_mean_from_edges(g, &edge_curv)
}

/// Exact Ollivier–Ricci curvature per canonical edge `(u, v)` for laziness `alpha in [0, 1]`.
///
/// Each endpoint `x` carries the lazy random-walk probability measure `mu_x` placing
/// mass `alpha` at `x` and `(1 - alpha) / deg(x)` uniformly on each neighbour of `x`.
/// For every edge `(u, v)` (distance `d(u, v) = 1`), the exact 1-Wasserstein earth mover's
/// distance `W_1(mu_u, mu_v)` is solved over the exact integer shortest-path distances
/// `d(a, b) in {0, 1, 2, 3}` on `{u} ∪ N(u)` vs `{v} ∪ N(v)`, yielding
/// `kappa(u, v) = 1 - W_1(mu_u, mu_v)`.
///
/// Common mass at `a == b` is cancelled first (`d = 0`), leaving a disjoint bipartite
/// transport problem with integer costs in `{1, 2, 3}`, solved exactly via a two-phase
/// primal-dual maximum-flow reduction (`W_1 = 3 M - 2 F_1 - F_2`).
///
/// Under `--features parallel`, edges are evaluated independently across Rayon workers
/// in canonical order, producing bit-for-bit identical results to the serial build.
///
/// Returns [`Error::InvalidParameter`] if `alpha` is non-finite or outside `0.0..=1.0`.
pub fn ollivier_ricci<N, E>(g: &Network<N, E>, alpha: f64) -> Result<Vec<f64>, Error> {
    validate_alpha(alpha)?;
    let m = g.edge_count();
    if m == 0 {
        return Ok(Vec::new());
    }
    if alpha == 1.0 {
        return Ok(vec![0.0; m]);
    }

    let topo = g.topology();
    let endpoints = g.endpoints();

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        Ok(endpoints
            .par_iter()
            .map_init(EdgeScratch::default, |scratch, &(u, v)| {
                ollivier_edge_curvature(topo, u, v, alpha, scratch)
            })
            .collect())
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = EdgeScratch::default();
        Ok(endpoints
            .iter()
            .map(|&(u, v)| ollivier_edge_curvature(topo, u, v, alpha, &mut scratch))
            .collect())
    }
}

/// Mean incident Ollivier–Ricci curvature per node (`0.0` for isolated nodes).
///
/// Returns [`Error::InvalidParameter`] if `alpha` is non-finite or outside `0.0..=1.0`.
pub fn ollivier_ricci_node<N, E>(g: &Network<N, E>, alpha: f64) -> Result<Vec<f64>, Error> {
    let edge_curv = ollivier_ricci(g, alpha)?;
    Ok(node_mean_from_edges(g, &edge_curv))
}

fn validate_alpha(alpha: f64) -> Result<(), Error> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(Error::InvalidParameter("alpha must be finite in 0..=1"));
    }
    Ok(())
}

fn node_mean_from_edges<N, E>(g: &Network<N, E>, edge_vals: &[f64]) -> Vec<f64> {
    g.rows()
        .map(|row| {
            if row.is_empty() {
                0.0
            } else {
                let sum: f64 = row.iter().map(|link| edge_vals[link.edge as usize]).sum();
                sum / row.len() as f64
            }
        })
        .collect()
}

#[inline]
fn count_common_neighbors(a: &[Neighbor], b: &[Neighbor]) -> usize {
    let (mut i, mut j) = (0, 0);
    let mut count = 0;
    while i < a.len() && j < b.len() {
        match a[i].node.cmp(&b[j].node) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

#[inline]
fn has_common_neighbor(a: &[Neighbor], b: &[Neighbor]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].node.cmp(&b[j].node) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => return true,
        }
    }
    false
}

#[derive(Clone, Copy)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: f64,
}

#[derive(Default)]
struct EdgeScratch {
    supply: Vec<(u32, f64)>,
    demand: Vec<(u32, f64)>,
    adj: Vec<Vec<FlowEdge>>,
    level: Vec<u32>,
    cur: Vec<usize>,
    queue: Vec<usize>,
    stack: Vec<(usize, usize)>,
}

impl EdgeScratch {
    fn reset_flow_graph(&mut self, num_nodes: usize) {
        if self.adj.len() < num_nodes {
            self.adj.resize_with(num_nodes, Vec::new);
        }
        for list in &mut self.adj[..num_nodes] {
            list.clear();
        }
        self.level.resize(num_nodes, u32::MAX);
        self.cur.resize(num_nodes, 0);
    }

    #[inline]
    fn add_edge(&mut self, from: usize, to: usize, cap: f64) {
        let rev_from = self.adj[to].len();
        let rev_to = self.adj[from].len();
        self.adj[from].push(FlowEdge {
            to,
            rev: rev_from,
            cap,
        });
        self.adj[to].push(FlowEdge {
            to: from,
            rev: rev_to,
            cap: 0.0,
        });
    }

    /// Run Dinic's max-flow from `source` to `sink`, ignoring edges with `cap <= eps`.
    /// Upon return, `self.level[..num_nodes]` holds the final BFS reachability from
    /// `source` (`!= u32::MAX` iff reachable in the residual graph).
    fn dinic_max_flow(&mut self, num_nodes: usize, source: usize, sink: usize, eps: f64) -> f64 {
        let mut total_flow = 0.0;

        loop {
            // Full BFS from source (do not stop early when sink is reached so that the
            // terminal failed BFS directly yields the exact reachable cut R_A, R_B).
            self.level[..num_nodes].fill(u32::MAX);
            self.level[source] = 0;
            self.queue.clear();
            self.queue.push(source);
            let mut q_head = 0;
            while q_head < self.queue.len() {
                let x = self.queue[q_head];
                q_head += 1;
                let next_lvl = self.level[x] + 1;
                for e in &self.adj[x] {
                    if e.cap > eps && self.level[e.to] == u32::MAX {
                        self.level[e.to] = next_lvl;
                        self.queue.push(e.to);
                    }
                }
            }

            if self.level[sink] == u32::MAX {
                break;
            }

            // Iterative blocking-flow DFS on the level graph.
            self.cur[..num_nodes].fill(0);
            self.stack.clear();
            let mut u = source;

            loop {
                if u == sink {
                    // Find bottleneck capacity along the augmenting path in `self.stack`.
                    let mut bottleneck = f64::INFINITY;
                    let mut first_sat_idx = 0usize;
                    for (pos, &(node, ei)) in self.stack.iter().enumerate() {
                        let cap = self.adj[node][ei].cap;
                        if cap < bottleneck {
                            bottleneck = cap;
                            first_sat_idx = pos;
                        }
                    }

                    if bottleneck > eps {
                        total_flow += bottleneck;
                        for &(node, ei) in &self.stack {
                            let to = self.adj[node][ei].to;
                            let rev = self.adj[node][ei].rev;
                            let rem = self.adj[node][ei].cap - bottleneck;
                            self.adj[node][ei].cap = if rem <= eps { 0.0 } else { rem };
                            self.adj[to][rev].cap += bottleneck;
                        }
                    }

                    // Rewind stack to the earliest saturated edge and continue DFS from its tail.
                    u = self.stack[first_sat_idx].0;
                    self.stack.truncate(first_sat_idx);
                    continue;
                }

                let mut advanced = false;
                while self.cur[u] < self.adj[u].len() {
                    let ei = self.cur[u];
                    let e = self.adj[u][ei];
                    if e.cap > eps && self.level[e.to] == self.level[u] + 1 {
                        self.stack.push((u, ei));
                        u = e.to;
                        advanced = true;
                        break;
                    }
                    self.cur[u] += 1;
                }

                if !advanced {
                    // Dead end in the current level graph.
                    self.level[u] = u32::MAX;
                    let Some((prev, prev_ei)) = self.stack.pop() else {
                        break;
                    };
                    self.cur[prev] = prev_ei + 1;
                    u = prev;
                }
            }
        }

        total_flow
    }
}

/// Compute exact Ollivier–Ricci curvature `1 - W_1(mu_u, mu_v)` for edge `(u, v)`.
///
/// After cancelling common mass at `a == b` (`d = 0`), the residual supply nodes `A`
/// and demand nodes `B` are disjoint with total residual mass `M` and pairwise shortest-path
/// distances `c(a, b) in {1, 2, 3}`.
///
/// Exact two-phase primal-dual proof:
/// - Phase 1 initializes integer dual potentials `phi_a = 1`, `psi_b = 0` (feasible since
///   `c(a, b) >= 1`) and sends maximum flow `F_1` on tight (`c == 1`) edges.
/// - Updating `phi_a += 1` on `R_A` and `psi_b -= 1` on `R_B` (the terminal residual cut)
///   preserves dual feasibility and complementary slackness; Phase 2 sends maximum
///   additional flow `F_2` on the updated tight graph (every augmenting path has exact cost `2`).
/// - One final conceptual dual update sets `phi_a = 3` on all remaining unsaturated supply
///   nodes and `psi_b = 0` on all remaining unsaturated demand nodes. Because every pair
///   has `c(a, b) <= 3`, all remaining mass `M - F_1 - F_2` is transported at exact cost `3`.
/// - By strong duality: `W_1 = 1 * F_1 + 2 * F_2 + 3 * (M - F_1 - F_2) = 3 M - 2 F_1 - F_2`.
fn ollivier_edge_curvature(
    topo: &Topology,
    u: u32,
    v: u32,
    alpha: f64,
    scratch: &mut EdgeScratch,
) -> f64 {
    let u_nbrs = topo.neighbors(u as usize);
    let v_nbrs = topo.neighbors(v as usize);
    let du = u_nbrs.len();
    let dv = v_nbrs.len();
    let one_minus_alpha = 1.0 - alpha;
    let p_u = one_minus_alpha / du as f64;
    let p_v = one_minus_alpha / dv as f64;

    scratch.supply.clear();
    scratch.demand.clear();

    // Cancel mass at endpoints u and v directly.
    const MASS_ZERO_EPS: f64 = 1.0e-15;
    let r_u = alpha - p_v;
    if r_u > MASS_ZERO_EPS {
        scratch.supply.push((u, r_u));
    } else if r_u < -MASS_ZERO_EPS {
        scratch.demand.push((u, -r_u));
    }

    let r_v = p_u - alpha;
    if r_v > MASS_ZERO_EPS {
        scratch.supply.push((v, r_v));
    } else if r_v < -MASS_ZERO_EPS {
        scratch.demand.push((v, -r_v));
    }

    // Two-pointer merge of sorted N(u) and N(v), skipping v in N(u) and u in N(v).
    let common_diff = if du != dv {
        one_minus_alpha * (du.abs_diff(dv) as f64) / ((du as f64) * (dv as f64))
    } else {
        0.0
    };
    let (mut iu, mut iv) = (0, 0);
    while iu < du || iv < dv {
        if iu < du && u_nbrs[iu].node == v {
            iu += 1;
            continue;
        }
        if iv < dv && v_nbrs[iv].node == u {
            iv += 1;
            continue;
        }
        match (iu < du, iv < dv) {
            (true, true) => {
                let nu = u_nbrs[iu].node;
                let nv = v_nbrs[iv].node;
                match nu.cmp(&nv) {
                    Ordering::Less => {
                        if p_u > MASS_ZERO_EPS {
                            scratch.supply.push((nu, p_u));
                        }
                        iu += 1;
                    }
                    Ordering::Greater => {
                        if p_v > MASS_ZERO_EPS {
                            scratch.demand.push((nv, p_v));
                        }
                        iv += 1;
                    }
                    Ordering::Equal => {
                        if common_diff > MASS_ZERO_EPS {
                            if du < dv {
                                scratch.supply.push((nu, common_diff));
                            } else {
                                scratch.demand.push((nu, common_diff));
                            }
                        }
                        iu += 1;
                        iv += 1;
                    }
                }
            }
            (true, false) => {
                if p_u > MASS_ZERO_EPS {
                    scratch.supply.push((u_nbrs[iu].node, p_u));
                }
                iu += 1;
            }
            (false, true) => {
                if p_v > MASS_ZERO_EPS {
                    scratch.demand.push((v_nbrs[iv].node, p_v));
                }
                iv += 1;
            }
            (false, false) => break,
        }
    }

    let p = scratch.supply.len();
    let q = scratch.demand.len();
    if p == 0 || q == 0 {
        return 1.0;
    }

    let sum_s: f64 = scratch.supply.iter().map(|&(_, m)| m).sum();
    let sum_t: f64 = scratch.demand.iter().map(|&(_, m)| m).sum();
    if sum_s <= MASS_ZERO_EPS || sum_t <= MASS_ZERO_EPS {
        return 1.0;
    }

    // Reconcile any O(1e-16) summation rounding between total supply and total demand.
    let mass = 0.5 * (sum_s + sum_t);
    let scale_s = mass / sum_s;
    let scale_t = mass / sum_t;
    for &mut (_, ref mut m) in &mut scratch.supply {
        *m *= scale_s;
    }
    for &mut (_, ref mut m) in &mut scratch.demand {
        *m *= scale_t;
    }

    // Keep supply and demand sorted by node ID for linear-time CSR adjacency matching.
    scratch.supply.sort_unstable_by_key(|&(node, _)| node);
    scratch.demand.sort_unstable_by_key(|&(node, _)| node);

    let source = 0usize;
    let sink = p + q + 1;
    let num_nodes = p + q + 2;
    let inf_cap = 2.0 * mass;
    let eps = 1.0e-14 * mass;

    scratch.reset_flow_graph(num_nodes);

    for i in 0..p {
        let cap = scratch.supply[i].1;
        scratch.add_edge(source, 1 + i, cap);
    }
    for j in 0..q {
        let cap = scratch.demand[j].1;
        scratch.add_edge(1 + p + j, sink, cap);
    }

    // Add Phase-1 tight edges: pairs (a_i, b_j) at exact shortest-path distance 1.
    for i in 0..p {
        let a = scratch.supply[i].0;
        let a_nbrs = topo.neighbors(a as usize);
        if a_nbrs.len() > 8 * q {
            for j in 0..q {
                let b = scratch.demand[j].0;
                if a_nbrs.binary_search_by_key(&b, |link| link.node).is_ok() {
                    scratch.add_edge(1 + i, 1 + p + j, inf_cap);
                }
            }
        } else {
            let (mut ka, mut jb) = (0, 0);
            while ka < a_nbrs.len() && jb < q {
                let na = a_nbrs[ka].node;
                let nb = scratch.demand[jb].0;
                match na.cmp(&nb) {
                    Ordering::Less => ka += 1,
                    Ordering::Greater => jb += 1,
                    Ordering::Equal => {
                        scratch.add_edge(1 + i, 1 + p + jb, inf_cap);
                        ka += 1;
                        jb += 1;
                    }
                }
            }
        }
    }

    // Phase 1: maximum flow on distance-1 edges.
    let f1 = scratch.dinic_max_flow(num_nodes, source, sink, eps);
    if mass - f1 <= eps {
        return 1.0 - f1;
    }

    // Dual update using the exact reachable cut (R_A, R_B) from Phase 1's terminal BFS:
    // 1. Disable cost-1 forward edges from (A \ R_A) to R_B (their reduced cost becomes 1,
    //    and they carry zero flow by definition of the residual cut).
    for i in 0..p {
        let u_node = 1 + i;
        if scratch.level[u_node] == u32::MAX {
            for e in &mut scratch.adj[u_node] {
                if e.to > p && e.to <= p + q && scratch.level[e.to] != u32::MAX {
                    e.cap = 0.0;
                }
            }
        }
    }

    // 2. Add newly tight cost-2 forward edges from R_A to (B \ R_B).
    //    Any such pair cannot be at distance 1 (otherwise j would be in R_B), so
    //    distance == 2 iff a and b share a neighbour (always true when a == u or b == v).
    for i in 0..p {
        if scratch.level[1 + i] == u32::MAX {
            continue;
        }
        let a = scratch.supply[i].0;
        let a_nbrs = topo.neighbors(a as usize);
        for j in 0..q {
            if scratch.level[1 + p + j] != u32::MAX {
                continue;
            }
            let b = scratch.demand[j].0;
            let dist_two = a == u || b == v || has_common_neighbor(a_nbrs, topo.neighbors(b as usize));
            if dist_two {
                scratch.add_edge(1 + i, 1 + p + j, inf_cap);
            }
        }
    }

    // Phase 2: maximum additional flow along cost-2 tight augmenting paths.
    let f2 = scratch.dinic_max_flow(num_nodes, source, sink, eps);

    // Exact 1-Wasserstein distance by strong duality: W_1 = 3*M - 2*F_1 - F_2.
    let w1 = (3.0 * mass - 2.0 * f1 - f2).max(0.0);
    1.0 - w1
}
