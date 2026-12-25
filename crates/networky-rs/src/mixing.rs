//! Incremental role-mixing assortativity (`O(d_u + d_v)` node-role swaps on fixed
//! CSR topology) and `O(1)` simple-graph edge rewiring backed by the shared `EdgeSet`.
//!
//! Designed for role-mixed and assortativity-controlled topologies:
//! - [`RoleMixing`] tracks exact integer mixing counts $C_{ab}$ and Newman discrete
//!   attribute assortativity $A_G$ on a fixed [`Network`], evaluating or applying
//!   role swaps $r_u \leftrightarrow r_v$ in $O(d_u + d_v)$ time with zero CSR rebuild.
//! - [`EdgeRewirer`] executes $O(1)$ simple-graph edge additions, removals, endpoint
//!   rewires, and Maslov–Sneppen degree-preserving double-edge swaps using `EdgeSet`,
//!   rebuilding the CSR [`Network`] once at the end in $O(n + m)$ time.

use crate::edge_set::EdgeSet;
use crate::generators::Mulberry32;
use crate::{Network, NetworkError, endpoints, pack_edge, sort_edge_pairs};
use NetworkError::{InvalidParameter, UnknownNode};

/// Exact incremental tracker for Newman's discrete attribute (role) assortativity
/// on a fixed undirected [`Network`].
///
/// Each undirected edge `{u, v}` contributes `+1` to `counts[r_u * R + r_v]` and
/// `+1` to `counts[r_v * R + r_u]` (so same-role edges contribute `+2` on the
/// diagonal). All counts are maintained in exact integer arithmetic so long swap
/// sequences accumulate zero floating-point drift.
#[derive(Clone, Debug)]
pub struct RoleMixing {
    num_roles: usize,
    roles: Vec<u32>,
    counts: Vec<u64>,
    role_degrees: Vec<u64>,
    diag: u64,
    sum_deg_sq: u128,
    two_m: u64,
}

impl RoleMixing {
    /// Initialize exact role-mixing state in `O(n + m)` time on a fixed topology.
    pub fn new<N, E>(
        g: &Network<N, E>,
        num_roles: usize,
        roles: Vec<u32>,
    ) -> Result<Self, NetworkError> {
        if num_roles == 0 {
            return Err(InvalidParameter {
                field: "num_roles",
                reason: "must be at least 1",
            });
        }
        if roles.len() != g.node_count() {
            return Err(InvalidParameter {
                field: "roles",
                reason: "length must match node_count",
            });
        }
        let max_role = u32::try_from(num_roles).unwrap_or(u32::MAX);
        if roles.iter().any(|&r| r >= max_role) {
            return Err(InvalidParameter {
                field: "roles",
                reason: "contains a role ID outside 0..num_roles",
            });
        }

        let matrix_len = num_roles
            .checked_mul(num_roles)
            .ok_or(NetworkError::TooLarge)?;
        let mut counts = vec![0u64; matrix_len];
        let mut role_degrees = vec![0u64; num_roles];
        let mut diag = 0u64;

        for &(u, v) in g.endpoints() {
            let ru = roles[u as usize] as usize;
            let rv = roles[v as usize] as usize;
            role_degrees[ru] += 1;
            role_degrees[rv] += 1;
            if ru == rv {
                counts[ru * num_roles + ru] += 2;
                diag += 2;
            } else {
                counts[ru * num_roles + rv] += 1;
                counts[rv * num_roles + ru] += 1;
            }
        }

        let sum_deg_sq: u128 = role_degrees
            .iter()
            .map(|&d| u128::from(d) * u128::from(d))
            .sum();
        let two_m = (g.edge_count() as u64)
            .checked_mul(2)
            .ok_or(NetworkError::TooLarge)?;

        Ok(Self {
            num_roles,
            roles,
            counts,
            role_degrees,
            diag,
            sum_deg_sq,
            two_m,
        })
    }

    #[inline]
    fn assortativity_from(two_m: u64, diag: u64, sum_deg_sq: u128) -> f64 {
        let t = i128::from(two_m);
        let sq = sum_deg_sq as i128;
        let denom = t * t - sq;
        if denom == 0 {
            return 0.0;
        }
        let num = t * i128::from(diag) - sq;
        (num as f64 / denom as f64).clamp(-1.0, 1.0)
    }

    /// Current Newman discrete attribute assortativity `A_G` in `[-1.0, 1.0]`
    /// (`0.0` if edgeless or all edge endpoints share a single role).
    #[inline]
    pub fn assortativity(&self) -> f64 {
        Self::assortativity_from(self.two_m, self.diag, self.sum_deg_sq)
    }

    /// Number of discrete roles `R`.
    #[inline]
    pub fn num_roles(&self) -> usize {
        self.num_roles
    }

    /// Current role assignment indexed by node ID.
    #[inline]
    pub fn roles(&self) -> &[u32] {
        &self.roles
    }

    /// Consume the tracker and return the final role assignment.
    #[inline]
    pub fn into_roles(self) -> Vec<u32> {
        self.roles
    }

    /// Row-major `R x R` directed half-edge count matrix `C[a * R + b]`.
    #[inline]
    pub fn mixing_counts(&self) -> &[u64] {
        &self.counts
    }

    /// Total degree summed over nodes of each role (`sum_b C[a * R + b]`).
    #[inline]
    pub fn role_degrees(&self) -> &[u64] {
        &self.role_degrees
    }

    /// Evaluate the exact Newman assortativity that would result from swapping
    /// `roles[u]` and `roles[v]` in `O(d_u + d_v)` time without mutating state.
    pub fn preview_swap<N, E>(
        &self,
        g: &Network<N, E>,
        u: u32,
        v: u32,
    ) -> Result<f64, NetworkError> {
        let u_row = g.neighbors(u).ok_or(UnknownNode(u))?;
        let v_row = g.neighbors(v).ok_or(UnknownNode(v))?;
        if g.node_count() != self.roles.len() {
            return Err(InvalidParameter {
                field: "g",
                reason: "node_count must match RoleMixing",
            });
        }
        let ru = self.roles[u as usize];
        let rv = self.roles[v as usize];
        if u == v || ru == rv {
            return Ok(self.assortativity());
        }

        let mut u_same_ru = 0i64;
        let mut u_same_rv = 0i64;
        for link in u_row {
            let w = link.node;
            if w == v {
                continue;
            }
            let rw = self.roles[w as usize];
            if rw == ru {
                u_same_ru += 1;
            } else if rw == rv {
                u_same_rv += 1;
            }
        }

        let mut v_same_ru = 0i64;
        let mut v_same_rv = 0i64;
        for link in v_row {
            let w = link.node;
            if w == u {
                continue;
            }
            let rw = self.roles[w as usize];
            if rw == ru {
                v_same_ru += 1;
            } else if rw == rv {
                v_same_rv += 1;
            }
        }

        let delta_diag = 2 * ((u_same_rv - u_same_ru) + (v_same_ru - v_same_rv));
        let new_diag = (self.diag as i64 + delta_diag) as u64;

        let du = u_row.len() as u64;
        let dv = v_row.len() as u64;
        let old_sa = self.role_degrees[ru as usize];
        let old_sb = self.role_degrees[rv as usize];
        let new_sa = old_sa - du + dv;
        let new_sb = old_sb - dv + du;
        let new_sq = self.sum_deg_sq
            - u128::from(old_sa) * u128::from(old_sa)
            - u128::from(old_sb) * u128::from(old_sb)
            + u128::from(new_sa) * u128::from(new_sa)
            + u128::from(new_sb) * u128::from(new_sb);

        Ok(Self::assortativity_from(self.two_m, new_diag, new_sq))
    }

    /// Swap `roles[u]` and `roles[v]` and update the exact mixing matrix and
    /// assortativity in `O(d_u + d_v)` time with zero CSR rebuild.
    /// Returns the updated Newman assortativity.
    pub fn swap_roles<N, E>(
        &mut self,
        g: &Network<N, E>,
        u: u32,
        v: u32,
    ) -> Result<f64, NetworkError> {
        let u_row = g.neighbors(u).ok_or(UnknownNode(u))?;
        let v_row = g.neighbors(v).ok_or(UnknownNode(v))?;
        if g.node_count() != self.roles.len() {
            return Err(InvalidParameter {
                field: "g",
                reason: "node_count must match RoleMixing",
            });
        }
        let ru_u32 = self.roles[u as usize];
        let rv_u32 = self.roles[v as usize];
        if u == v || ru_u32 == rv_u32 {
            return Ok(self.assortativity());
        }

        let r = self.num_roles;
        let a = ru_u32 as usize;
        let b = rv_u32 as usize;
        let mut delta_diag = 0i64;

        for link in u_row {
            let w = link.node;
            if w == v {
                continue;
            }
            let c = self.roles[w as usize] as usize;
            // Edge {u, w}: {a, c} -> {b, c}
            if a == c {
                self.counts[a * r + a] -= 2;
                delta_diag -= 2;
            } else {
                self.counts[a * r + c] -= 1;
                self.counts[c * r + a] -= 1;
            }
            if b == c {
                self.counts[b * r + b] += 2;
                delta_diag += 2;
            } else {
                self.counts[b * r + c] += 1;
                self.counts[c * r + b] += 1;
            }
        }

        for link in v_row {
            let w = link.node;
            if w == u {
                continue;
            }
            let c = self.roles[w as usize] as usize;
            // Edge {v, w}: {b, c} -> {a, c}
            if b == c {
                self.counts[b * r + b] -= 2;
                delta_diag -= 2;
            } else {
                self.counts[b * r + c] -= 1;
                self.counts[c * r + b] -= 1;
            }
            if a == c {
                self.counts[a * r + a] += 2;
                delta_diag += 2;
            } else {
                self.counts[a * r + c] += 1;
                self.counts[c * r + a] += 1;
            }
        }

        self.diag = (self.diag as i64 + delta_diag) as u64;
        let du = u_row.len() as u64;
        let dv = v_row.len() as u64;
        let old_sa = self.role_degrees[a];
        let old_sb = self.role_degrees[b];
        let new_sa = old_sa - du + dv;
        let new_sb = old_sb - dv + du;
        self.role_degrees[a] = new_sa;
        self.role_degrees[b] = new_sb;
        self.sum_deg_sq = self.sum_deg_sq
            - u128::from(old_sa) * u128::from(old_sa)
            - u128::from(old_sb) * u128::from(old_sb)
            + u128::from(new_sa) * u128::from(new_sa)
            + u128::from(new_sb) * u128::from(new_sb);
        self.roles.swap(u as usize, v as usize);

        Ok(self.assortativity())
    }

    /// Deterministically propose up to `max_proposals` random node-pair role swaps
    /// using Mulberry32, accepting any swap that moves [`Self::assortativity`]
    /// strictly closer to `target_assortativity`. Returns the number of accepted swaps.
    pub fn greedy_sweep<N, E>(
        &mut self,
        g: &Network<N, E>,
        target_assortativity: f64,
        max_proposals: usize,
        seed: u32,
    ) -> Result<usize, NetworkError> {
        if !target_assortativity.is_finite() || !(-1.0..=1.0).contains(&target_assortativity) {
            return Err(InvalidParameter {
                field: "target_assortativity",
                reason: "must be finite and in -1.0..=1.0",
            });
        }
        if g.node_count() != self.roles.len() {
            return Err(InvalidParameter {
                field: "g",
                reason: "node_count must match RoleMixing",
            });
        }
        let n = g.node_count();
        if n < 2 || self.two_m == 0 || self.num_roles < 2 {
            return Ok(0);
        }

        let mut rng = Mulberry32(seed);
        let nf = n as f64;
        let mut current = self.assortativity();
        let mut current_err = (current - target_assortativity).abs();
        let mut accepted = 0usize;

        for _ in 0..max_proposals {
            if current_err == 0.0 {
                break;
            }
            let u = ((rng.unit() * nf) as u32).min(n as u32 - 1);
            let v = ((rng.unit() * nf) as u32).min(n as u32 - 1);
            if u == v || self.roles[u as usize] == self.roles[v as usize] {
                continue;
            }
            let candidate = self.preview_swap(g, u, v)?;
            let cand_err = (candidate - target_assortativity).abs();
            if cand_err < current_err {
                current = self.swap_roles(g, u, v)?;
                current_err = (current - target_assortativity).abs();
                accepted += 1;
            }
        }
        Ok(accepted)
    }
}

/// One-shot Newman discrete attribute assortativity `A_G` for `roles` on `g`.
pub fn role_assortativity<N, E>(
    g: &Network<N, E>,
    num_roles: usize,
    roles: &[u32],
) -> Result<f64, NetworkError> {
    RoleMixing::new(g, num_roles, roles.to_vec()).map(|m| m.assortativity())
}

/// Fast batch simple-graph edge editor & rewirer backed by the shared open-addressed
/// `EdgeSet`. Executes simple-graph membership checks, additions, removals,
/// endpoint rewires, and Maslov–Sneppen degree-preserving double-edge swaps in `O(1)`
/// time per operation, rebuilding the CSR [`Network`] once at the end in `O(n + m)`.
pub struct EdgeRewirer {
    nodes: u32,
    edges: Vec<(u32, u32)>,
    edge_set: EdgeSet,
}

impl EdgeRewirer {
    /// Start an empty simple graph with `nodes` vertices and pre-sized capacity.
    pub fn with_capacity(nodes: u32, edge_capacity: usize) -> Result<Self, NetworkError> {
        let mut edges = Vec::new();
        edges
            .try_reserve_exact(edge_capacity)
            .map_err(|_| NetworkError::TooLarge)?;
        Ok(Self {
            nodes,
            edges,
            edge_set: EdgeSet::with_capacity(edge_capacity)?,
        })
    }

    /// Copy the topology of `g` into an `O(1)`-rewirable edge set.
    pub fn from_network<N, E>(g: &Network<N, E>) -> Result<Self, NetworkError> {
        let nodes = u32::try_from(g.node_count()).map_err(|_| NetworkError::TooLarge)?;
        let edges = g.endpoints().to_vec();
        let edge_set = EdgeSet::from_edges(&edges)?;
        Ok(Self {
            nodes,
            edges,
            edge_set,
        })
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes as usize
    }

    #[inline]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Current unordered edge list (canonical `(min, max)` pairs, arbitrary order).
    #[inline]
    pub fn edges(&self) -> &[(u32, u32)] {
        &self.edges
    }

    /// Check whether undirected edge `{u, v}` exists in `O(1)` time.
    #[inline]
    pub fn contains(&self, u: u32, v: u32) -> bool {
        if u == v || u >= self.nodes || v >= self.nodes {
            return false;
        }
        self.edge_set.contains(pack_edge(u.min(v), u.max(v)))
    }

    /// Insert undirected edge `{u, v}` in `O(1)` amortized time.
    /// Returns `Ok(true)` if inserted, `Ok(false)` if already present.
    pub fn add_edge(&mut self, u: u32, v: u32) -> Result<bool, NetworkError> {
        let (a, b) = endpoints(self.nodes, u, v)?;
        let key = pack_edge(a, b);
        if self.edge_set.try_insert(key)? {
            self.edges.push((a, b));
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Remove the edge at position `idx` in `O(1)` time via swap-remove.
    pub fn remove_edge_at(&mut self, idx: usize) -> Option<(u32, u32)> {
        if idx >= self.edges.len() {
            return None;
        }
        let edge = self.edges.swap_remove(idx);
        let removed = self.edge_set.remove(pack_edge(edge.0, edge.1));
        debug_assert!(removed);
        Some(edge)
    }

    /// Attempt an `O(1)` Maslov–Sneppen degree-preserving double-edge swap on
    /// `edges[idx_a] = (u, v)` and `edges[idx_b] = (x, y)`:
    /// - `flip == false`: proposes `(u, y)` and `(x, v)`.
    /// - `flip == true`: proposes `(u, x)` and `(v, y)`.
    ///
    /// Rejects (returning `false` with no mutation) if `idx_a == idx_b`, either index
    /// is out of bounds, the four endpoints are not distinct, or either proposed edge
    /// already exists. Preserves exact node degrees and simple-graph invariants.
    pub fn try_double_edge_swap(&mut self, idx_a: usize, idx_b: usize, flip: bool) -> bool {
        if idx_a == idx_b || idx_a >= self.edges.len() || idx_b >= self.edges.len() {
            return false;
        }
        let (u, v) = self.edges[idx_a];
        let (x, y) = self.edges[idx_b];
        if u == x || u == y || v == x || v == y {
            return false;
        }
        let (p1, p2) = if flip {
            ((u.min(x), u.max(x)), (v.min(y), v.max(y)))
        } else {
            ((u.min(y), u.max(y)), (x.min(v), x.max(v)))
        };
        let k1 = pack_edge(p1.0, p1.1);
        let k2 = pack_edge(p2.0, p2.1);
        if self.edge_set.contains(k1) || self.edge_set.contains(k2) {
            return false;
        }
        self.edge_set.remove(pack_edge(u, v));
        self.edge_set.remove(pack_edge(x, y));
        let ins1 = self.edge_set.insert_within_capacity(k1);
        let ins2 = self.edge_set.insert_within_capacity(k2);
        debug_assert!(ins1 && ins2);
        self.edges[idx_a] = p1;
        self.edges[idx_b] = p2;
        true
    }

    /// Attempt to rewire one endpoint of `edges[idx]` to `new_target` in `O(1)` time.
    /// Keeps the smaller endpoint when `keep_first` is `true`, otherwise the larger.
    /// Rejects self-loops, out-of-bounds targets, and duplicate edges.
    pub fn try_rewire_endpoint(&mut self, idx: usize, keep_first: bool, new_target: u32) -> bool {
        if idx >= self.edges.len() || new_target >= self.nodes {
            return false;
        }
        let (a, b) = self.edges[idx];
        let anchor = if keep_first { a } else { b };
        if new_target == anchor {
            return false;
        }
        let pair = (anchor.min(new_target), anchor.max(new_target));
        let new_key = pack_edge(pair.0, pair.1);
        if self.edge_set.contains(new_key) {
            return false;
        }
        self.edge_set.remove(pack_edge(a, b));
        let ins = self.edge_set.insert_within_capacity(new_key);
        debug_assert!(ins);
        self.edges[idx] = pair;
        true
    }

    /// Run `proposals` deterministic Mulberry32 degree-preserving double-edge swap
    /// proposals in `O(proposals)` time. Returns the number of accepted swaps.
    pub fn rewire_degree_preserving(&mut self, proposals: usize, seed: u32) -> usize {
        let m = self.edges.len();
        if m < 2 || proposals == 0 {
            return 0;
        }
        let mut rng = Mulberry32(seed);
        let mf = m as f64;
        let mut accepted = 0usize;
        for _ in 0..proposals {
            let i = ((rng.unit() * mf) as usize).min(m - 1);
            let j = ((rng.unit() * mf) as usize).min(m - 1);
            let flip = rng.unit() < 0.5;
            if self.try_double_edge_swap(i, j, flip) {
                accepted += 1;
            }
        }
        accepted
    }

    /// Deterministically add simple undirected edges strictly between nodes with
    /// distinct roles (`roles[u] != roles[v]`) until `edge_count() >= target_edges`
    /// or `max_attempts` proposals are exhausted. Returns the number of edges added.
    pub fn add_inter_role_edges(
        &mut self,
        roles: &[u32],
        target_edges: usize,
        max_attempts: usize,
        seed: u32,
    ) -> Result<usize, NetworkError> {
        if roles.len() != self.nodes as usize {
            return Err(InvalidParameter {
                field: "roles",
                reason: "length must match node_count",
            });
        }
        let n = self.nodes;
        if n < 2 || self.edges.len() >= target_edges || max_attempts == 0 {
            return Ok(0);
        }
        let mut rng = Mulberry32(seed);
        let nf = f64::from(n);
        let mut added = 0usize;
        for _ in 0..max_attempts {
            if self.edges.len() >= target_edges {
                break;
            }
            let u = ((rng.unit() * nf) as u32).min(n - 1);
            let v = ((rng.unit() * nf) as u32).min(n - 1);
            if u == v || roles[u as usize] == roles[v as usize] {
                continue;
            }
            if self.add_edge(u, v)? {
                added += 1;
            }
        }
        Ok(added)
    }

    /// Consume the rewirer and build a canonical CSR [`Network`] in a single
    /// `O(n + m)` pass using bucket sort and `Network::from_sorted_unique_edges`.
    pub fn build(mut self) -> Result<Network, NetworkError> {
        sort_edge_pairs(self.nodes as usize, &mut self.edges);
        Network::from_sorted_unique_edges(self.nodes, self.edges)
    }
}
