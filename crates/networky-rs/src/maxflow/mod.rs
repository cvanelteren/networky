//! Exact, deterministic network flow, minimum cut, and min-cost flow algorithms.
//!
//! Includes:
//! - [`dinic_max_flow`] (iterative flat-CSR Dinic with exact `i64` fast path and `f64` path)
//! - [`edmonds_karp`] (shortest augmenting path max-flow)
//! - [`maximum_flow`] / [`maximum_flow_by`] and [`minimum_cut`] / [`minimum_cut_by`] on [`Network`]
//! - [`global_min_cut`] / [`global_min_cut_by`] (Stoer–Wagner global minimum cut)
//! - [`gomory_hu_tree`] / [`gomory_hu_tree_by`] (Gusfield/Gomory–Hu all-pairs min-cut tree)
//! - [`min_cost_max_flow`], [`min_cost_flow`], and [`min_cost_flow_with_demands`]
//!   (Successive Shortest Augmenting Path with Dijkstra + Johnson potentials & SPFA)

use crate::{DiNetwork, Network};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::fmt;

mod residual;
mod dinic;
mod edmonds_karp;
mod cuts;
mod min_cost;

use dinic::{DinicScratch, run_dinic_f64, run_dinic_i64, validate_st};
use residual::*;

pub use dinic::dinic_max_flow;
pub use edmonds_karp::edmonds_karp;
pub use cuts::{global_min_cut, global_min_cut_by, gomory_hu_tree, gomory_hu_tree_by};
pub use min_cost::{min_cost_max_flow, min_cost_flow, min_cost_flow_with_demands};

const NORM_EPS: f64 = 16.0 * f64::EPSILON;
const NONE_U32: u32 = u32::MAX;
const NONE_USIZE: usize = usize::MAX;
const INF_I128: i128 = i128::MAX / 4;

/// Errors returned by network flow and minimum cut algorithms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowError {
    /// A referenced node ID is outside `0..node_count`.
    UnknownNode(u32),
    /// Source and sink refer to the same node.
    SameSourceSink(u32),
    /// A capacity or weight is negative, NaN, infinite, or non-integral where an integer is required.
    InvalidCapacity,
    /// A negative-cost directed cycle was detected in a min-cost flow network.
    NegativeCycle,
    /// The graph is disconnected where connectivity is required.
    Disconnected,
    /// The graph has too few nodes for the requested cut or tree operation.
    TooFewNodes,
    /// Node demands or target flow cannot be satisfied.
    InfeasibleDemand,
    /// Arithmetic overflow occurred while accumulating flow, cost, or potentials.
    Overflow,
}

impl fmt::Display for FlowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNode(id) => write!(f, "unknown node {id}"),
            Self::SameSourceSink(id) => write!(f, "source and sink are the same node {id}"),
            Self::InvalidCapacity => write!(f, "invalid edge capacity"),
            Self::NegativeCycle => write!(f, "negative-cost cycle detected"),
            Self::Disconnected => write!(f, "graph is disconnected"),
            Self::TooFewNodes => write!(f, "graph has too few nodes"),
            Self::InfeasibleDemand => write!(f, "flow demand is infeasible"),
            Self::Overflow => write!(f, "arithmetic overflow during flow computation"),
        }
    }
}

impl std::error::Error for FlowError {}

#[derive(Clone, Copy, Debug)]
struct RawEdge {
    u: u32,
    v: u32,
    cap: f64,
    undirected: bool,
    int_cap: Option<i64>,
    cost: i64,
}

/// Directed/undirected capacitated flow network supporting max-flow, s-t min-cut,
/// and exact integer min-cost flow solves.
#[derive(Clone, Debug)]
pub struct FlowNetwork {
    nodes: usize,
    edges: Vec<RawEdge>,
}

impl FlowNetwork {
    /// Create an empty flow network with `nodes` vertices (`0..nodes`).
    pub fn new(nodes: u32) -> Self {
        Self {
            nodes: nodes as usize,
            edges: Vec::new(),
        }
    }

    /// Number of vertices in the flow network.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes
    }

    /// Number of edges added to the flow network.
    #[inline]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    fn check_node(&self, node: u32) -> Result<(), FlowError> {
        if (node as usize) >= self.nodes {
            return Err(FlowError::UnknownNode(node));
        }
        Ok(())
    }

    /// Add a directed edge `u -> v` with finite non-negative capacity `cap`.
    pub fn add_edge(&mut self, u: u32, v: u32, cap: f64) -> Result<(), FlowError> {
        self.check_node(u)?;
        self.check_node(v)?;
        if !cap.is_finite() || cap < 0.0 {
            return Err(FlowError::InvalidCapacity);
        }
        let int_cap = exact_f64_to_i64(cap);
        self.edges.push(RawEdge {
            u,
            v,
            cap,
            undirected: false,
            int_cap,
            cost: 0,
        });
        Ok(())
    }

    /// Add an undirected edge `{u, v}` with symmetric finite non-negative capacity `cap`.
    pub fn add_undirected_edge(&mut self, u: u32, v: u32, cap: f64) -> Result<(), FlowError> {
        self.check_node(u)?;
        self.check_node(v)?;
        if !cap.is_finite() || cap < 0.0 {
            return Err(FlowError::InvalidCapacity);
        }
        let int_cap = exact_f64_to_i64(cap);
        self.edges.push(RawEdge {
            u,
            v,
            cap,
            undirected: true,
            int_cap,
            cost: 0,
        });
        Ok(())
    }

    /// Add a directed edge `u -> v` with exact integer capacity `cap >= 0` and integer unit cost `cost`.
    pub fn add_cost_edge(&mut self, u: u32, v: u32, cap: i64, cost: i64) -> Result<(), FlowError> {
        self.check_node(u)?;
        self.check_node(v)?;
        if cap < 0 {
            return Err(FlowError::InvalidCapacity);
        }
        self.edges.push(RawEdge {
            u,
            v,
            cap: cap as f64,
            undirected: false,
            int_cap: Some(cap),
            cost,
        });
        Ok(())
    }

    /// Build an undirected [`FlowNetwork`] from a [`Network`] using `cap_fn` for edge capacities.
    pub fn from_network<N, E>(
        net: &Network<N, E>,
        mut cap_fn: impl FnMut(&E) -> f64,
    ) -> Result<Self, FlowError> {
        let n = net.node_count();
        let m = net.edge_count();
        let mut edges = Vec::with_capacity(m);
        for (&(u, v), data) in net.endpoints().iter().zip(net.edges().iter()) {
            let cap = cap_fn(data);
            if !cap.is_finite() || cap < 0.0 {
                return Err(FlowError::InvalidCapacity);
            }
            edges.push(RawEdge {
                u,
                v,
                cap,
                undirected: true,
                int_cap: exact_f64_to_i64(cap),
                cost: 0,
            });
        }
        Ok(Self { nodes: n, edges })
    }

    /// Build a directed [`FlowNetwork`] from a [`DiNetwork`] using `cap_fn` for arc capacities.
    pub fn from_directed_network<N, E>(
        net: &DiNetwork<N, E>,
        mut cap_fn: impl FnMut(&E) -> f64,
    ) -> Result<Self, FlowError> {
        let n = net.node_count();
        let m = net.edge_count();
        let mut edges = Vec::with_capacity(m);
        for (&(u, v), data) in net.endpoints().iter().zip(net.edges().iter()) {
            let cap = cap_fn(data);
            if !cap.is_finite() || cap < 0.0 {
                return Err(FlowError::InvalidCapacity);
            }
            edges.push(RawEdge {
                u,
                v,
                cap,
                undirected: false,
                int_cap: exact_f64_to_i64(cap),
                cost: 0,
            });
        }
        Ok(Self { nodes: n, edges })
    }

    fn from_unit_network<N, E>(net: &Network<N, E>) -> Self {
        let n = net.node_count();
        let m = net.edge_count();
        let mut edges = Vec::with_capacity(m);
        for &(u, v) in net.endpoints() {
            edges.push(RawEdge {
                u,
                v,
                cap: 1.0,
                undirected: true,
                int_cap: Some(1),
                cost: 0,
            });
        }
        Self { nodes: n, edges }
    }
}

#[inline]
fn exact_f64_to_i64(x: f64) -> Option<i64> {
    if x.is_finite() && x >= 0.0 && x.fract() == 0.0 && x <= (1u64 << 52) as f64 {
        Some(x as i64)
    } else {
        None
    }
}

/// Result of a maximum-flow computation, including positive edge flows and the
/// canonical minimum s-t cut partition `(source_side, sink_side)`.
#[derive(Clone, Debug, PartialEq)]
pub struct MaxFlowResult {
    /// Total flow value sent from `source` to `sink`.
    pub value: f64,
    /// Positive directed edge flows `(u, v, flow)`, aggregated by `(u, v)` and sorted canonically.
    pub flows: Vec<(u32, u32, f64)>,
    /// Nodes reachable from `source` in the final residual graph (sorted ascending).
    pub source_side: Vec<u32>,
    /// Remaining nodes containing `sink` (sorted ascending).
    pub sink_side: Vec<u32>,
}

/// Result of an s-t minimum cut computation.
#[derive(Clone, Debug, PartialEq)]
pub struct MinCutResult {
    /// Minimum cut capacity separating `source` from `sink`.
    pub value: f64,
    /// Source-side partition containing `source` (sorted ascending).
    pub source_side: Vec<u32>,
    /// Sink-side partition containing `sink` (sorted ascending).
    pub sink_side: Vec<u32>,
}

/// Result of a global minimum cut (Stoer–Wagner) on an undirected [`Network`].
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalMinCut {
    /// Minimum cut weight across all non-trivial bipartitions.
    pub value: f64,
    /// Canonical partition side containing node `0` (sorted ascending).
    pub side_a: Vec<u32>,
    /// Complement partition side (sorted ascending).
    pub side_b: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct LiftEntry {
    parent: u32,
    min_w: f64,
}

/// Gomory–Hu cut tree representing exact all-pairs minimum cuts of an undirected graph.
///
/// Precomputes an `O(N log N)` binary-lifting LCA table at construction time so
/// [`GomoryHuTree::min_cut_value`] answers queries in `O(log N)` time with zero
/// heap allocations.
#[derive(Clone, Debug)]
pub struct GomoryHuTree {
    /// The `N - 1` tree edges `(u, v, cut_value)` with `u < v`, sorted canonically.
    pub edges: Vec<(u32, u32, f64)>,
    depth: Vec<u32>,
    comp: Vec<u32>,
    log_n: usize,
    lift: Vec<LiftEntry>,
}

impl PartialEq for GomoryHuTree {
    fn eq(&self, other: &Self) -> bool {
        self.edges == other.edges
    }
}

impl GomoryHuTree {
    fn from_edges(edges: Vec<(u32, u32, f64)>) -> Self {
        let n = edges.len() + 1;
        if n <= 1 {
            return Self {
                edges,
                depth: vec![0; n],
                comp: vec![0; n],
                log_n: 1,
                lift: vec![
                    LiftEntry {
                        parent: 0,
                        min_w: f64::INFINITY,
                    };
                    n
                ],
            };
        }

        // Build flat CSR adjacency of the tree once.
        let mut offsets = vec![0usize; n + 1];
        for &(a, b, _) in &edges {
            offsets[a as usize + 1] += 1;
            offsets[b as usize + 1] += 1;
        }
        for i in 1..=n {
            offsets[i] += offsets[i - 1];
        }
        let mut cursor = offsets[..n].to_vec();
        let mut adj = vec![(0u32, 0.0f64); edges.len() * 2];
        for &(a, b, w) in &edges {
            let pa = cursor[a as usize];
            adj[pa] = (b, w);
            cursor[a as usize] = pa + 1;
            let pb = cursor[b as usize];
            adj[pb] = (a, w);
            cursor[b as usize] = pb + 1;
        }

        let log_n = (usize::BITS - n.leading_zeros()) as usize;
        let mut depth = vec![0u32; n];
        let mut comp = vec![NONE_U32; n];
        let mut lift = vec![
            LiftEntry {
                parent: 0,
                min_w: f64::INFINITY,
            };
            n * log_n
        ];

        // Iterative BFS per connected component to populate depth and immediate parent.
        let mut queue = Vec::with_capacity(n);
        let mut comp_id = 0u32;
        for root in 0..n {
            if comp[root] != NONE_U32 {
                continue;
            }
            comp[root] = comp_id;
            depth[root] = 0;
            lift[root * log_n] = LiftEntry {
                parent: root as u32,
                min_w: f64::INFINITY,
            };
            queue.clear();
            queue.push(root as u32);
            let mut head = 0;
            while head < queue.len() {
                let u = queue[head] as usize;
                head += 1;
                let next_depth = depth[u] + 1;
                for &(nbr, w) in &adj[offsets[u]..offsets[u + 1]] {
                    let v = nbr as usize;
                    if comp[v] == NONE_U32 {
                        comp[v] = comp_id;
                        depth[v] = next_depth;
                        lift[v * log_n] = LiftEntry {
                            parent: u as u32,
                            min_w: w,
                        };
                        queue.push(nbr);
                    }
                }
            }
            comp_id += 1;
        }

        // Binary-lifting DP table: lift[u * log_n + k] = (2^k ancestor, min edge weight along jump).
        for k in 1..log_n {
            for u in 0..n {
                let mid = lift[u * log_n + (k - 1)];
                let top = lift[mid.parent as usize * log_n + (k - 1)];
                lift[u * log_n + k] = LiftEntry {
                    parent: top.parent,
                    min_w: mid.min_w.min(top.min_w),
                };
            }
        }

        Self {
            edges,
            depth,
            comp,
            log_n,
            lift,
        }
    }

    /// Return the exact minimum s-t cut value between `u` and `v` as the minimum
    /// edge weight on the unique tree path joining them (`O(log N)`, zero allocations).
    pub fn min_cut_value(&self, u: u32, v: u32) -> Result<f64, FlowError> {
        let n = self.edges.len() + 1;
        if (u as usize) >= n {
            return Err(FlowError::UnknownNode(u));
        }
        if (v as usize) >= n {
            return Err(FlowError::UnknownNode(v));
        }
        if u == v {
            return Err(FlowError::SameSourceSink(u));
        }

        let mut a = u as usize;
        let mut b = v as usize;
        if self.comp[a] != self.comp[b] {
            return Err(FlowError::Disconnected);
        }

        if self.depth[a] < self.depth[b] {
            std::mem::swap(&mut a, &mut b);
        }

        let log_n = self.log_n;
        let mut ans = f64::INFINITY;
        let mut diff = self.depth[a] - self.depth[b];
        let mut k = 0usize;
        while diff > 0 {
            if (diff & 1) != 0 {
                let entry = self.lift[a * log_n + k];
                ans = ans.min(entry.min_w);
                a = entry.parent as usize;
            }
            diff >>= 1;
            k += 1;
        }

        if a == b {
            return Ok(ans);
        }

        for k in (0..log_n).rev() {
            let ea = self.lift[a * log_n + k];
            let eb = self.lift[b * log_n + k];
            if ea.parent != eb.parent {
                ans = ans.min(ea.min_w).min(eb.min_w);
                a = ea.parent as usize;
                b = eb.parent as usize;
            }
        }

        ans = ans
            .min(self.lift[a * log_n].min_w)
            .min(self.lift[b * log_n].min_w);
        Ok(ans)
    }
}

/// Result of an exact integer minimum-cost flow computation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinCostFlowResult {
    /// Total flow routed.
    pub flow: i64,
    /// Exact total cost accumulated in `i128`.
    pub cost: i128,
    /// Positive directed edge flows `(u, v, flow)`, aggregated by `(u, v)` and sorted canonically.
    pub edge_flows: Vec<(u32, u32, i64)>,
}

// ============================================================================
// Convenience Wrappers on Network<N, E>
// ============================================================================

/// Compute maximum s-t flow on an undirected [`Network`] with unit edge capacities.
pub fn maximum_flow<N, E>(
    net: &Network<N, E>,
    source: u32,
    sink: u32,
) -> Result<MaxFlowResult, FlowError> {
    validate_st(net.node_count(), source, sink)?;
    let flow_net = FlowNetwork::from_unit_network(net);
    dinic_max_flow(&flow_net, source, sink)
}

/// Compute maximum s-t flow on an undirected [`Network`] with capacities given by `cap_fn`.
pub fn maximum_flow_by<N, E>(
    net: &Network<N, E>,
    source: u32,
    sink: u32,
    cap_fn: impl FnMut(&E) -> f64,
) -> Result<MaxFlowResult, FlowError> {
    validate_st(net.node_count(), source, sink)?;
    let flow_net = FlowNetwork::from_network(net, cap_fn)?;
    dinic_max_flow(&flow_net, source, sink)
}

/// Compute minimum s-t cut on an undirected [`Network`] with unit edge capacities.
pub fn minimum_cut<N, E>(
    net: &Network<N, E>,
    source: u32,
    sink: u32,
) -> Result<MinCutResult, FlowError> {
    let res = maximum_flow(net, source, sink)?;
    Ok(MinCutResult {
        value: res.value,
        source_side: res.source_side,
        sink_side: res.sink_side,
    })
}

/// Compute minimum s-t cut on an undirected [`Network`] with capacities given by `cap_fn`.
pub fn minimum_cut_by<N, E>(
    net: &Network<N, E>,
    source: u32,
    sink: u32,
    cap_fn: impl FnMut(&E) -> f64,
) -> Result<MinCutResult, FlowError> {
    let res = maximum_flow_by(net, source, sink, cap_fn)?;
    Ok(MinCutResult {
        value: res.value,
        source_side: res.source_side,
        sink_side: res.sink_side,
    })
}
