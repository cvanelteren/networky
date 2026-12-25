//! Compact, deterministic hypergraphs and higher-order network algorithms.
//!
//! `networky-hyper` stores hypergraphs in dual compressed sparse row (CSR) incidence arrays:
//! - Hyperedge-to-node adjacency (`edge_offsets`, `edge_nodes`) with sorted, unique node IDs.
//! - Node-to-hyperedge adjacency (`node_offsets`, `node_edges`) with sorted, unique hyperedge IDs.
//!
//! Clones share their immutable CSR topology via `Arc` and own their typed node and hyperedge
//! attributes independently, matching [`networky::Network`]. Every routine is deterministic,
//! forbids `unsafe`, supports `wasm32-unknown-unknown`, and preserves bit-exact serial == parallel
//! parity when compiled with `--features parallel`.
//!
//! ```
//! use networky_hyper::{Hypergraph, edge_s_connected_components, hec_centrality};
//!
//! let hg = Hypergraph::from_hyperedges(4, [[0, 1, 2], [1, 2, 3]])?;
//! assert_eq!(hg.uniform_order(), Some(3));
//! assert_eq!(edge_s_connected_components(&hg, 2), vec![vec![0, 1]]);
//! let hec = hec_centrality(&hg)?;
//! assert!(hec.residual < 1e-10);
//! # Ok::<(), networky_hyper::HyperError>(())
//! ```
#![forbid(unsafe_code)]

use networky::Network;
use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

mod builder;
pub mod community;
pub mod curvature;
pub mod datasets;
pub mod generators;
pub mod projections;
pub mod spectral;
pub mod swalks;

pub use builder::HypergraphBuilder;
pub use community::{
    HyperCommunityOptions, HyperModularityMode, HyperPartition, hyper_communities,
    hyper_modularity,
};
pub use curvature::{
    augmented_hyper_forman_curvature, hyper_forman_curvature, node_augmented_hyper_forman_curvature,
    node_hyper_forman_curvature,
};
pub use generators::{HyperGenerator, HyperSummary, generate_hypergraph, hyper_summary};
pub use projections::CliqueWeightMode;
pub use spectral::{
    EigenCentrality, HyperPageRankOptions, NonlinearCentrality, NonlinearOptions, NonlinearRegime,
    cec_centrality, cec_centrality_with, hec_centrality, hec_centrality_with, hyper_pagerank,
    hyper_pagerank_weighted, hyper_pagerank_with, nonlinear_centrality,
    nonlinear_centrality_custom, nonlinear_centrality_weighted, zec_centrality, zec_centrality_with,
};
pub use swalks::{
    edge_s_betweenness, edge_s_closeness, edge_s_connected_components, edge_s_harmonic,
    edge_s_harmonic_normalized, edge_s_shortest_paths, node_s_betweenness, node_s_closeness,
    node_s_connected_components, node_s_harmonic, node_s_harmonic_normalized,
};

/// Errors produced when constructing or analyzing a [`Hypergraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HyperError {
    TooLarge,
    UnknownNode(u32),
    UnknownEdge(u32),
    EmptyHyperedge(usize),
    InvalidParameter {
        field: &'static str,
        reason: &'static str,
    },
    NotUniform,
    NonConvergent,
}

impl fmt::Display for HyperError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge => write!(f, "hypergraph exceeds ID or index capacity"),
            Self::UnknownNode(id) => write!(f, "unknown node {id}"),
            Self::UnknownEdge(id) => write!(f, "unknown hyperedge {id}"),
            Self::EmptyHyperedge(idx) => write!(f, "hyperedge {idx} is empty"),
            Self::InvalidParameter { field, reason } => write!(f, "{field} {reason}"),
            Self::NotUniform => write!(f, "hypergraph is not uniform"),
            Self::NonConvergent => write!(f, "iterative solver did not converge"),
        }
    }
}

impl std::error::Error for HyperError {}

/// Immutable dual CSR incidence topology shared across [`Hypergraph`] clones.
#[derive(Debug)]
pub(crate) struct HyperTopology {
    pub(crate) edge_offsets: Vec<usize>,
    pub(crate) edge_nodes: Vec<u32>,
    pub(crate) node_offsets: Vec<usize>,
    pub(crate) node_edges: Vec<u32>,
}

impl HyperTopology {
    #[inline]
    pub(crate) fn node_count(&self) -> usize {
        self.node_offsets.len() - 1
    }

    #[inline]
    pub(crate) fn edge_count(&self) -> usize {
        self.edge_offsets.len() - 1
    }

    #[inline]
    pub(crate) fn edge_members(&self, e: usize) -> &[u32] {
        &self.edge_nodes[self.edge_offsets[e]..self.edge_offsets[e + 1]]
    }

    #[inline]
    pub(crate) fn incident_edges(&self, u: usize) -> &[u32] {
        &self.node_edges[self.node_offsets[u]..self.node_offsets[u + 1]]
    }

    #[inline]
    pub(crate) fn edge_size(&self, e: usize) -> usize {
        self.edge_offsets[e + 1] - self.edge_offsets[e]
    }

    #[inline]
    pub(crate) fn node_degree(&self, u: usize) -> usize {
        self.node_offsets[u + 1] - self.node_offsets[u]
    }

    #[inline]
    pub(crate) fn total_incidences(&self) -> usize {
        self.edge_nodes.len()
    }
}

pub(crate) fn build_hyper_topology(
    n: usize,
    edge_offsets: Vec<usize>,
    edge_nodes: Vec<u32>,
) -> Result<Arc<HyperTopology>, HyperError> {
    if n > u32::MAX as usize {
        return Err(HyperError::TooLarge);
    }
    let m = edge_offsets.len() - 1;
    if m > u32::MAX as usize {
        return Err(HyperError::TooLarge);
    }
    let total = edge_nodes.len();

    let mut node_offsets = vec![0usize; n.checked_add(1).ok_or(HyperError::TooLarge)?];
    for &u in &edge_nodes {
        node_offsets[u as usize + 1] += 1;
    }
    for i in 1..=n {
        node_offsets[i] += node_offsets[i - 1];
    }

    let mut cursor = node_offsets[..n].to_vec();
    let mut node_edges = vec![0u32; total];
    // Iterating hyperedges in ascending ID order naturally populates every node's
    // incident edge list in strictly ascending order with zero extra sorting.
    for e in 0..m {
        let eid = e as u32;
        for &u in &edge_nodes[edge_offsets[e]..edge_offsets[e + 1]] {
            let pos = cursor[u as usize];
            node_edges[pos] = eid;
            cursor[u as usize] = pos + 1;
        }
    }

    Ok(Arc::new(HyperTopology {
        edge_offsets,
        edge_nodes,
        node_offsets,
        node_edges,
    }))
}

pub(crate) fn canonicalize_edge_members(
    n: u32,
    edge_idx: usize,
    members: impl IntoIterator<Item = u32>,
    buf: &mut Vec<u32>,
) -> Result<(), HyperError> {
    buf.clear();
    let mut sorted_unique = true;
    let mut prev: Option<u32> = None;
    for u in members {
        if u >= n {
            return Err(HyperError::UnknownNode(u));
        }
        if let Some(p) = prev
            && u <= p
        {
            sorted_unique = false;
        }
        prev = Some(u);
        buf.push(u);
    }
    if buf.is_empty() {
        return Err(HyperError::EmptyHyperedge(edge_idx));
    }
    if !sorted_unique {
        buf.sort_unstable();
        buf.dedup();
    }
    Ok(())
}

/// Compact hypergraph with dual CSR incidence arrays and typed node/hyperedge payloads.
#[derive(Clone, Debug)]
pub struct Hypergraph<N = (), E = ()> {
    topology: Arc<HyperTopology>,
    nodes: Vec<N>,
    edges: Vec<E>,
}

impl Hypergraph<(), ()> {
    /// Build an unweighted hypergraph on `nodes` vertices (`0..nodes`) from an iterator of
    /// hyperedges. Members inside each hyperedge are sorted and deduplicated.
    pub fn from_hyperedges<I, J>(nodes: u32, edges: I) -> Result<Self, HyperError>
    where
        I: IntoIterator<Item = J>,
        J: IntoIterator<Item = u32>,
    {
        let n = nodes as usize;
        let iter = edges.into_iter();
        let cap = iter.size_hint().0;
        let mut edge_offsets = Vec::with_capacity(cap + 1);
        edge_offsets.push(0);
        let mut edge_nodes = Vec::with_capacity(cap.saturating_mul(3));
        let mut buf = Vec::new();

        for (idx, members) in iter.enumerate() {
            canonicalize_edge_members(nodes, idx, members, &mut buf)?;
            edge_nodes.extend_from_slice(&buf);
            edge_offsets.push(edge_nodes.len());
        }

        let m = edge_offsets.len() - 1;
        let topology = build_hyper_topology(n, edge_offsets, edge_nodes)?;
        Ok(Self {
            topology,
            nodes: vec![(); n],
            edges: vec![(); m],
        })
    }

    /// Start an editable [`HypergraphBuilder`] with `nodes` vertices and no hyperedges.
    pub fn builder(nodes: u32) -> HypergraphBuilder<(), ()> {
        HypergraphBuilder::new(nodes)
    }
}

impl<N, E> Hypergraph<N, E> {
    /// Build an attributed hypergraph from node payloads and `(members, edge_payload)` pairs.
    pub fn from_parts<I, J>(nodes: Vec<N>, edges_with_data: I) -> Result<Self, HyperError>
    where
        I: IntoIterator<Item = (J, E)>,
        J: IntoIterator<Item = u32>,
    {
        let n = nodes.len();
        let n_u32 = u32::try_from(n).map_err(|_| HyperError::TooLarge)?;
        let iter = edges_with_data.into_iter();
        let cap = iter.size_hint().0;
        let mut edge_offsets = Vec::with_capacity(cap + 1);
        edge_offsets.push(0);
        let mut edge_nodes = Vec::with_capacity(cap.saturating_mul(3));
        let mut edge_data = Vec::with_capacity(cap);
        let mut buf = Vec::new();

        for (idx, (members, data)) in iter.enumerate() {
            canonicalize_edge_members(n_u32, idx, members, &mut buf)?;
            edge_nodes.extend_from_slice(&buf);
            edge_offsets.push(edge_nodes.len());
            edge_data.push(data);
        }

        let topology = build_hyper_topology(n, edge_offsets, edge_nodes)?;
        Ok(Self {
            topology,
            nodes,
            edges: edge_data,
        })
    }

    pub(crate) fn from_topology(
        topology: Arc<HyperTopology>,
        nodes: Vec<N>,
        edges: Vec<E>,
    ) -> Self {
        debug_assert_eq!(topology.node_count(), nodes.len());
        debug_assert_eq!(topology.edge_count(), edges.len());
        Self {
            topology,
            nodes,
            edges,
        }
    }

    /// Replace node and hyperedge attributes while sharing the existing CSR topology.
    pub fn with_attributes<N2, E2>(
        self,
        mut node_fn: impl FnMut(u32) -> N2,
        mut edge_fn: impl FnMut(u32, &[u32]) -> E2,
    ) -> Hypergraph<N2, E2> {
        let nodes = (0..self.node_count() as u32).map(&mut node_fn).collect();
        let edges = (0..self.edge_count())
            .map(|e| edge_fn(e as u32, self.topology.edge_members(e)))
            .collect();
        Hypergraph {
            topology: self.topology,
            nodes,
            edges,
        }
    }

    /// Convert a simple undirected [`Network`] into a 2-uniform [`Hypergraph`].
    pub fn from_network(net: &Network<N, E>) -> Self
    where
        N: Clone,
        E: Clone,
    {
        let n = net.node_count();
        let m = net.edge_count();
        let mut edge_offsets = Vec::with_capacity(m + 1);
        edge_offsets.push(0);
        let mut edge_nodes = Vec::with_capacity(m * 2);
        for &(u, v) in net.endpoints() {
            edge_nodes.push(u);
            edge_nodes.push(v);
            edge_offsets.push(edge_nodes.len());
        }
        let topology = build_hyper_topology(n, edge_offsets, edge_nodes)
            .expect("valid Network always fits Hypergraph limits");
        Self {
            topology,
            nodes: net.nodes().to_vec(),
            edges: net.edges().to_vec(),
        }
    }

    /// Build a 3-uniform [`Hypergraph`] from all triangles `{u, v, w}` (`u < v < w`) of a
    /// [`Network`] in canonical lexicographic order.
    pub fn from_triangles(net: &Network<N, E>) -> Hypergraph<N, ()>
    where
        N: Clone,
    {
        let n = net.node_count();
        let mut edge_offsets = vec![0usize];
        let mut edge_nodes = Vec::new();

        for u in 0..n {
            let nu = net.neighbors(u as u32).unwrap();
            let start_v = nu.partition_point(|nbr| nbr.node <= u as u32);
            for i in start_v..nu.len() {
                let v = nu[i].node;
                let nv = net.neighbors(v).unwrap();
                // Two-pointer intersection of nu[i+1..] and nv[start_w..] finds all w > v.
                let mut a = i + 1;
                let mut b = nv.partition_point(|nbr| nbr.node <= v);
                while a < nu.len() && b < nv.len() {
                    let wa = nu[a].node;
                    let wb = nv[b].node;
                    match wa.cmp(&wb) {
                        Ordering::Less => a += 1,
                        Ordering::Greater => b += 1,
                        Ordering::Equal => {
                            edge_nodes.push(u as u32);
                            edge_nodes.push(v);
                            edge_nodes.push(wa);
                            edge_offsets.push(edge_nodes.len());
                            a += 1;
                            b += 1;
                        }
                    }
                }
            }
        }

        let m = edge_offsets.len() - 1;
        let topology = build_hyper_topology(n, edge_offsets, edge_nodes)
            .expect("triangle count fits Hypergraph limits");
        Hypergraph {
            topology,
            nodes: net.nodes().to_vec(),
            edges: vec![(); m],
        }
    }

    #[inline]
    pub(crate) fn topology(&self) -> &HyperTopology {
        &self.topology
    }

    /// Stable opaque identifier for the shared CSR topology allocation while it lives.
    #[inline]
    pub fn topology_id(&self) -> usize {
        Arc::as_ptr(&self.topology) as usize
    }

    /// Number of vertices `n`.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of hyperedges `m`.
    #[inline]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Dense node payloads indexed by node ID `0..node_count()`.
    #[inline]
    pub fn nodes(&self) -> &[N] {
        &self.nodes
    }

    /// Mutable dense node payloads indexed by node ID `0..node_count()`.
    #[inline]
    pub fn nodes_mut(&mut self) -> &mut [N] {
        &mut self.nodes
    }

    /// Dense hyperedge payloads indexed by hyperedge ID `0..edge_count()`.
    #[inline]
    pub fn edges(&self) -> &[E] {
        &self.edges
    }

    /// Mutable dense hyperedge payloads indexed by hyperedge ID `0..edge_count()`.
    #[inline]
    pub fn edges_mut(&mut self) -> &mut [E] {
        &mut self.edges
    }

    /// Sorted, unique member node IDs of hyperedge `e`.
    #[inline]
    pub fn edge_members(&self, e: u32) -> &[u32] {
        self.topology.edge_members(e as usize)
    }

    /// Checked lookup of sorted, unique member node IDs of hyperedge `e`.
    #[inline]
    pub fn try_edge_members(&self, e: u32) -> Option<&[u32]> {
        let idx = e as usize;
        if idx < self.edge_count() {
            Some(self.topology.edge_members(idx))
        } else {
            None
        }
    }

    /// Sorted, unique hyperedge IDs incident to node `u`.
    #[inline]
    pub fn incident_edges(&self, u: u32) -> &[u32] {
        self.topology.incident_edges(u as usize)
    }

    /// Checked lookup of sorted, unique hyperedge IDs incident to node `u`.
    #[inline]
    pub fn try_incident_edges(&self, u: u32) -> Option<&[u32]> {
        let idx = u as usize;
        if idx < self.node_count() {
            Some(self.topology.incident_edges(idx))
        } else {
            None
        }
    }

    /// Iterate over every hyperedge's member slice in hyperedge ID order without allocating.
    #[inline]
    pub fn edge_rows(&self) -> impl ExactSizeIterator<Item = &[u32]> {
        let t = &self.topology;
        t.edge_offsets.windows(2).map(|w| &t.edge_nodes[w[0]..w[1]])
    }

    /// Iterate over every node's incident hyperedge slice in node ID order without allocating.
    #[inline]
    pub fn node_rows(&self) -> impl ExactSizeIterator<Item = &[u32]> {
        let t = &self.topology;
        t.node_offsets.windows(2).map(|w| &t.node_edges[w[0]..w[1]])
    }

    /// Number of hyperedges incident to node `u`.
    #[inline]
    pub fn node_degree(&self, u: u32) -> usize {
        self.topology.node_degree(u as usize)
    }

    /// Cardinality `|e|` of hyperedge `e`.
    #[inline]
    pub fn edge_size(&self, e: u32) -> usize {
        self.topology.edge_size(e as usize)
    }

    /// Maximum cardinality across all hyperedges (`0` if there are no hyperedges).
    pub fn max_edge_size(&self) -> usize {
        self.edge_rows().map(<[u32]>::len).max().unwrap_or(0)
    }

    /// Returns `Some(k)` if the hypergraph has at least one hyperedge and every hyperedge
    /// has exact size `k`; otherwise returns `None`.
    pub fn uniform_order(&self) -> Option<usize> {
        if self.edge_count() == 0 {
            return None;
        }
        let first = self.topology.edge_size(0);
        if self.edge_rows().all(|m| m.len() == first) {
            Some(first)
        } else {
            None
        }
    }

    /// Sorted, unique nodes co-occurring with `u` in at least one hyperedge (excluding `u`).
    pub fn neighbors(&self, u: u32) -> Vec<u32> {
        let inc = self.incident_edges(u);
        if inc.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &e in inc {
            for &v in self.edge_members(e) {
                if v != u {
                    out.push(v);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Sorted, unique hyperedges `e2 != e` sharing at least `s` vertices with `e`.
    ///
    /// Uses pigeonhole prefix filtering over the lowest-degree members of `e` followed by
    /// two-pointer sorted-slice intersection to avoid scanning high-degree hubs unnecessarily.
    pub fn s_neighbors_edge(&self, e: u32, s: usize) -> Vec<u32> {
        if s == 0 {
            return Vec::new();
        }
        let members = self.edge_members(e);
        let k = members.len();
        if k < s {
            return Vec::new();
        }
        if s == 1 {
            let mut candidates = Vec::new();
            for &u in members {
                for &e2 in self.incident_edges(u) {
                    if e2 != e {
                        candidates.push(e2);
                    }
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            return candidates;
        }

        // Pigeonhole principle: any hyperedge sharing >= s vertices with `e` must contain
        // at least one of the `k - s + 1` lowest-degree vertices of `e`.
        let mut by_deg: Vec<(usize, u32)> = members
            .iter()
            .map(|&u| (self.node_degree(u), u))
            .collect();
        let take = k - s + 1;
        if take < k {
            by_deg.select_nth_unstable(take);
            by_deg.truncate(take);
        }

        let mut candidates = Vec::new();
        for &(_, u) in &by_deg {
            for &e2 in self.incident_edges(u) {
                if e2 != e && self.edge_size(e2) >= s {
                    candidates.push(e2);
                }
            }
        }
        candidates.sort_unstable();
        candidates.dedup();
        candidates.retain(|&e2| sorted_intersection_at_least(members, self.edge_members(e2), s));
        candidates
    }
}

/// Exact cardinality of the intersection of two strictly ascending `u32` slices in `O(|a| + |b|)`.
#[inline]
pub fn sorted_intersection_len(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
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

/// Fast early-exit test checking whether `|a ∩ b| >= s` for strictly ascending slices.
#[inline]
pub(crate) fn sorted_intersection_at_least(a: &[u32], b: &[u32], s: usize) -> bool {
    if a.len() < s || b.len() < s {
        return false;
    }
    let (mut i, mut j, mut count) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        let rem_a = a.len() - i;
        let rem_b = b.len() - j;
        if count + rem_a.min(rem_b) < s {
            return false;
        }
        match a[i].cmp(&b[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                count += 1;
                if count >= s {
                    return true;
                }
                i += 1;
                j += 1;
            }
        }
    }
    count >= s
}

/// Checks whether sorted slice `sub` is a subset of sorted slice `sup` in `O(|sub| + |sup|)`.
#[inline]
pub(crate) fn sorted_is_subset(sub: &[u32], sup: &[u32]) -> bool {
    if sub.len() > sup.len() {
        return false;
    }
    let (mut i, mut j) = (0, 0);
    while i < sub.len() && j < sup.len() {
        if sup.len() - j < sub.len() - i {
            return false;
        }
        match sub[i].cmp(&sup[j]) {
            Ordering::Less => return false,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    i == sub.len()
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;
