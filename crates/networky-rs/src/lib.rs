//! NetworkY stores simple, undirected networks in compressed sparse rows.
//! Node IDs follow input order. Edge IDs follow sorted endpoint pairs.
//! Clones share topology and own their attributes.
//!
//! ```
//! use networky::Network;
//! struct Person { weight: f64, group: u8 }
//! struct Tie { strength: f64, years: u8 }
//! let graph = Network::from_edges(3, [(1, 0), (1, 2)])?.with_attributes(
//!     |id| Person { weight: 1.0, group: (id % 2) as u8 },
//!     |_, _| Tie { strength: 0.8, years: 2 },
//! );
//! let first = graph.neighbors(1).unwrap()[0];
//! assert_eq!(graph.nodes()[first.node as usize].group, 0);
//! assert_eq!(graph.edges()[first.edge as usize].strength, 0.8);
//! # Ok::<(), networky::NetworkError>(())
//! ```
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

mod builder;
pub mod centrality;
pub mod community;
mod edge_set;
pub mod mixing;
mod multiply;
pub use builder::NetworkBuilder;
pub use centrality::Error as CentralityError;
pub use centrality::*;
pub use community::{
    CommunityObjective, CommunityPartition, LeidenOptions, leiden, leiden_by, leiden_with,
    modularity,
};
pub mod generators;
pub use generators::{
    Generator, Limits, barabasi_albert, erdos_renyi, generate, generate_with_limits,
    stochastic_block_model, watts_strogatz,
};
pub use mixing::{EdgeRewirer, RoleMixing, role_assortativity};
pub mod datasets;
pub mod directed;
pub mod matching;
pub mod maxflow;
pub mod structure;
pub use directed::{DiCentrality, DiGenerator, DiNetwork, DiNetworkBuilder, TrophicError};
pub use matching::*;
pub use maxflow::*;
pub use structure::{
    HopSummary, average_clustering, clustering, connected_components, density, hop_summary,
    transitivity, triangles,
};

/// A neighbour and the shared edge joining the two endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Neighbor {
    pub node: u32,
    pub edge: u32,
}

/// Errors when building a network or using its adjacency matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetworkError {
    TooLarge,
    InvalidParameter {
        field: &'static str,
        reason: &'static str,
    },
    LimitExceeded {
        resource: &'static str,
        requested: u64,
        limit: u64,
    },
    UnknownNode(u32),
    Loop(u32),
    Duplicate(u32, u32),
    MissingEdge(u32, u32),
}

impl fmt::Display for NetworkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge => write!(f, "network exceeds ID or index capacity"),
            Self::InvalidParameter { field, reason } => write!(f, "{field} {reason}"),
            Self::LimitExceeded {
                resource,
                requested,
                limit,
            } => write!(f, "{resource} count {requested} exceeds limit {limit}"),
            Self::UnknownNode(id) => write!(f, "unknown node {id}"),
            Self::Loop(id) => write!(f, "self-link at node {id}"),
            Self::Duplicate(u, v) => write!(f, "duplicate edge ({u}, {v})"),
            Self::MissingEdge(u, v) => write!(f, "missing edge ({u}, {v})"),
        }
    }
}

impl std::error::Error for NetworkError {}

fn endpoints(n: u32, u: u32, v: u32) -> Result<(u32, u32), NetworkError> {
    let (a, b) = (u.min(v), u.max(v));
    if b >= n {
        return Err(NetworkError::UnknownNode(b));
    }
    if a == b {
        return Err(NetworkError::Loop(a));
    }
    Ok((a, b))
}

#[inline]
pub(crate) fn pack_edge(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}

#[derive(Debug)]
pub(crate) struct Topology {
    endpoints: Vec<(u32, u32)>,
    offsets: Vec<usize>,
    neighbors: Vec<Neighbor>,
}

impl Topology {
    #[inline]
    pub(crate) fn node_count(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub(crate) fn neighbors(&self, u: usize) -> &[Neighbor] {
        &self.neighbors[self.offsets[u]..self.offsets[u + 1]]
    }

    #[inline]
    pub(crate) fn degree(&self, u: usize) -> usize {
        self.offsets[u + 1] - self.offsets[u]
    }
}

/// Compact unweighted CSR view (`u32` neighbour IDs only, 4 bytes per half-edge)
/// shared across multi-source unweighted traversals. Always `Sync` regardless of
/// node/edge payload types `N` and `E`.
pub(crate) struct CompactAdj<'a> {
    offsets: &'a [usize],
    neighbors: Vec<u32>,
}

impl<'a> CompactAdj<'a> {
    #[inline]
    pub(crate) fn node_count(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub(crate) fn neighbors(&self, u: usize) -> &[u32] {
        &self.neighbors[self.offsets[u]..self.offsets[u + 1]]
    }

    #[inline]
    pub(crate) fn degree(&self, u: usize) -> usize {
        self.offsets[u + 1] - self.offsets[u]
    }
}

fn build_topology(n: usize, endpoints: Vec<(u32, u32)>) -> Result<Arc<Topology>, NetworkError> {
    let m = endpoints.len();
    if m > u32::MAX as usize {
        return Err(NetworkError::TooLarge);
    }
    let slots = m.checked_mul(2).ok_or(NetworkError::TooLarge)?;
    let mut offsets = vec![0usize; n.checked_add(1).ok_or(NetworkError::TooLarge)?];
    for &(u, v) in &endpoints {
        offsets[u as usize + 1] += 1;
        offsets[v as usize + 1] += 1;
    }
    for i in 1..=n {
        offsets[i] += offsets[i - 1];
    }
    let mut cursor = offsets[..n].to_vec();
    let mut neighbors = vec![Neighbor { node: 0, edge: 0 }; slots];
    // Sorted (min, max) visits lower neighbours first, then higher ones.
    for (id, &(u, v)) in endpoints.iter().enumerate() {
        let edge = id as u32;
        let pu = cursor[u as usize];
        neighbors[pu] = Neighbor { node: v, edge };
        cursor[u as usize] = pu + 1;
        let pv = cursor[v as usize];
        neighbors[pv] = Neighbor { node: u, edge };
        cursor[v as usize] = pv + 1;
    }
    Ok(Arc::new(Topology {
        endpoints,
        offsets,
        neighbors,
    }))
}

/// Bucket-sort `(u, v)` pairs by `u` in `O(n + m)`, then sort each small bucket by `v`.
pub(crate) fn sort_edge_pairs(n: usize, edges: &mut Vec<(u32, u32)>) {
    let m = edges.len();
    if m <= 1 {
        return;
    }
    // For sparse inputs where m is smaller than n/2, direct unstable sort avoids an O(n) pass.
    if m < 256 || m * 2 < n {
        edges.sort_unstable_by_key(|&(a, b)| pack_edge(a, b));
        return;
    }
    let mut counts = vec![0usize; n + 1];
    for &(u, _) in edges.iter() {
        counts[u as usize + 1] += 1;
    }
    for i in 1..=n {
        counts[i] += counts[i - 1];
    }
    let mut cursor = counts[..n].to_vec();
    let mut sorted = vec![(0u32, 0u32); m];
    for &(u, v) in edges.iter() {
        let pos = cursor[u as usize];
        sorted[pos] = (u, v);
        cursor[u as usize] = pos + 1;
    }
    for u in 0..n {
        let start = counts[u];
        let end = counts[u + 1];
        if end - start > 1 {
            sorted[start..end].sort_unstable_by_key(|&(_, v)| v);
        }
    }
    *edges = sorted;
}

/// Bucket-sort attributed links `(u, v, data)` by `(u, v)` in `O(n + m)` plus tiny
/// per-node sorts, permuting payloads in-place via safe cycle decomposition.
fn sort_links_by_endpoints<E>(n: usize, links: &mut [(u32, u32, E)]) {
    let m = links.len();
    if m <= 1 {
        return;
    }
    if m < 256 || m * 2 < n {
        links.sort_unstable_by_key(|&(a, b, _)| pack_edge(a, b));
        return;
    }
    let mut counts = vec![0usize; n + 1];
    for &(u, _, _) in links.iter() {
        counts[u as usize + 1] += 1;
    }
    for i in 1..=n {
        counts[i] += counts[i - 1];
    }
    let mut cursor = counts[..n].to_vec();
    let mut indexed = vec![(0u32, 0u32, 0u32); m];
    for (idx, &(u, v, _)) in links.iter().enumerate() {
        let pos = cursor[u as usize];
        indexed[pos] = (u, v, idx as u32);
        cursor[u as usize] = pos + 1;
    }
    for u in 0..n {
        let start = counts[u];
        let end = counts[u + 1];
        if end - start > 1 {
            indexed[start..end].sort_unstable_by_key(|&(_, v, _)| v);
        }
    }
    if size_of::<E>() == 0 {
        for (dst, &(u, v, _)) in links.iter_mut().zip(&indexed) {
            dst.0 = u;
            dst.1 = v;
        }
        return;
    }
    const DONE: u32 = u32::MAX;
    for start in 0..m {
        let first = indexed[start].2;
        if first == DONE || first as usize == start {
            indexed[start].2 = DONE;
            continue;
        }
        let mut cur = start;
        loop {
            let next = indexed[cur].2 as usize;
            indexed[cur].2 = DONE;
            if next == start {
                break;
            }
            links.swap(cur, next);
            cur = next;
        }
    }
}

/// The topology stays fixed. Node and edge data can change independently.
/// Use `()` for no data, a scalar for a weight, or a struct for several fields.
#[derive(Clone, Debug)]
pub struct Network<N = (), E = ()> {
    topology: Arc<Topology>,
    nodes: Vec<N>,
    edges: Vec<E>,
}

impl Network {
    /// Include isolated nodes by specifying their count independently of the links.
    pub fn from_edges(
        nodes: u32,
        pairs: impl IntoIterator<Item = (u32, u32)>,
    ) -> Result<Self, NetworkError> {
        let n = nodes as usize;
        let iter = pairs.into_iter();
        let mut edge_pairs = Vec::with_capacity(iter.size_hint().0);
        let mut prev: Option<(u32, u32)> = None;
        let mut sorted_unique = true;
        for (u, v) in iter {
            let pair = endpoints(nodes, u, v)?;
            if let Some(p) = prev
                && pair <= p
            {
                sorted_unique = false;
            }
            prev = Some(pair);
            edge_pairs.push(pair);
        }
        if !sorted_unique {
            sort_edge_pairs(n, &mut edge_pairs);
            for w in edge_pairs.windows(2) {
                if w[0] == w[1] {
                    return Err(NetworkError::Duplicate(w[0].0, w[0].1));
                }
            }
        }
        Self::from_sorted_unique_edges(nodes, edge_pairs)
    }

    /// Internal fast path for generators that already produce strictly sorted,
    /// duplicate-free `(u, v)` pairs with `u < v < nodes`.
    pub(crate) fn from_sorted_unique_edges(
        nodes: u32,
        endpoints: Vec<(u32, u32)>,
    ) -> Result<Self, NetworkError> {
        let n = nodes as usize;
        let m = endpoints.len();
        debug_assert!(endpoints.iter().all(|&(a, b)| a < b && b < nodes));
        debug_assert!(endpoints.windows(2).all(|w| w[0] < w[1]));
        let topology = build_topology(n, endpoints)?;
        Ok(Self {
            topology,
            nodes: vec![(); n],
            edges: vec![(); m],
        })
    }

    /// Attach data to a generated graph without rebuilding its adjacency.
    pub fn with_attributes<N, E>(
        self,
        node: impl FnMut(u32) -> N,
        mut edge: impl FnMut(u32, u32) -> E,
    ) -> Network<N, E> {
        Network {
            nodes: (0..self.node_count() as u32).map(node).collect(),
            edges: self.endpoints().iter().map(|&(u, v)| edge(u, v)).collect(),
            topology: self.topology,
        }
    }
}

impl<N, E> Network<N, E> {
    /// Build a network once. Sorting moves each payload with its endpoints.
    pub fn from_parts(
        nodes: Vec<N>,
        links: impl IntoIterator<Item = (u32, u32, E)>,
    ) -> Result<Self, NetworkError> {
        let n = nodes.len();
        let count = u32::try_from(n).map_err(|_| NetworkError::TooLarge)?;
        let iter = links.into_iter();
        let mut collected = Vec::with_capacity(iter.size_hint().0);
        let mut prev: Option<(u32, u32)> = None;
        let mut sorted_unique = true;
        for (u, v, data) in iter {
            let pair = endpoints(count, u, v)?;
            if let Some(p) = prev
                && pair <= p
            {
                sorted_unique = false;
            }
            prev = Some(pair);
            collected.push((pair.0, pair.1, data));
        }
        let m = collected.len();
        if m > u32::MAX as usize {
            return Err(NetworkError::TooLarge);
        }
        if !sorted_unique {
            sort_links_by_endpoints(n, &mut collected);
            for w in collected.windows(2) {
                if w[0].0 == w[1].0 && w[0].1 == w[1].1 {
                    return Err(NetworkError::Duplicate(w[0].0, w[0].1));
                }
            }
        }
        Self::from_unique_parts(nodes, collected, true)
    }

    /// Internal fast path for validated, duplicate-free attributed edges.
    pub(crate) fn from_unique_parts(
        nodes: Vec<N>,
        mut links: Vec<(u32, u32, E)>,
        sorted: bool,
    ) -> Result<Self, NetworkError> {
        let n = nodes.len();
        let m = links.len();
        if m > u32::MAX as usize {
            return Err(NetworkError::TooLarge);
        }
        if !sorted {
            sort_links_by_endpoints(n, &mut links);
        }
        let mut endpoints = Vec::with_capacity(m);
        let mut edges = Vec::with_capacity(m);
        for (u, v, data) in links {
            endpoints.push((u, v));
            edges.push(data);
        }
        let topology = build_topology(n, endpoints)?;
        Ok(Self {
            topology,
            nodes,
            edges,
        })
    }

    #[inline]
    pub(crate) fn topology(&self) -> &Topology {
        &self.topology
    }

    pub(crate) fn compact_adj(&self) -> CompactAdj<'_> {
        let t = &self.topology;
        let mut neighbors = Vec::with_capacity(t.neighbors.len());
        neighbors.extend(t.neighbors.iter().map(|link| link.node));
        CompactAdj {
            offsets: &t.offsets,
            neighbors,
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Stable opaque identifier for the shared CSR topology allocation while it lives.
    #[inline]
    pub fn topology_id(&self) -> usize {
        Arc::as_ptr(&self.topology) as usize
    }

    /// Read-only CSR row offsets of length `node_count() + 1`.
    #[inline]
    pub fn csr_offsets(&self) -> &[usize] {
        &self.topology.offsets
    }

    /// Compact CSR neighbour node IDs (`u32`, length `2 * edge_count()`), ascending within each row.
    pub fn csr_neighbor_nodes(&self) -> Vec<u32> {
        self.topology.neighbors.iter().map(|n| n.node).collect()
    }

    /// Degree of one node in constant time. An absent ID returns `None`.
    pub fn degree_of(&self, node: u32) -> Option<usize> {
        self.neighbors(node).map(<[Neighbor]>::len)
    }

    /// Iterate over adjacent nodes and their edge data without copying either.
    pub fn ties(&self, node: u32) -> Option<impl ExactSizeIterator<Item = (u32, &E)>> {
        Some(
            self.neighbors(node)?
                .iter()
                .map(|t| (t.node, &self.edges[t.edge as usize])),
        )
    }

    /// Each pair occurs once with its smaller endpoint first.
    pub fn endpoints(&self) -> &[(u32, u32)] {
        &self.topology.endpoints
    }
    /// Dense payloads indexed by node ID.
    pub fn nodes(&self) -> &[N] {
        &self.nodes
    }
    pub fn nodes_mut(&mut self) -> &mut [N] {
        &mut self.nodes
    }
    /// Dense payloads indexed by edge ID. Both directions refer to the same entry.
    pub fn edges(&self) -> &[E] {
        &self.edges
    }
    pub fn edges_mut(&mut self) -> &mut [E] {
        &mut self.edges
    }

    /// Constant-time lookup, including an empty slice for isolates.
    pub fn neighbors(&self, node: u32) -> Option<&[Neighbor]> {
        let i = node as usize;
        if i >= self.node_count() {
            return None;
        }
        let t = &self.topology;
        Some(&t.neighbors[t.offsets[i]..t.offsets[i + 1]])
    }

    /// All neighbourhoods in node ID order without per-node allocations.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[Neighbor]> {
        let t = &self.topology;
        t.offsets.windows(2).map(|p| &t.neighbors[p[0]..p[1]])
    }
}

#[cfg(test)]
mod csr_accessor_tests {
    use super::*;

    #[test]
    fn csr_accessors_and_topology_id_are_consistent() {
        let g = Network::from_edges(4, [(0, 1), (1, 2), (0, 2)]).unwrap();
        let cloned = g.clone();
        assert_eq!(g.topology_id(), cloned.topology_id());
        let other = Network::from_edges(4, [(0, 1), (1, 2), (0, 2)]).unwrap();
        assert_ne!(g.topology_id(), other.topology_id());
        assert_eq!(g.csr_offsets(), &[0, 2, 4, 6, 6]);
        assert_eq!(g.csr_neighbor_nodes(), vec![1, 2, 0, 2, 0, 1]);
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;
