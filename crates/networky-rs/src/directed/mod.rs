//! First-class directed simple networks (`DiNetwork<N, E>`), generators,
//! structural decompositions, and directed centrality measures matching
//! NetworkX 3.5.
//!
//! `DiNetwork` stores a dual Compressed Sparse Row (CSR) topology behind an
//! `Arc` so clones share adjacency cheaply while owning independent node and
//! edge attributes. Both `out_neighbors(u)` and `in_neighbors(v)` are sorted
//! ascending by neighbour node ID and carry the same canonical `edge` ID into
//! [`DiNetwork::edges`] and [`DiNetwork::endpoints`].

mod builder;
pub mod centrality;
pub mod generators;
pub mod structure;

pub use builder::DiNetworkBuilder;
pub use centrality::{
    DiCentrality, HitsScores, TrophicError, directed_betweenness_by_distance,
    directed_betweenness_hops, directed_closeness, directed_closeness_outward,
    directed_edge_betweenness_by_distance, directed_edge_betweenness_hops,
    directed_eigenvector, directed_eigenvector_by, directed_harmonic_hops,
    directed_harmonic_outward_hops, directed_katz, directed_katz_by, directed_pagerank,
    directed_pagerank_by, group_in_degree_centrality, group_out_degree_centrality, hits, hits_by,
    in_degree, in_degree_centrality, in_strength_by, out_degree, out_degree_centrality,
    out_strength_by, trophic_differences, trophic_differences_by, trophic_incoherence_parameter,
    trophic_incoherence_parameter_by, trophic_levels, trophic_levels_by,
};
pub use generators::{DiGenerator, generate_directed};
pub use structure::{
    ancestors, condensation_dag, dag_longest_path, descendants, is_dag, is_strongly_connected,
    is_weakly_connected, strongly_connected_components, topological_sort,
    weakly_connected_components,
};

use crate::{Neighbor, Network, NetworkError, pack_edge, sort_edge_pairs};
use std::sync::Arc;

#[inline]
pub(crate) fn directed_endpoints(n: u32, u: u32, v: u32) -> Result<(u32, u32), NetworkError> {
    if u >= n {
        return Err(NetworkError::UnknownNode(u));
    }
    if v >= n {
        return Err(NetworkError::UnknownNode(v));
    }
    if u == v {
        return Err(NetworkError::Loop(u));
    }
    Ok((u, v))
}

#[derive(Debug)]
pub(crate) struct DiTopology {
    endpoints: Vec<(u32, u32)>,
    out_offsets: Vec<usize>,
    out_neighbors: Vec<Neighbor>,
    in_offsets: Vec<usize>,
    in_neighbors: Vec<Neighbor>,
}

impl DiTopology {
    #[inline]
    pub(crate) fn out_neighbors(&self, u: usize) -> &[Neighbor] {
        &self.out_neighbors[self.out_offsets[u]..self.out_offsets[u + 1]]
    }

    #[inline]
    pub(crate) fn in_neighbors(&self, u: usize) -> &[Neighbor] {
        &self.in_neighbors[self.in_offsets[u]..self.in_offsets[u + 1]]
    }

    #[inline]
    pub(crate) fn out_degree(&self, u: usize) -> usize {
        self.out_offsets[u + 1] - self.out_offsets[u]
    }

    #[inline]
    pub(crate) fn in_degree(&self, u: usize) -> usize {
        self.in_offsets[u + 1] - self.in_offsets[u]
    }

    pub(crate) fn compact_out_adj(&self) -> CompactDiAdj<'_> {
        let mut neighbors = Vec::with_capacity(self.out_neighbors.len());
        neighbors.extend(self.out_neighbors.iter().map(|link| link.node));
        CompactDiAdj {
            offsets: &self.out_offsets,
            neighbors,
        }
    }

    pub(crate) fn compact_in_adj(&self) -> CompactDiAdj<'_> {
        let mut neighbors = Vec::with_capacity(self.in_neighbors.len());
        neighbors.extend(self.in_neighbors.iter().map(|link| link.node));
        CompactDiAdj {
            offsets: &self.in_offsets,
            neighbors,
        }
    }
}

/// Compact unweighted CSR adjacency (`u32` neighbour IDs only) for fast
/// multi-source bit-parallel BFS.
pub(crate) struct CompactDiAdj<'a> {
    offsets: &'a [usize],
    neighbors: Vec<u32>,
}

impl<'a> CompactDiAdj<'a> {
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

fn build_di_topology(n: usize, endpoints: Vec<(u32, u32)>) -> Result<Arc<DiTopology>, NetworkError> {
    let m = endpoints.len();
    if m > u32::MAX as usize {
        return Err(NetworkError::TooLarge);
    }
    let offsets_len = n.checked_add(1).ok_or(NetworkError::TooLarge)?;
    let mut out_offsets = vec![0usize; offsets_len];
    let mut in_offsets = vec![0usize; offsets_len];
    for &(u, v) in &endpoints {
        out_offsets[u as usize + 1] += 1;
        in_offsets[v as usize + 1] += 1;
    }
    for i in 1..=n {
        out_offsets[i] += out_offsets[i - 1];
        in_offsets[i] += in_offsets[i - 1];
    }
    let mut out_cursor = out_offsets[..n].to_vec();
    let mut in_cursor = in_offsets[..n].to_vec();
    let mut out_neighbors = vec![Neighbor { node: 0, edge: 0 }; m];
    let mut in_neighbors = vec![Neighbor { node: 0, edge: 0 }; m];
    // Because `endpoints` is sorted strictly ascending by `(u, v)`:
    // - For each `u`, targets `v` arrive in strictly ascending order.
    // - For each `v`, sources `u` arrive in strictly ascending order.
    for (id, &(u, v)) in endpoints.iter().enumerate() {
        let edge = id as u32;
        let po = out_cursor[u as usize];
        out_neighbors[po] = Neighbor { node: v, edge };
        out_cursor[u as usize] = po + 1;

        let pi = in_cursor[v as usize];
        in_neighbors[pi] = Neighbor { node: u, edge };
        in_cursor[v as usize] = pi + 1;
    }
    Ok(Arc::new(DiTopology {
        endpoints,
        out_offsets,
        out_neighbors,
        in_offsets,
        in_neighbors,
    }))
}

/// Bucket-sort attributed directed links `(u, v, data)` by `(u, v)` in `O(n + m)`
/// plus small per-row sorts, permuting payloads in-place via safe cycle decomposition.
fn sort_directed_links<E>(n: usize, links: &mut [(u32, u32, E)]) {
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

/// Simple directed network stored in dual compressed sparse rows (outgoing and incoming).
///
/// Self-loops `(u, u)` and duplicate arcs `(u, v)` are rejected, while reciprocal arcs
/// `(u, v)` and `(v, u)` are distinct and permitted. Clones share topology via `Arc`
/// and own independent node and edge attribute vectors.
#[derive(Clone, Debug)]
pub struct DiNetwork<N = (), E = ()> {
    topology: Arc<DiTopology>,
    nodes: Vec<N>,
    edges: Vec<E>,
}

impl DiNetwork {
    /// Build an unattributed directed network from `nodes` and directed `(u, v)` arcs.
    pub fn from_edges(
        nodes: u32,
        edges: impl IntoIterator<Item = (u32, u32)>,
    ) -> Result<Self, NetworkError> {
        let n = nodes as usize;
        let iter = edges.into_iter();
        let mut edge_pairs = Vec::with_capacity(iter.size_hint().0);
        let mut prev: Option<(u32, u32)> = None;
        let mut sorted_unique = true;
        for (u, v) in iter {
            let pair = directed_endpoints(nodes, u, v)?;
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

    /// Internal fast path for validated, strictly ascending, duplicate-free `(u, v)` pairs.
    pub(crate) fn from_sorted_unique_edges(
        nodes: u32,
        endpoints: Vec<(u32, u32)>,
    ) -> Result<Self, NetworkError> {
        let n = nodes as usize;
        let m = endpoints.len();
        debug_assert!(endpoints.iter().all(|&(u, v)| u < nodes && v < nodes && u != v));
        debug_assert!(endpoints.windows(2).all(|w| w[0] < w[1]));
        let topology = build_di_topology(n, endpoints)?;
        Ok(Self {
            topology,
            nodes: vec![(); n],
            edges: vec![(); m],
        })
    }

    /// Start an editable directed builder with `nodes` isolated nodes.
    pub fn builder(nodes: u32) -> DiNetworkBuilder {
        DiNetworkBuilder::new_unattributed(nodes)
    }

    /// Attach node and edge attributes without rebuilding the dual CSR topology.
    pub fn with_attributes<N, E>(
        self,
        node_fn: impl FnMut(u32) -> N,
        mut edge_fn: impl FnMut(u32, u32) -> E,
    ) -> DiNetwork<N, E> {
        DiNetwork {
            nodes: (0..self.node_count() as u32).map(node_fn).collect(),
            edges: self
                .endpoints()
                .iter()
                .map(|&(u, v)| edge_fn(u, v))
                .collect(),
            topology: self.topology,
        }
    }

    /// Expand an undirected [`Network`] into a symmetric [`DiNetwork`] with both
    /// `(u, v)` and `(v, u)` arcs for every undirected edge.
    pub fn from_undirected<N, E>(net: &Network<N, E>) -> DiNetwork<(), ()> {
        let n = net.node_count();
        let m2 = net.edge_count() * 2;
        let mut endpoints = Vec::with_capacity(m2);
        // Each undirected row `u` is already sorted ascending by neighbour `v`,
        // so iterating `u = 0..n` emits all `(u, v)` in strictly ascending order.
        for (u, row) in net.rows().enumerate() {
            let u32_id = u as u32;
            for link in row {
                endpoints.push((u32_id, link.node));
            }
        }
        Self::from_sorted_unique_edges(n as u32, endpoints)
            .expect("expanded undirected graph fits within directed CSR capacity")
    }
}

impl<N, E> DiNetwork<N, E> {
    /// Build an attributed directed network from node payloads and `(u, v, edge_data)` arcs.
    pub fn from_parts(
        nodes: Vec<N>,
        edges: impl IntoIterator<Item = (u32, u32, E)>,
    ) -> Result<Self, NetworkError> {
        let n = nodes.len();
        let count = u32::try_from(n).map_err(|_| NetworkError::TooLarge)?;
        let iter = edges.into_iter();
        let mut collected = Vec::with_capacity(iter.size_hint().0);
        let mut prev: Option<(u32, u32)> = None;
        let mut sorted_unique = true;
        for (u, v, data) in iter {
            let pair = directed_endpoints(count, u, v)?;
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
            sort_directed_links(n, &mut collected);
            for w in collected.windows(2) {
                if w[0].0 == w[1].0 && w[0].1 == w[1].1 {
                    return Err(NetworkError::Duplicate(w[0].0, w[0].1));
                }
            }
        }
        Self::from_unique_parts(nodes, collected, true)
    }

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
            sort_directed_links(n, &mut links);
        }
        let mut endpoints = Vec::with_capacity(m);
        let mut edges = Vec::with_capacity(m);
        for (u, v, data) in links {
            endpoints.push((u, v));
            edges.push(data);
        }
        let topology = build_di_topology(n, endpoints)?;
        Ok(Self {
            topology,
            nodes,
            edges,
        })
    }

    #[inline]
    pub(crate) fn topology(&self) -> &DiTopology {
        &self.topology
    }

    /// Number of nodes.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of directed edges (arcs).
    #[inline]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Stable opaque identifier for the shared dual-CSR topology allocation while it lives.
    #[inline]
    pub fn topology_id(&self) -> usize {
        Arc::as_ptr(&self.topology) as usize
    }

    /// Dense node payloads indexed by node ID.
    #[inline]
    pub fn nodes(&self) -> &[N] {
        &self.nodes
    }

    /// Mutable dense node payloads indexed by node ID.
    #[inline]
    pub fn nodes_mut(&mut self) -> &mut [N] {
        &mut self.nodes
    }

    /// Dense edge payloads indexed by canonical edge ID (sorted `(u, v)` order).
    #[inline]
    pub fn edges(&self) -> &[E] {
        &self.edges
    }

    /// Mutable dense edge payloads indexed by canonical edge ID.
    #[inline]
    pub fn edges_mut(&mut self) -> &mut [E] {
        &mut self.edges
    }

    /// Canonical directed edge endpoints `(u, v)` sorted ascending by `(u, v)`.
    #[inline]
    pub fn endpoints(&self) -> &[(u32, u32)] {
        &self.topology.endpoints
    }

    /// Outgoing neighbours of `u`, sorted ascending by target node ID.
    #[inline]
    pub fn out_neighbors(&self, u: u32) -> Option<&[Neighbor]> {
        let i = u as usize;
        if i >= self.node_count() {
            return None;
        }
        Some(self.topology.out_neighbors(i))
    }

    /// Incoming neighbours of `u`, sorted ascending by source node ID.
    /// Each `Neighbor::edge` indexes the same canonical entry in [`Self::edges`].
    #[inline]
    pub fn in_neighbors(&self, u: u32) -> Option<&[Neighbor]> {
        let i = u as usize;
        if i >= self.node_count() {
            return None;
        }
        Some(self.topology.in_neighbors(i))
    }

    /// Out-degree of `u` in O(1) time.
    #[inline]
    pub fn out_degree(&self, u: u32) -> Option<usize> {
        let i = u as usize;
        if i >= self.node_count() {
            return None;
        }
        Some(self.topology.out_degree(i))
    }

    /// In-degree of `u` in O(1) time.
    #[inline]
    pub fn in_degree(&self, u: u32) -> Option<usize> {
        let i = u as usize;
        if i >= self.node_count() {
            return None;
        }
        Some(self.topology.in_degree(i))
    }

    /// Total degree (`in_degree + out_degree`) of `u` in O(1) time.
    #[inline]
    pub fn total_degree(&self, u: u32) -> Option<usize> {
        let i = u as usize;
        if i >= self.node_count() {
            return None;
        }
        Some(self.topology.in_degree(i) + self.topology.out_degree(i))
    }

    /// All outgoing adjacency rows in node ID order without per-node allocations.
    #[inline]
    pub fn out_rows(&self) -> impl ExactSizeIterator<Item = &[Neighbor]> {
        let t = &self.topology;
        t.out_offsets
            .windows(2)
            .map(|p| &t.out_neighbors[p[0]..p[1]])
    }

    /// All incoming adjacency rows in node ID order without per-node allocations.
    #[inline]
    pub fn in_rows(&self) -> impl ExactSizeIterator<Item = &[Neighbor]> {
        let t = &self.topology;
        t.in_offsets
            .windows(2)
            .map(|p| &t.in_neighbors[p[0]..p[1]])
    }

    /// Look up the canonical edge ID of arc `(u, v)` in `O(log out_degree(u))` time.
    #[inline]
    pub fn edge_between(&self, u: u32, v: u32) -> Option<u32> {
        let row = self.out_neighbors(u)?;
        let idx = row.binary_search_by_key(&v, |nbr| nbr.node).ok()?;
        Some(row[idx].edge)
    }

    /// Convert to an unattributed undirected [`Network`], merging reciprocal pairs `(u, v)`
    /// and `(v, u)` into a single undirected edge.
    pub fn to_undirected(&self) -> Network<(), ()> {
        let n = self.node_count();
        let mut pairs = Vec::with_capacity(self.edge_count());
        for &(u, v) in self.endpoints() {
            pairs.push((u.min(v), u.max(v)));
        }
        sort_edge_pairs(n, &mut pairs);
        pairs.dedup();
        Network::from_sorted_unique_edges(n as u32, pairs)
            .expect("undirected projection fits within CSR capacity")
    }

    /// See [`strongly_connected_components`].
    pub fn strongly_connected_components(&self) -> Vec<Vec<u32>> {
        structure::strongly_connected_components(self)
    }

    /// See [`is_strongly_connected`].
    pub fn is_strongly_connected(&self) -> bool {
        structure::is_strongly_connected(self)
    }

    /// See [`weakly_connected_components`].
    pub fn weakly_connected_components(&self) -> Vec<Vec<u32>> {
        structure::weakly_connected_components(self)
    }

    /// See [`is_weakly_connected`].
    pub fn is_weakly_connected(&self) -> bool {
        structure::is_weakly_connected(self)
    }

    /// See [`condensation_dag`].
    pub fn condensation_dag(&self) -> (DiNetwork<Vec<u32>, ()>, Vec<usize>) {
        structure::condensation_dag(self)
    }

    /// See [`topological_sort`].
    pub fn topological_sort(&self) -> Option<Vec<u32>> {
        structure::topological_sort(self)
    }

    /// See [`is_dag`].
    pub fn is_dag(&self) -> bool {
        structure::is_dag(self)
    }

    /// See [`ancestors`].
    pub fn ancestors(&self, u: u32) -> Vec<u32> {
        structure::ancestors(self, u)
    }

    /// See [`descendants`].
    pub fn descendants(&self, u: u32) -> Vec<u32> {
        structure::descendants(self, u)
    }

    /// See [`dag_longest_path`].
    pub fn dag_longest_path(&self) -> Option<Vec<u32>> {
        structure::dag_longest_path(self)
    }
}

impl<N: Clone, E: Clone> DiNetwork<N, E> {
    /// Return a new directed network with every arc `(u, v)` reversed to `(v, u)`,
    /// preserving all node and edge payloads in `O(n + m)` time.
    pub fn reversed(&self) -> DiNetwork<N, E> {
        let n = self.node_count();
        let m = self.edge_count();
        let mut endpoints = Vec::with_capacity(m);
        let mut edges = Vec::with_capacity(m);
        // `in_rows()` iterates `v = 0..n` with sources `u` already sorted ascending,
        // so `(v, u)` pairs are already in strictly ascending canonical order.
        for (v, row) in self.in_rows().enumerate() {
            let v_id = v as u32;
            for link in row {
                endpoints.push((v_id, link.node));
                edges.push(self.edges[link.edge as usize].clone());
            }
        }
        let topology = build_di_topology(n, endpoints)
            .expect("reversed graph has identical node and edge counts");
        DiNetwork {
            topology,
            nodes: self.nodes.clone(),
            edges,
        }
    }

    /// Copy the directed graph into an editable [`DiNetworkBuilder`].
    pub fn edit(&self) -> DiNetworkBuilder<N, E> {
        builder::edit_from(self)
    }
}
