//! Duality, clique expansions, s-line graphs, bipartite incidence graphs, antichain
//! reduction, and subhypergraph extraction.

use crate::{
    HyperError, HyperTopology, Hypergraph, build_hyper_topology, sorted_intersection_len,
    sorted_is_subset,
};
use networky::Network;
use std::sync::Arc;

/// Weighting scheme for [`Hypergraph::weighted_clique_expansion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CliqueWeightMode {
    /// Edge weight equals the number of hyperedges containing both endpoints.
    Count,
    /// Each hyperedge `e` of size `|e| >= 2` contributes `1 / (|e| - 1)` to every pair
    /// `(u, v)` in `e`, preserving node degree under the hypergraph random walk.
    InverseOrderMinusOne,
}

impl<N, E> Hypergraph<N, E> {
    /// Construct the dual hypergraph `H*`, swapping vertices and hyperedges.
    ///
    /// Original hyperedges `0..m` become dual vertices `0..m` (inheriting edge payloads `E`).
    /// Original non-isolated vertices become dual hyperedges in ascending original vertex ID
    /// order (inheriting node payloads `N`). Isolated original vertices are omitted cleanly
    /// since hyperedges must be non-empty.
    ///
    /// When `self` has no isolated vertices, `self.dual().dual()` is an exact involution
    /// preserving identical vertex count, hyperedge count, incidence structure, and payloads.
    pub fn dual(&self) -> Hypergraph<E, N>
    where
        N: Clone,
        E: Clone,
    {
        let topo = self.topology();
        let n = topo.node_count();
        let m = topo.edge_count();
        let has_isolated = (0..n).any(|u| topo.node_degree(u) == 0);

        if !has_isolated {
            // Fast path: exact CSR transpose with zero re-sorting or filtering.
            let dual_topo = Arc::new(HyperTopology {
                edge_offsets: topo.node_offsets.clone(),
                edge_nodes: topo.node_edges.clone(),
                node_offsets: topo.edge_offsets.clone(),
                node_edges: topo.edge_nodes.clone(),
            });
            return Hypergraph::from_topology(dual_topo, self.edges().to_vec(), self.nodes().to_vec());
        }

        let mut dual_edge_offsets = Vec::with_capacity(n + 1);
        dual_edge_offsets.push(0);
        let mut dual_edge_nodes = Vec::with_capacity(topo.total_incidences());
        let mut dual_edge_data = Vec::with_capacity(n);

        for u in 0..n {
            let inc = topo.incident_edges(u);
            if inc.is_empty() {
                continue;
            }
            dual_edge_nodes.extend_from_slice(inc);
            dual_edge_offsets.push(dual_edge_nodes.len());
            dual_edge_data.push(self.nodes()[u].clone());
        }

        let dual_topo = build_hyper_topology(m, dual_edge_offsets, dual_edge_nodes)
            .expect("dual hypergraph always fits Hypergraph limits");
        Hypergraph::from_topology(dual_topo, self.edges().to_vec(), dual_edge_data)
    }

    /// Unweighted 2-section (clique expansion) graph on vertices `0..node_count()`.
    ///
    /// An undirected edge `(u, v)` is present iff `u` and `v` co-occur in at least one
    /// hyperedge. Hyperedges of size `1` contribute no edges.
    pub fn clique_expansion(&self) -> Network<(), ()> {
        let topo = self.topology();
        let n = topo.node_count();
        let mut seen = vec![0u32; n];
        let mut touched = Vec::new();
        let mut pairs = Vec::new();

        for u in 0..n {
            let inc = topo.incident_edges(u);
            if inc.is_empty() {
                continue;
            }
            let u32_id = u as u32;
            let stamp = u32_id.wrapping_add(1);
            touched.clear();

            for &e in inc {
                let members = topo.edge_members(e as usize);
                if members.len() < 2 {
                    continue;
                }
                let start = members.partition_point(|&v| v <= u32_id);
                for &v in &members[start..] {
                    let vi = v as usize;
                    if seen[vi] != stamp {
                        seen[vi] = stamp;
                        touched.push(v);
                    }
                }
            }

            if touched.len() > 1 {
                touched.sort_unstable();
            }
            for &v in &touched {
                pairs.push((u32_id, v));
            }
        }

        Network::from_edges(n as u32, pairs)
            .expect("canonical deduplicated clique expansion is always a valid Network")
    }

    /// Weighted 2-section (clique expansion) graph on vertices `0..node_count()`.
    ///
    /// - [`CliqueWeightMode::Count`]: weight equals the number of shared hyperedges.
    /// - [`CliqueWeightMode::InverseOrderMinusOne`]: weight equals
    ///   `sum_{e containing u, v} 1 / (|e| - 1)`.
    pub fn weighted_clique_expansion(&self, mode: CliqueWeightMode) -> Network<(), f64> {
        let topo = self.topology();
        let n = topo.node_count();
        let mut seen = vec![0u32; n];
        let mut accum = vec![0.0f64; n];
        let mut touched = Vec::new();
        let mut links = Vec::new();

        for u in 0..n {
            let inc = topo.incident_edges(u);
            if inc.is_empty() {
                continue;
            }
            let u32_id = u as u32;
            let stamp = u32_id.wrapping_add(1);
            touched.clear();

            for &e in inc {
                let members = topo.edge_members(e as usize);
                let k = members.len();
                if k < 2 {
                    continue;
                }
                let w = match mode {
                    CliqueWeightMode::Count => 1.0,
                    CliqueWeightMode::InverseOrderMinusOne => 1.0 / (k - 1) as f64,
                };
                let start = members.partition_point(|&v| v <= u32_id);
                for &v in &members[start..] {
                    let vi = v as usize;
                    if seen[vi] != stamp {
                        seen[vi] = stamp;
                        accum[vi] = w;
                        touched.push(v);
                    } else {
                        accum[vi] += w;
                    }
                }
            }

            if touched.len() > 1 {
                touched.sort_unstable();
            }
            for &v in &touched {
                links.push((u32_id, v, accum[v as usize]));
            }
        }

        Network::from_parts(vec![(); n], links)
            .expect("canonical weighted clique expansion is always a valid Network")
    }

    /// Build the `s`-line graph `L_s(H)` on vertices `0..edge_count()`.
    ///
    /// An undirected edge `(e1, e2)` with weight `|e1 ∩ e2|` exists iff `|e1 ∩ e2| >= s`.
    /// For `s >= 2`, filters out hyperedges with fewer than `s` vertices first and uses
    /// pigeonhole rare-member filtering over the `|e1| - s + 1` lowest-degree members of
    /// each eligible hyperedge to avoid `O(m^2)` hub scans. Returns an edgeless graph when
    /// `s == 0`.
    pub fn s_line_graph(&self, s: usize) -> Network<(), usize> {
        let topo = self.topology();
        let m = topo.edge_count();
        if s == 0 || m <= 1 {
            return Network::from_parts(vec![(); m], std::iter::empty::<(u32, u32, usize)>())
                .expect("empty s-line graph is always valid");
        }

        if s == 1 {
            let mut seen = vec![0u32; m];
            let mut counts = vec![0usize; m];
            let mut touched = Vec::new();
            let mut links = Vec::new();

            for e1 in 0..m {
                let members = topo.edge_members(e1);
                let e1_u32 = e1 as u32;
                let stamp = e1_u32.wrapping_add(1);
                touched.clear();

                for &u in members {
                    let inc = topo.incident_edges(u as usize);
                    let start = inc.partition_point(|&e2| e2 <= e1_u32);
                    for &e2 in &inc[start..] {
                        let idx = e2 as usize;
                        if seen[idx] != stamp {
                            seen[idx] = stamp;
                            counts[idx] = 1;
                            touched.push(e2);
                        } else {
                            counts[idx] += 1;
                        }
                    }
                }

                if touched.len() > 1 {
                    touched.sort_unstable();
                }
                for &e2 in &touched {
                    links.push((e1_u32, e2, counts[e2 as usize]));
                }
            }

            return Network::from_parts(vec![(); m], links)
                .expect("canonical s-line graph is always a valid Network");
        }

        // For s >= 2, filter out edges with |e| < s first and build a compact inverted index
        // containing only eligible edges, so hub degrees reflect surviving edges only.
        let n = topo.node_count();
        let mut eligible_count = 0usize;
        let mut filt_offsets = vec![0usize; n + 1];
        for e in 0..m {
            let members = topo.edge_members(e);
            if members.len() < s {
                continue;
            }
            eligible_count += 1;
            for &u in members {
                filt_offsets[u as usize + 1] += 1;
            }
        }
        if eligible_count <= 1 {
            return Network::from_parts(vec![(); m], std::iter::empty::<(u32, u32, usize)>())
                .expect("empty s-line graph is always valid");
        }
        for i in 1..=n {
            filt_offsets[i] += filt_offsets[i - 1];
        }
        let mut cursor = filt_offsets[..n].to_vec();
        let mut filt_edges = vec![0u32; filt_offsets[n]];
        for e in 0..m {
            let members = topo.edge_members(e);
            if members.len() < s {
                continue;
            }
            let eid = e as u32;
            for &u in members {
                let ui = u as usize;
                let pos = cursor[ui];
                filt_edges[pos] = eid;
                cursor[ui] = pos + 1;
            }
        }

        let mut seen = vec![0u32; m];
        let mut by_deg: Vec<(usize, u32)> = Vec::new();
        let mut touched: Vec<(u32, usize)> = Vec::new();
        let mut links = Vec::new();

        for e1 in 0..m {
            let members = topo.edge_members(e1);
            let k = members.len();
            if k < s {
                continue;
            }
            let e1_u32 = e1 as u32;
            let take = k - s + 1;

            if take == 1 {
                // Pigeonhole: when |e1| == s, every s-neighbor must contain every member of e1,
                // so scanning only the single rarest member suffices (already sorted & unique).
                let min_u = *members
                    .iter()
                    .min_by_key(|&&u| {
                        let ui = u as usize;
                        filt_offsets[ui + 1] - filt_offsets[ui]
                    })
                    .expect("s >= 2 implies non-empty edge");
                let ui = min_u as usize;
                let inc = &filt_edges[filt_offsets[ui]..filt_offsets[ui + 1]];
                let start = inc.partition_point(|&e2| e2 <= e1_u32);
                for &e2 in &inc[start..] {
                    let inter = sorted_intersection_len(members, topo.edge_members(e2 as usize));
                    if inter >= s {
                        links.push((e1_u32, e2, inter));
                    }
                }
                continue;
            }

            // Pigeonhole: any hyperedge sharing >= s vertices with e1 must contain at least
            // one of the `k - s + 1` lowest-degree vertices of e1.
            by_deg.clear();
            for &u in members {
                let ui = u as usize;
                by_deg.push((filt_offsets[ui + 1] - filt_offsets[ui], u));
            }
            by_deg.select_nth_unstable(take - 1);

            let stamp = e1_u32.wrapping_add(1);
            touched.clear();
            for &(_, u) in &by_deg[..take] {
                let ui = u as usize;
                let inc = &filt_edges[filt_offsets[ui]..filt_offsets[ui + 1]];
                let start = inc.partition_point(|&e2| e2 <= e1_u32);
                for &e2 in &inc[start..] {
                    let idx = e2 as usize;
                    if seen[idx] != stamp {
                        seen[idx] = stamp;
                        let inter = sorted_intersection_len(members, topo.edge_members(idx));
                        if inter >= s {
                            touched.push((e2, inter));
                        }
                    }
                }
            }

            if touched.len() > 1 {
                touched.sort_unstable_by_key(|&(e2, _)| e2);
            }
            for &(e2, w) in &touched {
                links.push((e1_u32, e2, w));
            }
        }

        Network::from_parts(vec![(); m], links)
            .expect("canonical s-line graph is always a valid Network")
    }

    /// Internal dual of `s_line_graph`: nodes `0..n` with undirected edge `(u, v)` of weight
    /// `|I(u) ∩ I(v)|` iff `u` and `v` share at least `s` hyperedges.
    pub(crate) fn node_s_adjacency_graph(&self, s: usize) -> Network<(), usize> {
        let topo = self.topology();
        let n = topo.node_count();
        if s == 0 || n <= 1 {
            return Network::from_parts(vec![(); n], std::iter::empty::<(u32, u32, usize)>())
                .expect("empty node s-adjacency graph is always valid");
        }

        if s == 1 {
            let mut seen = vec![0u32; n];
            let mut counts = vec![0usize; n];
            let mut touched = Vec::new();
            let mut links = Vec::new();

            for u in 0..n {
                let inc = topo.incident_edges(u);
                if inc.is_empty() {
                    continue;
                }
                let u_u32 = u as u32;
                let stamp = u_u32.wrapping_add(1);
                touched.clear();

                for &e in inc {
                    let members = topo.edge_members(e as usize);
                    let start = members.partition_point(|&v| v <= u_u32);
                    for &v in &members[start..] {
                        let vi = v as usize;
                        if seen[vi] != stamp {
                            seen[vi] = stamp;
                            counts[vi] = 1;
                            touched.push(v);
                        } else {
                            counts[vi] += 1;
                        }
                    }
                }

                if touched.len() > 1 {
                    touched.sort_unstable();
                }
                for &v in &touched {
                    links.push((u_u32, v, counts[v as usize]));
                }
            }

            return Network::from_parts(vec![(); n], links)
                .expect("canonical node s-adjacency graph is always a valid Network");
        }

        // Dual pigeonhole rare-edge filtering for s >= 2.
        let m = topo.edge_count();
        let mut eligible_count = 0usize;
        let mut filt_offsets = vec![0usize; m + 1];
        for u in 0..n {
            let inc = topo.incident_edges(u);
            if inc.len() < s {
                continue;
            }
            eligible_count += 1;
            for &e in inc {
                filt_offsets[e as usize + 1] += 1;
            }
        }
        if eligible_count <= 1 {
            return Network::from_parts(vec![(); n], std::iter::empty::<(u32, u32, usize)>())
                .expect("empty node s-adjacency graph is always valid");
        }
        for i in 1..=m {
            filt_offsets[i] += filt_offsets[i - 1];
        }
        let mut cursor = filt_offsets[..m].to_vec();
        let mut filt_nodes = vec![0u32; filt_offsets[m]];
        for u in 0..n {
            let inc = topo.incident_edges(u);
            if inc.len() < s {
                continue;
            }
            let uid = u as u32;
            for &e in inc {
                let ei = e as usize;
                let pos = cursor[ei];
                filt_nodes[pos] = uid;
                cursor[ei] = pos + 1;
            }
        }

        let mut seen = vec![0u32; n];
        let mut by_size: Vec<(usize, u32)> = Vec::new();
        let mut touched: Vec<(u32, usize)> = Vec::new();
        let mut links = Vec::new();

        for u in 0..n {
            let inc = topo.incident_edges(u);
            let d = inc.len();
            if d < s {
                continue;
            }
            let u_u32 = u as u32;
            let take = d - s + 1;

            if take == 1 {
                let min_e = *inc
                    .iter()
                    .min_by_key(|&&e| {
                        let ei = e as usize;
                        filt_offsets[ei + 1] - filt_offsets[ei]
                    })
                    .expect("s >= 2 implies non-empty incident edge list");
                let ei = min_e as usize;
                let members = &filt_nodes[filt_offsets[ei]..filt_offsets[ei + 1]];
                let start = members.partition_point(|&v| v <= u_u32);
                for &v in &members[start..] {
                    let inter = sorted_intersection_len(inc, topo.incident_edges(v as usize));
                    if inter >= s {
                        links.push((u_u32, v, inter));
                    }
                }
                continue;
            }

            by_size.clear();
            for &e in inc {
                let ei = e as usize;
                by_size.push((filt_offsets[ei + 1] - filt_offsets[ei], e));
            }
            by_size.select_nth_unstable(take - 1);

            let stamp = u_u32.wrapping_add(1);
            touched.clear();
            for &(_, e) in &by_size[..take] {
                let ei = e as usize;
                let members = &filt_nodes[filt_offsets[ei]..filt_offsets[ei + 1]];
                let start = members.partition_point(|&v| v <= u_u32);
                for &v in &members[start..] {
                    let vi = v as usize;
                    if seen[vi] != stamp {
                        seen[vi] = stamp;
                        let inter = sorted_intersection_len(inc, topo.incident_edges(vi));
                        if inter >= s {
                            touched.push((v, inter));
                        }
                    }
                }
            }

            if touched.len() > 1 {
                touched.sort_unstable_by_key(|&(v, _)| v);
            }
            for &(v, w) in &touched {
                links.push((u_u32, v, w));
            }
        }

        Network::from_parts(vec![(); n], links)
            .expect("canonical node s-adjacency graph is always a valid Network")
    }

    /// Bipartite incidence (Levi) graph on `node_count() + edge_count()` vertices.
    ///
    /// Vertices `0..node_count()` represent original nodes (payload `true`) and vertices
    /// `node_count()..node_count() + edge_count()` represent hyperedges (payload `false`).
    /// An undirected edge `(u, node_count() + e)` exists iff `u ∈ e`.
    pub fn bipartite_incidence_graph(&self) -> Network<bool, ()> {
        let topo = self.topology();
        let n = topo.node_count();
        let m = topo.edge_count();
        let total_nodes = n + m;
        let mut node_flags = Vec::with_capacity(total_nodes);
        node_flags.resize(n, true);
        node_flags.resize(total_nodes, false);

        let n_u32 = n as u32;
        let mut links = Vec::with_capacity(topo.total_incidences());
        for u in 0..n {
            let u_u32 = u as u32;
            for &e in topo.incident_edges(u) {
                links.push((u_u32, n_u32 + e, ()));
            }
        }

        Network::from_parts(node_flags, links)
            .expect("bipartite incidence graph is always a valid Network")
    }

    /// Antichain (Sperner / toplex) reduction: removes any hyperedge strictly contained in
    /// another hyperedge (and removes later duplicate copies of identical hyperedges so no
    /// remaining hyperedge is a subset of another).
    ///
    /// Vertices and surviving hyperedge relative order and payloads are preserved.
    pub fn antichain_reduction(&self) -> Hypergraph<N, E>
    where
        N: Clone,
        E: Clone,
    {
        let topo = self.topology();
        let n = topo.node_count();
        let m = topo.edge_count();
        let mut edge_offsets = Vec::with_capacity(m + 1);
        edge_offsets.push(0);
        let mut edge_nodes = Vec::with_capacity(topo.total_incidences());
        let mut edge_data = Vec::with_capacity(m);

        for e in 0..m {
            let members = topo.edge_members(e);
            let k = members.len();
            // Any superset of `e` must contain every vertex of `e`, so search only the
            // incident hyperedges of `e`'s lowest-degree vertex.
            let min_u = *members
                .iter()
                .min_by_key(|&&u| topo.node_degree(u as usize))
                .expect("hyperedges are non-empty");
            let e_u32 = e as u32;
            let mut dominated = false;
            for &other in topo.incident_edges(min_u as usize) {
                if other == e_u32 {
                    continue;
                }
                let other_members = topo.edge_members(other as usize);
                let ok = other_members.len();
                if (ok > k || (ok == k && other < e_u32)) && sorted_is_subset(members, other_members)
                {
                    dominated = true;
                    break;
                }
            }
            if !dominated {
                edge_nodes.extend_from_slice(members);
                edge_offsets.push(edge_nodes.len());
                edge_data.push(self.edges()[e].clone());
            }
        }

        let new_topo = build_hyper_topology(n, edge_offsets, edge_nodes)
            .expect("antichain reduction always fits Hypergraph limits");
        Hypergraph::from_topology(new_topo, self.nodes().to_vec(), edge_data)
    }

    /// Induced subhypergraph on `keep_nodes` (sorted, deduplicated, remapped to `0..k`),
    /// retaining every hyperedge completely contained in `keep_nodes` (`e ⊆ keep_nodes`).
    ///
    /// Returns [`HyperError::UnknownNode`] if any ID in `keep_nodes` is out of range.
    pub fn subhypergraph(&self, keep_nodes: &[u32]) -> Result<Hypergraph<N, E>, HyperError>
    where
        N: Clone,
        E: Clone,
    {
        self.subhypergraph_impl(keep_nodes, true)
    }

    /// Restricted (Berge trace) subhypergraph on `keep_nodes` (sorted, deduplicated, remapped
    /// to `0..k`), retaining the non-empty intersection `e ∩ keep_nodes` of every hyperedge
    /// meeting `keep_nodes`.
    ///
    /// Returns [`HyperError::UnknownNode`] if any ID in `keep_nodes` is out of range.
    pub fn restricted_subhypergraph(
        &self,
        keep_nodes: &[u32],
    ) -> Result<Hypergraph<N, E>, HyperError>
    where
        N: Clone,
        E: Clone,
    {
        self.subhypergraph_impl(keep_nodes, false)
    }

    fn subhypergraph_impl(
        &self,
        keep_nodes: &[u32],
        require_full_containment: bool,
    ) -> Result<Hypergraph<N, E>, HyperError>
    where
        N: Clone,
        E: Clone,
    {
        let topo = self.topology();
        let n = topo.node_count();
        let n_u32 = n as u32;
        let mut kept = Vec::with_capacity(keep_nodes.len());
        for &u in keep_nodes {
            if u >= n_u32 {
                return Err(HyperError::UnknownNode(u));
            }
            kept.push(u);
        }
        kept.sort_unstable();
        kept.dedup();

        const ABSENT: u32 = u32::MAX;
        let mut remap = vec![ABSENT; n];
        let mut new_nodes = Vec::with_capacity(kept.len());
        for (new_id, &old_u) in kept.iter().enumerate() {
            remap[old_u as usize] = new_id as u32;
            new_nodes.push(self.nodes()[old_u as usize].clone());
        }

        let mut edge_offsets = vec![0usize];
        let mut edge_nodes = Vec::new();
        let mut edge_data = Vec::new();
        let mut buf = Vec::new();

        for (e, members) in self.edge_rows().enumerate() {
            buf.clear();
            let mut all_in = true;
            for &u in members {
                let mapped = remap[u as usize];
                if mapped != ABSENT {
                    buf.push(mapped);
                } else {
                    all_in = false;
                    if require_full_containment {
                        break;
                    }
                }
            }
            let keep_edge = if require_full_containment {
                all_in && !buf.is_empty()
            } else {
                !buf.is_empty()
            };
            if keep_edge {
                edge_nodes.extend_from_slice(&buf);
                edge_offsets.push(edge_nodes.len());
                edge_data.push(self.edges()[e].clone());
            }
        }

        let new_topo = build_hyper_topology(new_nodes.len(), edge_offsets, edge_nodes)?;
        Ok(Hypergraph::from_topology(new_topo, new_nodes, edge_data))
    }
}
