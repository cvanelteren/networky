use crate::{HyperError, Hypergraph, build_hyper_topology, canonicalize_edge_members};

/// Editable builder for constructing a [`Hypergraph`] incrementally.
///
/// For bulk construction from a known edge list, prefer [`Hypergraph::from_hyperedges`] or
/// [`Hypergraph::from_parts`].
#[derive(Clone, Debug)]
pub struct HypergraphBuilder<N = (), E = ()> {
    nodes: Vec<N>,
    edges: Vec<(Vec<u32>, E)>,
}

impl HypergraphBuilder<(), ()> {
    /// Create a builder with `nodes` empty-payload vertices and no hyperedges.
    pub fn new(nodes: u32) -> Self {
        Self {
            nodes: vec![(); nodes as usize],
            edges: Vec::new(),
        }
    }
}

impl<N: Clone, E: Clone> Hypergraph<N, E> {
    /// Copy the hypergraph into an editable [`HypergraphBuilder`].
    pub fn edit(&self) -> HypergraphBuilder<N, E> {
        let edges = self
            .edge_rows()
            .zip(self.edges.iter())
            .map(|(members, data)| (members.to_vec(), data.clone()))
            .collect();
        HypergraphBuilder {
            nodes: self.nodes.clone(),
            edges,
        }
    }
}

impl<N> HypergraphBuilder<N, ()> {
    /// Append an unweighted hyperedge, returning its assigned hyperedge ID.
    pub fn add_hyperedge(
        &mut self,
        members: impl IntoIterator<Item = u32>,
    ) -> Result<u32, HyperError> {
        self.add_hyperedge_with(members, ())
    }

    /// Append a batch of unweighted hyperedges atomically (all validated before mutation).
    pub fn add_hyperedges<I, J>(&mut self, edges: I) -> Result<(), HyperError>
    where
        I: IntoIterator<Item = J>,
        J: IntoIterator<Item = u32>,
    {
        self.add_hyperedges_with(edges.into_iter().map(|m| (m, ())))
    }
}

impl<N, E> HypergraphBuilder<N, E> {
    /// Create a builder from explicit node payloads (`0..nodes.len()`).
    pub fn from_nodes(nodes: Vec<N>) -> Result<Self, HyperError> {
        u32::try_from(nodes.len()).map_err(|_| HyperError::TooLarge)?;
        Ok(Self {
            nodes,
            edges: Vec::new(),
        })
    }

    /// Current vertex count.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Current hyperedge count.
    #[inline]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Append a single attributed hyperedge, returning its tentative ID.
    pub fn add_hyperedge_with(
        &mut self,
        members: impl IntoIterator<Item = u32>,
        data: E,
    ) -> Result<u32, HyperError> {
        let idx = self.edges.len();
        let edge_id = u32::try_from(idx).map_err(|_| HyperError::TooLarge)?;
        let n = self.nodes.len() as u32;
        let mut buf = Vec::new();
        canonicalize_edge_members(n, idx, members, &mut buf)?;
        self.edges.push((buf, data));
        Ok(edge_id)
    }

    /// Append a batch of attributed hyperedges atomically (all validated before mutation).
    pub fn add_hyperedges_with<I, J>(&mut self, edges: I) -> Result<(), HyperError>
    where
        I: IntoIterator<Item = (J, E)>,
        J: IntoIterator<Item = u32>,
    {
        let n = self.nodes.len() as u32;
        let base = self.edges.len();
        let iter = edges.into_iter();
        let mut staged = Vec::with_capacity(iter.size_hint().0);
        for (offset, (members, data)) in iter.enumerate() {
            let idx = base.checked_add(offset).ok_or(HyperError::TooLarge)?;
            if idx > u32::MAX as usize {
                return Err(HyperError::TooLarge);
            }
            let mut buf = Vec::new();
            canonicalize_edge_members(n, idx, members, &mut buf)?;
            staged.push((buf, data));
        }
        self.edges.extend(staged);
        Ok(())
    }

    /// Remove hyperedge `edge` by ID (shifting subsequent hyperedge IDs down by one).
    pub fn remove_hyperedge(&mut self, edge: u32) -> Result<E, HyperError> {
        let idx = edge as usize;
        if idx >= self.edges.len() {
            return Err(HyperError::UnknownEdge(edge));
        }
        Ok(self.edges.remove(idx).1)
    }

    /// Consume the builder and construct the immutable dual-CSR [`Hypergraph`].
    pub fn build(self) -> Result<Hypergraph<N, E>, HyperError> {
        let n = self.nodes.len();
        let m = self.edges.len();
        let total: usize = self.edges.iter().map(|(members, _)| members.len()).sum();
        let mut edge_offsets = Vec::with_capacity(m + 1);
        edge_offsets.push(0);
        let mut edge_nodes = Vec::with_capacity(total);
        let mut edge_data = Vec::with_capacity(m);
        for (members, data) in self.edges {
            edge_nodes.extend_from_slice(&members);
            edge_offsets.push(edge_nodes.len());
            edge_data.push(data);
        }
        let topology = build_hyper_topology(n, edge_offsets, edge_nodes)?;
        Ok(Hypergraph::from_topology(topology, self.nodes, edge_data))
    }
}
