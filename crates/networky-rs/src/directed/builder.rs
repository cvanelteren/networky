//! Editable builder for [`DiNetwork`].

use crate::directed::{DiNetwork, directed_endpoints};
use crate::{NetworkError, pack_edge};
use std::collections::{HashMap, hash_map::Entry};
use std::hash::{BuildHasher, Hasher};

#[derive(Clone, Copy, Default)]
struct FastArcBuildHasher;

struct FastArcHasher(u64);

impl Hasher for FastArcHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

impl BuildHasher for FastArcBuildHasher {
    type Hasher = FastArcHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastArcHasher(0)
    }
}

/// Editable input to a [`DiNetwork`]. Use [`DiNetwork::from_parts`] for bulk
/// construction when the complete edge list is already available.
pub struct DiNetworkBuilder<N = (), E = ()> {
    nodes: Vec<N>,
    links: HashMap<u64, E, FastArcBuildHasher>,
}

impl DiNetworkBuilder<(), ()> {
    pub(crate) fn new_unattributed(nodes: u32) -> Self {
        Self {
            nodes: vec![(); nodes as usize],
            links: HashMap::with_hasher(FastArcBuildHasher),
        }
    }
}

pub(crate) fn edit_from<N: Clone, E: Clone>(g: &DiNetwork<N, E>) -> DiNetworkBuilder<N, E> {
    let mut links = HashMap::with_capacity_and_hasher(g.edge_count(), FastArcBuildHasher);
    for (&(u, v), data) in g.endpoints().iter().zip(g.edges().iter()) {
        links.insert(pack_edge(u, v), data.clone());
    }
    DiNetworkBuilder {
        nodes: g.nodes().to_vec(),
        links,
    }
}

impl<N> DiNetworkBuilder<N, ()> {
    /// Add one unattributed directed arc `(u, v)`.
    pub fn add_edge(&mut self, u: u32, v: u32) -> Result<(), NetworkError> {
        self.add_edge_with(u, v, ())
    }

    /// Add a batch of directed arcs atomically; reject the whole batch if any arc is invalid.
    pub fn add_edges(
        &mut self,
        pairs: impl IntoIterator<Item = (u32, u32)>,
    ) -> Result<(), NetworkError> {
        self.add_edges_with(pairs.into_iter().map(|(u, v)| (u, v, ())))
    }
}

impl<N, E> DiNetworkBuilder<N, E> {
    /// Start a builder with explicit node payloads. Node IDs are zero-based positions.
    pub fn from_nodes(nodes: Vec<N>) -> Result<Self, NetworkError> {
        u32::try_from(nodes.len()).map_err(|_| NetworkError::TooLarge)?;
        Ok(Self {
            nodes,
            links: HashMap::with_hasher(FastArcBuildHasher),
        })
    }

    /// Add one attributed directed arc `(u, v)`. Reciprocal `(v, u)` is distinct.
    pub fn add_edge_with(&mut self, u: u32, v: u32, data: E) -> Result<(), NetworkError> {
        let (a, b) = directed_endpoints(self.nodes.len() as u32, u, v)?;
        match self.links.entry(pack_edge(a, b)) {
            Entry::Vacant(slot) => {
                slot.insert(data);
                Ok(())
            }
            Entry::Occupied(_) => Err(NetworkError::Duplicate(a, b)),
        }
    }

    /// Validate all endpoints and duplicates before mutating the builder.
    pub fn add_edges_with(
        &mut self,
        links: impl IntoIterator<Item = (u32, u32, E)>,
    ) -> Result<(), NetworkError> {
        let iter = links.into_iter();
        let n = self.nodes.len() as u32;
        let mut batch = HashMap::with_capacity_and_hasher(iter.size_hint().0, FastArcBuildHasher);
        if self.links.is_empty() {
            for (u, v, data) in iter {
                let (a, b) = directed_endpoints(n, u, v)?;
                if batch.insert(pack_edge(a, b), data).is_some() {
                    return Err(NetworkError::Duplicate(a, b));
                }
            }
            self.links = batch;
        } else {
            for (u, v, data) in iter {
                let (a, b) = directed_endpoints(n, u, v)?;
                let key = pack_edge(a, b);
                if self.links.contains_key(&key) || batch.insert(key, data).is_some() {
                    return Err(NetworkError::Duplicate(a, b));
                }
            }
            self.links.extend(batch);
        }
        Ok(())
    }

    /// Remove a directed arc `(u, v)` and return its payload.
    pub fn remove_edge(&mut self, u: u32, v: u32) -> Result<E, NetworkError> {
        let (a, b) = directed_endpoints(self.nodes.len() as u32, u, v)?;
        self.links
            .remove(&pack_edge(a, b))
            .ok_or(NetworkError::MissingEdge(a, b))
    }

    /// Consume the builder and construct the dual-CSR [`DiNetwork`].
    pub fn build(self) -> Result<DiNetwork<N, E>, NetworkError> {
        let mut links = Vec::with_capacity(self.links.len());
        for (key, data) in self.links {
            links.push(((key >> 32) as u32, key as u32, data));
        }
        DiNetwork::from_unique_parts(self.nodes, links, false)
    }
}
