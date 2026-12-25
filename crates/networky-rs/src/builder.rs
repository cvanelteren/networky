use crate::{Network, NetworkError, endpoints, pack_edge};
use std::collections::{HashMap, hash_map::Entry};
use std::hash::{BuildHasher, Hasher};

#[derive(Clone, Copy, Default)]
struct FastEdgeBuildHasher;

struct FastEdgeHasher(u64);

impl Hasher for FastEdgeHasher {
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
        // SplitMix64 finalizer gives strong bit avalanche across both low (bucket)
        // and high (hashbrown H2 tag) bits for packed (u32, u32) edge keys.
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

impl BuildHasher for FastEdgeBuildHasher {
    type Hasher = FastEdgeHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastEdgeHasher(0)
    }
}

/// Editable input to a network. Use bulk construction with
/// [`Network::from_parts`] if you already have the complete edge list.
pub struct NetworkBuilder<N = (), E = ()> {
    nodes: Vec<N>,
    links: HashMap<u64, E, FastEdgeBuildHasher>,
}

impl Network {
    /// Start with a declared population and no ties.
    pub fn builder(nodes: u32) -> NetworkBuilder {
        NetworkBuilder {
            nodes: vec![(); nodes as usize],
            links: HashMap::with_hasher(FastEdgeBuildHasher),
        }
    }
}

impl<N: Clone, E: Clone> Network<N, E> {
    /// Copy the graph into a builder for a batch of structural edits.
    /// Node IDs survive a rebuild. Edge IDs may change.
    pub fn edit(&self) -> NetworkBuilder<N, E> {
        let mut links = HashMap::with_capacity_and_hasher(self.edges.len(), FastEdgeBuildHasher);
        for (&(u, v), data) in self.endpoints().iter().zip(self.edges.iter()) {
            links.insert(pack_edge(u, v), data.clone());
        }
        NetworkBuilder {
            nodes: self.nodes.clone(),
            links,
        }
    }
}

impl<N> NetworkBuilder<N, ()> {
    pub fn add_edge(&mut self, u: u32, v: u32) -> Result<(), NetworkError> {
        self.add_edge_with(u, v, ())
    }

    /// Reject the whole batch if any edge is invalid.
    pub fn add_edges(
        &mut self,
        pairs: impl IntoIterator<Item = (u32, u32)>,
    ) -> Result<(), NetworkError> {
        self.add_edges_with(pairs.into_iter().map(|(a, b)| (a, b, ())))
    }
}

impl<N, E> NetworkBuilder<N, E> {
    /// Node IDs are the zero-based positions in the supplied vector.
    pub fn from_nodes(nodes: Vec<N>) -> Result<Self, NetworkError> {
        u32::try_from(nodes.len()).map_err(|_| NetworkError::TooLarge)?;
        Ok(Self {
            nodes,
            links: HashMap::with_hasher(FastEdgeBuildHasher),
        })
    }

    /// Add one attributed tie. Reversing the endpoints identifies the same tie.
    pub fn add_edge_with(&mut self, u: u32, v: u32, data: E) -> Result<(), NetworkError> {
        let (a, b) = endpoints(self.nodes.len() as u32, u, v)?;
        match self.links.entry(pack_edge(a, b)) {
            Entry::Vacant(slot) => {
                slot.insert(data);
                Ok(())
            }
            Entry::Occupied(_) => Err(NetworkError::Duplicate(a, b)),
        }
    }

    /// Check all endpoints and duplicates before changing the builder.
    pub fn add_edges_with(
        &mut self,
        links: impl IntoIterator<Item = (u32, u32, E)>,
    ) -> Result<(), NetworkError> {
        let iter = links.into_iter();
        let n = self.nodes.len() as u32;
        let mut batch = HashMap::with_capacity_and_hasher(iter.size_hint().0, FastEdgeBuildHasher);
        if self.links.is_empty() {
            for (u, v, data) in iter {
                let (a, b) = endpoints(n, u, v)?;
                if batch.insert(pack_edge(a, b), data).is_some() {
                    return Err(NetworkError::Duplicate(a, b));
                }
            }
            self.links = batch;
        } else {
            for (u, v, data) in iter {
                let (a, b) = endpoints(n, u, v)?;
                let key = pack_edge(a, b);
                if self.links.contains_key(&key) || batch.insert(key, data).is_some() {
                    return Err(NetworkError::Duplicate(a, b));
                }
            }
            self.links.extend(batch);
        }
        Ok(())
    }

    pub fn remove_edge(&mut self, u: u32, v: u32) -> Result<E, NetworkError> {
        let (a, b) = endpoints(self.nodes.len() as u32, u, v)?;
        self.links
            .remove(&pack_edge(a, b))
            .ok_or(NetworkError::MissingEdge(a, b))
    }

    /// Consume the editable graph and build the compact adjacency arrays.
    pub fn build(self) -> Result<Network<N, E>, NetworkError> {
        let mut links = Vec::with_capacity(self.links.len());
        for (key, data) in self.links {
            links.push(((key >> 32) as u32, key as u32, data));
        }
        Network::from_unique_parts(self.nodes, links, false)
    }
}
