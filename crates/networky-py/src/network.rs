//! Undirected networks.

use crate::convert::{
    Floats, Ids, Pairs, array, check_labels, check_length, check_node, edge_pairs, floats,
    integers, pair_array, score_array, score_error, value_error,
};
use networky::{
    self as core, BetweennessOptions, Centrality, CentralityError, CommunityObjective,
    LeidenOptions,
};
use pyo3::prelude::*;

/// Undirected simple network with optional edge weights and node labels.
///
/// Nodes are the integers `0` to `node_count - 1`. Edges are stored once with the smaller
/// endpoint first, sorted by endpoint pair. Edge arrays follow that order.
#[pyclass(frozen, module = "networky")]
pub struct Network {
    pub net: core::Network,
    pub weights: Option<Vec<f64>>,
    pub labels: Option<Vec<String>>,
}

/// Result of community detection.
#[pyclass(frozen, module = "networky")]
pub struct Partition {
    membership: Vec<u32>,
    /// Number of communities.
    #[pyo3(get)]
    count: usize,
    /// Final value of the objective.
    #[pyo3(get)]
    quality: f64,
    /// Number of outer iterations performed.
    #[pyo3(get)]
    iterations: usize,
}

impl Partition {
    pub fn new(membership: Vec<u32>, count: usize, quality: f64, iterations: usize) -> Self {
        Self {
            membership,
            count,
            quality,
            iterations,
        }
    }
}

#[pymethods]
impl Partition {
    /// Community of each node, numbered by first appearance.
    #[getter]
    fn membership<'py>(&self, py: Python<'py>) -> Ids<'py> {
        array(py, self.membership.clone())
    }

    fn __len__(&self) -> usize {
        self.count
    }

    fn __repr__(&self) -> String {
        format!(
            "Partition(count={}, quality={:.6})",
            self.count, self.quality
        )
    }
}

impl From<core::Network> for Network {
    fn from(net: core::Network) -> Self {
        Self {
            net,
            weights: None,
            labels: None,
        }
    }
}

impl Network {
    /// Copy of the topology that carries one value per edge.
    fn carrying<T: Copy>(&self, values: &[T]) -> core::Network<(), T> {
        let mut values = values.iter();
        self.net
            .clone()
            .with_attributes(|_| (), |_, _| *values.next().expect("one value per edge"))
    }

    fn with_weights(&self) -> PyResult<core::Network<(), f64>> {
        match &self.weights {
            Some(weights) => Ok(self.carrying(weights)),
            None => Err(value_error("the network has no weights")),
        }
    }

    fn with_costs(&self, distance: &Bound<'_, PyAny>) -> PyResult<core::Network<(), u32>> {
        let costs = integers(distance, "distance")?;
        check_length(costs.len(), self.net.edge_count(), "distance")?;
        Ok(self.carrying(&costs))
    }
}

/// Run a score method without the GIL and convert its fallible result.
macro_rules! solve {
    ($py:ident, $run:expr) => {
        score_array($py, $py.detach(|| $run))
    };
}

#[pymethods]
impl Network {
    #[new]
    #[pyo3(signature = (node_count, edges, weights=None, labels=None))]
    fn new(
        node_count: u32,
        edges: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
        labels: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let pairs = edge_pairs(edges)?;
        check_labels(labels.as_ref(), node_count as usize)?;
        let Some(weights) = weights else {
            let net = core::Network::from_edges(node_count, pairs).map_err(value_error)?;
            return Ok(Self {
                net,
                weights: None,
                labels,
            });
        };
        let weights = floats(weights, pairs.len(), "weights")?;
        // Sorting moves each weight with its edge.
        let links = pairs.into_iter().zip(weights).map(|((u, v), w)| (u, v, w));
        let sorted =
            core::Network::from_parts(vec![(); node_count as usize], links).map_err(value_error)?;
        let net = core::Network::from_edges(node_count, sorted.endpoints().iter().copied())
            .map_err(value_error)?;
        Ok(Self {
            net,
            weights: Some(sorted.edges().to_vec()),
            labels,
        })
    }

    #[getter]
    fn node_count(&self) -> usize {
        self.net.node_count()
    }

    #[getter]
    fn edge_count(&self) -> usize {
        self.net.edge_count()
    }

    /// Edges as an `(m, 2)` array with `u < v` in each row.
    #[getter]
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<Pairs<'py>> {
        pair_array(py, self.net.endpoints())
    }

    /// Edge weights, or `None` for an unweighted network.
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Option<Floats<'py>> {
        self.weights.clone().map(|weights| array(py, weights))
    }

    /// Node labels, or `None` for an unlabelled network.
    #[getter]
    fn labels(&self) -> Option<Vec<String>> {
        self.labels.clone()
    }

    fn __len__(&self) -> usize {
        self.net.node_count()
    }

    fn __repr__(&self) -> String {
        format!(
            "Network(node_count={}, edge_count={}, weighted={})",
            self.net.node_count(),
            self.net.edge_count(),
            if self.weights.is_some() {
                "True"
            } else {
                "False"
            },
        )
    }

    /// Neighbours of one node in ascending order.
    fn neighbors<'py>(&self, py: Python<'py>, node: u32) -> PyResult<Ids<'py>> {
        check_node(node, self.net.node_count())?;
        let row = self.net.neighbors(node).unwrap_or_default();
        Ok(array(py, row.iter().map(|link| link.node).collect()))
    }

    fn has_edge(&self, u: u32, v: u32) -> bool {
        let row = self.net.neighbors(u).unwrap_or_default();
        row.binary_search_by_key(&v, |link| link.node).is_ok()
    }

    /// Copy with other edge weights, or without weights.
    #[pyo3(signature = (weights))]
    fn with_edge_weights(&self, weights: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let weights = weights
            .map(|w| floats(w, self.net.edge_count(), "weights"))
            .transpose()?;
        Ok(Self {
            net: self.net.clone(),
            weights,
            labels: self.labels.clone(),
        })
    }

    // Structure

    fn density(&self) -> f64 {
        core::density(&self.net)
    }

    /// Connected components, ordered by their smallest node.
    fn connected_components(&self, py: Python<'_>) -> Vec<Vec<u32>> {
        py.detach(|| core::connected_components(&self.net))
    }

    fn is_connected(&self, py: Python<'_>) -> bool {
        py.detach(|| core::connected_components(&self.net).len() == 1)
    }

    /// Number of triangles through each node.
    fn triangles<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<u64>> {
        array(py, py.detach(|| core::triangles(&self.net)))
    }

    /// Local clustering coefficient of each node.
    fn clustering<'py>(&self, py: Python<'py>) -> Floats<'py> {
        array(py, py.detach(|| core::clustering(&self.net)))
    }

    fn average_clustering(&self, py: Python<'_>) -> f64 {
        py.detach(|| core::average_clustering(&self.net))
    }

    fn transitivity(&self, py: Python<'_>) -> f64 {
        py.detach(|| core::transitivity(&self.net))
    }

    /// Longest shortest path. Raises `ValueError` if the network is disconnected.
    fn diameter(&self, py: Python<'_>) -> PyResult<u32> {
        let summary = py.detach(|| core::hop_summary(&self.net));
        summary.map(|s| s.diameter).map_err(score_error)
    }

    /// Mean shortest-path length. Raises `ValueError` if the network is disconnected.
    fn average_path_length(&self, py: Python<'_>) -> PyResult<f64> {
        let summary = py.detach(|| core::hop_summary(&self.net));
        summary.map(|s| s.average_path_length).map_err(score_error)
    }

    // Local centralities

    /// Number of neighbours of each node.
    fn degree<'py>(&self, py: Python<'py>) -> Ids<'py> {
        array(py, self.net.degree())
    }

    /// Degree divided by the number of possible neighbours.
    fn degree_centrality<'py>(&self, py: Python<'py>) -> Floats<'py> {
        array(py, self.net.degree_centrality())
    }

    /// Sum of incident edge weights.
    fn strength<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        let net = self.with_weights()?;
        solve!(py, net.strength_by(|&w| w))
    }

    /// Relative drop in Laplacian energy when each node is removed.
    fn laplacian<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        solve!(py, self.net.laplacian())
    }

    /// Burt's effective size of each ego network.
    fn effective_size<'py>(&self, py: Python<'py>) -> Floats<'py> {
        array(py, py.detach(|| self.net.effective_size()))
    }

    /// Burt's constraint of each ego network.
    fn constraint<'py>(&self, py: Python<'py>) -> Floats<'py> {
        array(py, py.detach(|| self.net.constraint()))
    }

    /// k-core number of each node.
    fn core_number<'py>(&self, py: Python<'py>) -> Ids<'py> {
        array(py, py.detach(|| self.net.core_number()))
    }

    /// Onion peeling layer of each node. Isolated nodes are in layer 0.
    fn onion_layers<'py>(&self, py: Python<'py>) -> Ids<'py> {
        array(py, py.detach(|| self.net.onion_decomposition().layer))
    }

    // Shortest-path centralities

    /// Closeness with the Wasserman-Faust correction.
    ///
    /// `distance` gives a positive integer length per edge. Without it, edges count one.
    #[pyo3(signature = (distance=None))]
    fn closeness<'py>(
        &self,
        py: Python<'py>,
        distance: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Floats<'py>> {
        match distance {
            None => Ok(array(py, py.detach(|| self.net.closeness()))),
            Some(distance) => {
                let net = self.with_costs(distance)?;
                solve!(py, net.closeness_by_distance(|&d| d))
            }
        }
    }

    /// Sum of inverse distances to all other nodes.
    #[pyo3(signature = (distance=None))]
    fn harmonic<'py>(
        &self,
        py: Python<'py>,
        distance: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Floats<'py>> {
        match distance {
            None => Ok(array(py, py.detach(|| self.net.harmonic_hops()))),
            Some(distance) => {
                let net = self.with_costs(distance)?;
                solve!(py, net.harmonic_by_distance(|&d| d))
            }
        }
    }

    /// Exact shortest-path betweenness.
    #[pyo3(signature = (distance=None, normalized=true, endpoints=false))]
    fn betweenness<'py>(
        &self,
        py: Python<'py>,
        distance: Option<&Bound<'py, PyAny>>,
        normalized: bool,
        endpoints: bool,
    ) -> PyResult<Floats<'py>> {
        let options = BetweennessOptions {
            normalized,
            endpoints,
        };
        match distance {
            None => solve!(py, self.net.betweenness_with(options)),
            Some(distance) => {
                let net = self.with_costs(distance)?;
                solve!(py, net.betweenness_by_distance_with(|&d| d, options))
            }
        }
    }

    /// Sampled betweenness (KADABRA) within `epsilon` of the exact normalized score with
    /// probability at least `1 - delta`.
    #[pyo3(signature = (epsilon=0.01, delta=0.1, seed=0))]
    fn betweenness_approx<'py>(
        &self,
        py: Python<'py>,
        epsilon: f64,
        delta: f64,
        seed: u64,
    ) -> PyResult<Floats<'py>> {
        solve!(
            py,
            match self.net.betweenness_kadabra(epsilon, delta, seed) {
                Ok(result) if result.converged => Ok(result.scores),
                Ok(result) => Err(CentralityError::NoConvergence {
                    iterations: result.samples,
                }),
                Err(error) => Err(error),
            }
        )
    }

    /// Normalized shortest-path betweenness of each edge.
    #[pyo3(signature = (distance=None))]
    fn edge_betweenness<'py>(
        &self,
        py: Python<'py>,
        distance: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Floats<'py>> {
        match distance {
            None => solve!(py, self.net.edge_betweenness_hops()),
            Some(distance) => {
                let net = self.with_costs(distance)?;
                solve!(py, net.edge_betweenness_by_distance(|&d| d))
            }
        }
    }

    /// Newman load centrality.
    fn load<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        solve!(py, self.net.load_hops())
    }

    /// Share of the network each node can reach, weighted by distance.
    fn local_reaching<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        solve!(py, self.net.local_reaching())
    }

    // Spectral and walk centralities

    /// Eigenvector centrality with unit Euclidean norm.
    #[pyo3(signature = (weighted=false, max_iter=1000, tol=1e-6))]
    fn eigenvector<'py>(
        &self,
        py: Python<'py>,
        weighted: bool,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<Floats<'py>> {
        if weighted {
            let net = self.with_weights()?;
            solve!(py, net.eigenvector_by(|&w| w, max_iter, tol))
        } else {
            solve!(py, self.net.eigenvector_with(max_iter, tol))
        }
    }

    /// PageRank with damping `alpha`.
    #[pyo3(signature = (alpha=0.85, weighted=false, max_iter=1000, tol=1e-6))]
    fn pagerank<'py>(
        &self,
        py: Python<'py>,
        alpha: f64,
        weighted: bool,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<Floats<'py>> {
        if weighted {
            let net = self.with_weights()?;
            solve!(py, net.pagerank_by(|&w| w, alpha, max_iter, tol))
        } else {
            solve!(py, self.net.pagerank_with(alpha, max_iter, tol))
        }
    }

    /// Katz centrality with unit Euclidean norm. Converges for `alpha` below the inverse
    /// of the largest adjacency eigenvalue.
    #[pyo3(signature = (alpha=0.1, beta=1.0, weighted=false, max_iter=1000, tol=1e-6))]
    fn katz<'py>(
        &self,
        py: Python<'py>,
        alpha: f64,
        beta: f64,
        weighted: bool,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<Floats<'py>> {
        if weighted {
            let net = self.with_weights()?;
            solve!(py, net.katz_by(|&w| w, alpha, beta, max_iter, tol))
        } else {
            solve!(py, self.net.katz_by(|()| 1.0, alpha, beta, max_iter, tol))
        }
    }

    /// Hashimoto non-backtracking centrality.
    fn nonbacktracking<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        solve!(py, self.net.nonbacktracking().map(|result| result.scores))
    }

    /// Subgraph centrality. Limited to 512 nodes.
    fn subgraph<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        solve!(py, self.net.subgraph())
    }

    /// Current-flow (information) closeness. Needs a connected network of up to 1024 nodes.
    fn current_flow_closeness<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        solve!(py, self.net.current_flow_closeness())
    }

    /// Current-flow betweenness. Needs a connected network of up to 1024 nodes.
    fn current_flow_betweenness<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        solve!(py, self.net.current_flow_betweenness())
    }

    // Spreading and dismantling

    /// Up to `limit` seed nodes chosen by VoteRank, best first.
    #[pyo3(signature = (limit=None))]
    fn voterank<'py>(&self, py: Python<'py>, limit: Option<usize>) -> Ids<'py> {
        let limit = limit.unwrap_or(self.net.node_count());
        array(py, py.detach(|| self.net.voterank(limit)))
    }

    /// Morone-Makse collective influence at the given radius.
    #[pyo3(signature = (radius=2))]
    fn collective_influence<'py>(
        &self,
        py: Python<'py>,
        radius: usize,
    ) -> PyResult<Bound<'py, numpy::PyArray1<u64>>> {
        let scores = py.detach(|| self.net.collective_influence(radius));
        Ok(array(py, scores.map_err(score_error)?))
    }

    // Curvature

    /// Forman-Ricci curvature of each edge, optionally counting triangles.
    #[pyo3(signature = (augmented=false))]
    fn forman_ricci<'py>(&self, py: Python<'py>, augmented: bool) -> Floats<'py> {
        let scores = py.detach(|| {
            if augmented {
                self.net.forman_ricci_augmented()
            } else {
                self.net.forman_ricci()
            }
        });
        array(py, scores)
    }

    /// Ollivier-Ricci curvature of each edge with idleness `alpha`.
    #[pyo3(signature = (alpha=0.5))]
    fn ollivier_ricci<'py>(&self, py: Python<'py>, alpha: f64) -> PyResult<Floats<'py>> {
        solve!(py, self.net.ollivier_ricci(alpha))
    }

    // Communities

    /// Leiden communities. `objective` is `"modularity"` or `"cpm"`.
    #[pyo3(signature = (resolution=1.0, objective="modularity", weighted=false, seed=0, max_iterations=20))]
    fn leiden(
        &self,
        py: Python<'_>,
        resolution: f64,
        objective: &str,
        weighted: bool,
        seed: u64,
        max_iterations: usize,
    ) -> PyResult<Partition> {
        let options = LeidenOptions {
            objective: match objective {
                "modularity" => CommunityObjective::Modularity,
                "cpm" => CommunityObjective::Cpm,
                other => return Err(value_error(format!("unknown objective {other:?}"))),
            },
            resolution,
            seed,
            max_iterations,
            ..LeidenOptions::default()
        };
        let found = if weighted {
            let net = self.with_weights()?;
            py.detach(|| core::leiden_by(&net, |&w| w, options))
        } else {
            py.detach(|| core::leiden_with(&self.net, options))
        }
        .map_err(value_error)?;
        Ok(Partition::new(
            found.membership,
            found.community_count,
            found.quality,
            found.iterations,
        ))
    }

    /// Newman-Girvan modularity of a partition.
    #[pyo3(signature = (membership, resolution=1.0, weighted=false))]
    fn modularity(
        &self,
        membership: &Bound<'_, PyAny>,
        resolution: f64,
        weighted: bool,
    ) -> PyResult<f64> {
        let membership = integers(membership, "membership")?;
        check_length(membership.len(), self.net.node_count(), "membership")?;
        if weighted {
            let net = self.with_weights()?;
            core::community::modularity_by(&net, |&w| w, &membership, resolution)
        } else {
            core::modularity(&self.net, &membership, resolution)
        }
        .map_err(value_error)
    }

    // Flows and matchings

    /// Value of a minimum cut between two nodes, and the nodes on the source side.
    /// Edge weights act as capacities if `weighted` is set.
    #[pyo3(signature = (source, sink, weighted=false))]
    fn minimum_cut<'py>(
        &self,
        py: Python<'py>,
        source: u32,
        sink: u32,
        weighted: bool,
    ) -> PyResult<(f64, Ids<'py>)> {
        let cut = if weighted {
            let net = self.with_weights()?;
            py.detach(|| core::minimum_cut_by(&net, source, sink, |&w| w))
        } else {
            py.detach(|| core::minimum_cut(&self.net, source, sink))
        }
        .map_err(value_error)?;
        Ok((cut.value, array(py, cut.source_side)))
    }

    /// Edges of a maximum-cardinality matching as a `(k, 2)` array.
    fn maximum_matching<'py>(&self, py: Python<'py>) -> PyResult<Pairs<'py>> {
        let matching = py.detach(|| core::maximum_cardinality_matching(&self.net));
        pair_array(py, &matching.pairs)
    }

    /// Edges of a maximum-weight matching as a `(k, 2)` array, and its total weight.
    #[pyo3(signature = (max_cardinality=false))]
    fn max_weight_matching<'py>(
        &self,
        py: Python<'py>,
        max_cardinality: bool,
    ) -> PyResult<(Pairs<'py>, f64)> {
        let net = self.with_weights()?;
        let (matching, weight) = py
            .detach(|| core::max_weight_matching(&net, |&w| w, max_cardinality))
            .map_err(value_error)?;
        Ok((pair_array(py, &matching.pairs)?, weight))
    }
}
