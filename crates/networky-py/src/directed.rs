//! Directed networks.

use crate::convert::{
    Floats, Ids, Pairs, array, check_labels, check_node, edge_pairs, floats, pair_array,
    score_array, score_error, value_error,
};
use crate::network::Network;
use networky::{self as core, CentralityError, DiCentrality};
use pyo3::prelude::*;

/// Directed simple network with optional arc weights and node labels.
///
/// Arcs are sorted by `(source, target)`. Arc arrays follow that order.
#[pyclass(frozen, module = "networky")]
pub struct DiNetwork {
    pub net: core::DiNetwork,
    pub weights: Option<Vec<f64>>,
    pub labels: Option<Vec<String>>,
}

impl From<core::DiNetwork> for DiNetwork {
    fn from(net: core::DiNetwork) -> Self {
        Self {
            net,
            weights: None,
            labels: None,
        }
    }
}

impl DiNetwork {
    fn with_weights(&self) -> PyResult<core::DiNetwork<(), f64>> {
        let Some(weights) = &self.weights else {
            return Err(value_error("the network has no weights"));
        };
        let mut weights = weights.iter();
        Ok(self
            .net
            .clone()
            .with_attributes(|_| (), |_, _| *weights.next().expect("one weight per arc")))
    }
}

#[pymethods]
impl DiNetwork {
    #[new]
    #[pyo3(signature = (node_count, edges, weights=None, labels=None))]
    pub fn new(
        node_count: u32,
        edges: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
        labels: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let pairs = edge_pairs(edges)?;
        check_labels(labels.as_ref(), node_count as usize)?;
        let Some(weights) = weights else {
            let net = core::DiNetwork::from_edges(node_count, pairs).map_err(value_error)?;
            return Ok(Self {
                net,
                weights: None,
                labels,
            });
        };
        let weights = floats(weights, pairs.len(), "weights")?;
        let links = pairs.into_iter().zip(weights).map(|((u, v), w)| (u, v, w));
        let sorted = core::DiNetwork::from_parts(vec![(); node_count as usize], links)
            .map_err(value_error)?;
        let net = core::DiNetwork::from_edges(node_count, sorted.endpoints().iter().copied())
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

    /// Arcs as an `(m, 2)` array of source and target.
    #[getter]
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<Pairs<'py>> {
        pair_array(py, self.net.endpoints())
    }

    /// Arc weights, or `None` for an unweighted network.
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
            "DiNetwork(node_count={}, edge_count={}, weighted={})",
            self.net.node_count(),
            self.net.edge_count(),
            if self.weights.is_some() {
                "True"
            } else {
                "False"
            },
        )
    }

    /// Targets of the arcs leaving one node.
    fn successors<'py>(&self, py: Python<'py>, node: u32) -> PyResult<Ids<'py>> {
        check_node(node, self.net.node_count())?;
        let row = self.net.out_neighbors(node).unwrap_or_default();
        Ok(array(py, row.iter().map(|link| link.node).collect()))
    }

    /// Sources of the arcs entering one node.
    fn predecessors<'py>(&self, py: Python<'py>, node: u32) -> PyResult<Ids<'py>> {
        check_node(node, self.net.node_count())?;
        let row = self.net.in_neighbors(node).unwrap_or_default();
        Ok(array(py, row.iter().map(|link| link.node).collect()))
    }

    fn has_edge(&self, u: u32, v: u32) -> bool {
        (u as usize) < self.net.node_count() && self.net.edge_between(u, v).is_some()
    }

    /// Undirected projection. Weights are dropped, labels are kept.
    fn to_undirected(&self) -> Network {
        Network {
            net: self.net.to_undirected(),
            weights: None,
            labels: self.labels.clone(),
        }
    }

    // Structure

    fn is_dag(&self) -> bool {
        self.net.is_dag()
    }

    /// Nodes in topological order, or `None` if there is a cycle.
    fn topological_sort<'py>(&self, py: Python<'py>) -> Option<Ids<'py>> {
        self.net.topological_sort().map(|order| array(py, order))
    }

    fn strongly_connected_components(&self, py: Python<'_>) -> Vec<Vec<u32>> {
        py.detach(|| self.net.strongly_connected_components())
    }

    fn weakly_connected_components(&self, py: Python<'_>) -> Vec<Vec<u32>> {
        py.detach(|| self.net.weakly_connected_components())
    }

    // Centralities

    fn in_degree<'py>(&self, py: Python<'py>) -> Ids<'py> {
        array(py, self.net.in_degrees())
    }

    fn out_degree<'py>(&self, py: Python<'py>) -> Ids<'py> {
        array(py, self.net.out_degrees())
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
        let scores = if weighted {
            let net = self.with_weights()?;
            py.detach(|| net.directed_pagerank_by(|&w| w, alpha, tol, max_iter))
        } else {
            py.detach(|| self.net.directed_pagerank(alpha, tol, max_iter))
        };
        score_array(py, scores)
    }

    /// HITS hub and authority scores.
    #[pyo3(signature = (max_iter=1000, tol=1e-8))]
    fn hits<'py>(
        &self,
        py: Python<'py>,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<(Floats<'py>, Floats<'py>)> {
        let scores = py
            .detach(|| self.net.hits(tol, max_iter))
            .map_err(score_error)?;
        Ok((array(py, scores.hubs), array(py, scores.authorities)))
    }

    /// Katz centrality over incoming arcs.
    #[pyo3(signature = (alpha=0.1, beta=1.0, max_iter=1000, tol=1e-6))]
    fn katz<'py>(
        &self,
        py: Python<'py>,
        alpha: f64,
        beta: f64,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<Floats<'py>> {
        let scores = py.detach(|| self.net.directed_katz(alpha, beta, tol, max_iter));
        score_array(py, scores)
    }

    /// Normalized shortest-path betweenness.
    fn betweenness<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        score_array(py, py.detach(|| self.net.directed_betweenness_hops()))
    }

    /// Closeness over incoming paths, or outgoing paths if `outward` is set.
    #[pyo3(signature = (outward=false))]
    fn closeness<'py>(&self, py: Python<'py>, outward: bool) -> Floats<'py> {
        let scores = py.detach(|| {
            if outward {
                self.net.directed_closeness_outward()
            } else {
                self.net.directed_closeness()
            }
        });
        array(py, scores)
    }

    /// Trophic level of each node. Every node must be reachable from a source node.
    fn trophic_levels<'py>(&self, py: Python<'py>) -> PyResult<Floats<'py>> {
        let levels = py.detach(|| self.net.trophic_levels());
        score_array(py, levels.map_err(CentralityError::from))
    }

    /// Trophic incoherence (Johnson et al. 2014). Zero for perfectly layered networks.
    fn trophic_incoherence(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| self.net.trophic_incoherence_parameter(false))
            .map_err(|error| score_error(error.into()))
    }
}
