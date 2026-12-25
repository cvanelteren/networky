//! Hypergraphs.

use crate::convert::{
    Floats, Ids, array, check_labels, check_length, check_node, integers, value_error,
};
use crate::network::{Network, Partition};
use networky_hyper::{
    self as nh, CliqueWeightMode, HyperCommunityOptions, HyperError, HyperGenerator,
    HyperModularityMode, HyperPageRankOptions, NonlinearOptions, NonlinearRegime,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError};
use pyo3::prelude::*;

/// Hypergraph: nodes joined by hyperedges of any size.
#[pyclass(frozen, module = "networky")]
pub struct Hypergraph {
    hg: nh::Hypergraph,
    labels: Option<Vec<String>>,
    edge_labels: Option<Vec<String>>,
}

impl From<nh::Hypergraph> for Hypergraph {
    fn from(hg: nh::Hypergraph) -> Self {
        Self {
            hg,
            labels: None,
            edge_labels: None,
        }
    }
}

fn hyper_error(error: HyperError) -> PyErr {
    match error {
        HyperError::NonConvergent => PyRuntimeError::new_err(error.to_string()),
        other => value_error(other),
    }
}

fn scores<'py>(py: Python<'py>, values: Result<Vec<f64>, HyperError>) -> PyResult<Floats<'py>> {
    Ok(array(py, values.map_err(hyper_error)?))
}

fn check_overlap(s: usize) -> PyResult<()> {
    if s == 0 {
        return Err(value_error("s must be at least 1"));
    }
    Ok(())
}

fn objective(name: &str) -> PyResult<HyperModularityMode> {
    match name {
        "strict" => Ok(HyperModularityMode::Strict),
        "linear" => Ok(HyperModularityMode::Linear),
        "majority" => Ok(HyperModularityMode::Majority),
        other => Err(value_error(format!(
            "unknown objective {other:?}, expected strict, linear or majority"
        ))),
    }
}

#[pymethods]
impl Hypergraph {
    #[new]
    #[pyo3(signature = (node_count, hyperedges, labels=None, edge_labels=None))]
    fn new(
        node_count: u32,
        hyperedges: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        edge_labels: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let members = hyperedges
            .try_iter()?
            .map(|edge| integers(&edge?, "hyperedge"))
            .collect::<PyResult<Vec<_>>>()?;
        check_labels(labels.as_ref(), node_count as usize)?;
        check_labels(edge_labels.as_ref(), members.len())?;
        let hg = nh::Hypergraph::from_hyperedges(node_count, members).map_err(hyper_error)?;
        Ok(Self {
            hg,
            labels,
            edge_labels,
        })
    }

    /// Hypergraph whose hyperedges are the triangles of a network.
    #[staticmethod]
    fn from_triangles(py: Python<'_>, network: &Network) -> Self {
        Self {
            hg: py.detach(|| nh::Hypergraph::from_triangles(&network.net)),
            labels: network.labels.clone(),
            edge_labels: None,
        }
    }

    #[getter]
    fn node_count(&self) -> usize {
        self.hg.node_count()
    }

    #[getter]
    fn edge_count(&self) -> usize {
        self.hg.edge_count()
    }

    /// Members of every hyperedge, ascending.
    #[getter]
    fn hyperedges(&self) -> Vec<Vec<u32>> {
        self.hg.edge_rows().map(<[u32]>::to_vec).collect()
    }

    #[getter]
    fn labels(&self) -> Option<Vec<String>> {
        self.labels.clone()
    }

    #[getter]
    fn edge_labels(&self) -> Option<Vec<String>> {
        self.edge_labels.clone()
    }

    fn __len__(&self) -> usize {
        self.hg.node_count()
    }

    fn __repr__(&self) -> String {
        format!(
            "Hypergraph(node_count={}, edge_count={})",
            self.hg.node_count(),
            self.hg.edge_count()
        )
    }

    /// Hyperedges that contain one node.
    fn incident_edges<'py>(&self, py: Python<'py>, node: u32) -> PyResult<Ids<'py>> {
        check_node(node, self.hg.node_count())?;
        Ok(array(py, self.hg.incident_edges(node).to_vec()))
    }

    /// Hyperedges that share at least `s` nodes with one hyperedge.
    #[pyo3(signature = (edge, s=1))]
    fn s_neighbors<'py>(&self, py: Python<'py>, edge: u32, s: usize) -> PyResult<Ids<'py>> {
        check_overlap(s)?;
        if edge as usize >= self.hg.edge_count() {
            return Err(PyIndexError::new_err(format!("unknown hyperedge {edge}")));
        }
        Ok(array(py, self.hg.s_neighbors_edge(edge, s)))
    }

    /// Number of hyperedges at each node.
    fn degree<'py>(&self, py: Python<'py>) -> Ids<'py> {
        array(
            py,
            self.hg.node_rows().map(|row| row.len() as u32).collect(),
        )
    }

    /// Number of nodes in each hyperedge.
    fn edge_sizes<'py>(&self, py: Python<'py>) -> Ids<'py> {
        array(
            py,
            self.hg.edge_rows().map(|row| row.len() as u32).collect(),
        )
    }

    // Projections

    /// Swap the roles of nodes and hyperedges.
    fn dual(&self) -> Self {
        Self {
            hg: self.hg.dual(),
            labels: self.edge_labels.clone(),
            edge_labels: self.labels.clone(),
        }
    }

    /// Network that links nodes sharing a hyperedge, weighted by the number shared.
    fn clique_expansion(&self, py: Python<'_>) -> PyResult<Network> {
        let expansion = py.detach(|| self.hg.weighted_clique_expansion(CliqueWeightMode::Count));
        let weights = expansion.edges().to_vec();
        Self::project(
            expansion.endpoints(),
            self.hg.node_count(),
            weights,
            self.labels.clone(),
        )
    }

    /// Network that links hyperedges sharing at least `s` nodes, weighted by the overlap.
    #[pyo3(signature = (s=1))]
    fn line_graph(&self, py: Python<'_>, s: usize) -> PyResult<Network> {
        check_overlap(s)?;
        let line = py.detach(|| self.hg.s_line_graph(s));
        let weights = line.edges().iter().map(|&overlap| overlap as f64).collect();
        Self::project(
            line.endpoints(),
            self.hg.edge_count(),
            weights,
            self.edge_labels.clone(),
        )
    }

    /// Bipartite network of memberships. Hyperedge `e` becomes node `node_count + e`.
    fn incidence_graph(&self, py: Python<'_>) -> PyResult<Network> {
        let incidence = py.detach(|| self.hg.bipartite_incidence_graph());
        let nodes = incidence.node_count() as u32;
        let edges = incidence.endpoints().iter().copied();
        networky::Network::from_edges(nodes, edges)
            .map(Network::from)
            .map_err(value_error)
    }

    // Walks through overlapping hyperedges

    /// Groups of hyperedges connected by overlaps of at least `s` nodes.
    #[pyo3(signature = (s=1))]
    fn s_components(&self, py: Python<'_>, s: usize) -> PyResult<Vec<Vec<u32>>> {
        check_overlap(s)?;
        Ok(py.detach(|| nh::edge_s_connected_components(&self.hg, s)))
    }

    /// Betweenness of nodes, linked when they share at least `s` hyperedges.
    #[pyo3(signature = (s=1))]
    fn node_betweenness<'py>(&self, py: Python<'py>, s: usize) -> PyResult<Floats<'py>> {
        check_overlap(s)?;
        Ok(array(py, py.detach(|| nh::node_s_betweenness(&self.hg, s))))
    }

    /// Betweenness of hyperedges, linked when they share at least `s` nodes.
    #[pyo3(signature = (s=1))]
    fn edge_betweenness<'py>(&self, py: Python<'py>, s: usize) -> PyResult<Floats<'py>> {
        check_overlap(s)?;
        Ok(array(py, py.detach(|| nh::edge_s_betweenness(&self.hg, s))))
    }

    /// Closeness of nodes, linked when they share at least `s` hyperedges.
    #[pyo3(signature = (s=1))]
    fn node_closeness<'py>(&self, py: Python<'py>, s: usize) -> PyResult<Floats<'py>> {
        check_overlap(s)?;
        Ok(array(py, py.detach(|| nh::node_s_closeness(&self.hg, s))))
    }

    /// Closeness of hyperedges, linked when they share at least `s` nodes.
    #[pyo3(signature = (s=1))]
    fn edge_closeness<'py>(&self, py: Python<'py>, s: usize) -> PyResult<Floats<'py>> {
        check_overlap(s)?;
        Ok(array(py, py.detach(|| nh::edge_s_closeness(&self.hg, s))))
    }

    // Spectral centralities

    /// Random-walk PageRank with damping `alpha`.
    #[pyo3(signature = (alpha=0.85))]
    fn pagerank<'py>(&self, py: Python<'py>, alpha: f64) -> PyResult<Floats<'py>> {
        let options = HyperPageRankOptions {
            alpha,
            ..Default::default()
        };
        scores(py, py.detach(|| nh::hyper_pagerank_with(&self.hg, options)))
    }

    /// Eigenvector centrality (Benson 2019). `kind` is `"clique"`, `"z"` or `"h"`. The
    /// last one needs hyperedges of equal size.
    #[pyo3(signature = (kind="clique"))]
    fn eigenvector<'py>(&self, py: Python<'py>, kind: &str) -> PyResult<Floats<'py>> {
        let solve = match kind {
            "clique" => nh::cec_centrality,
            "z" => nh::zec_centrality,
            "h" => nh::hec_centrality,
            other => {
                return Err(value_error(format!(
                    "unknown kind {other:?}, expected clique, z or h"
                )));
            }
        };
        scores(py, py.detach(|| solve(&self.hg)).map(|found| found.scores))
    }

    /// Coupled node and hyperedge centrality (Tudisco and Higham 2021), log-exp regime.
    #[pyo3(signature = (alpha=0.5))]
    fn nonlinear_centrality<'py>(
        &self,
        py: Python<'py>,
        alpha: f64,
    ) -> PyResult<(Floats<'py>, Floats<'py>)> {
        let regime = NonlinearRegime::LogExp { alpha };
        let found = py
            .detach(|| nh::nonlinear_centrality(&self.hg, regime, NonlinearOptions::default()))
            .map_err(hyper_error)?;
        Ok((array(py, found.node_scores), array(py, found.edge_scores)))
    }

    // Communities and curvature

    /// Communities that maximize hypergraph modularity (Kaminski et al. 2019).
    ///
    /// `"strict"` counts hyperedges that lie inside one community. `"majority"` counts
    /// those with more than half their nodes in one. `"linear"` weighs them by that share.
    #[pyo3(signature = (objective="linear", seed=0, max_iterations=20))]
    fn communities(
        &self,
        py: Python<'_>,
        objective: &str,
        seed: u64,
        max_iterations: usize,
    ) -> PyResult<Partition> {
        let options = HyperCommunityOptions {
            mode: self::objective(objective)?,
            max_iterations,
            seed,
        };
        let found = py.detach(|| nh::hyper_communities(&self.hg, options));
        let membership = found.membership.into_iter().map(|c| c as u32).collect();
        Ok(Partition::new(
            membership,
            found.community_count,
            found.modularity,
            found.iterations,
        ))
    }

    /// Hypergraph modularity of a partition. See `communities` for `objective`.
    #[pyo3(signature = (membership, objective="linear"))]
    fn modularity(&self, membership: &Bound<'_, PyAny>, objective: &str) -> PyResult<f64> {
        let mode = self::objective(objective)?;
        let membership = integers(membership, "membership")?;
        check_length(membership.len(), self.hg.node_count(), "membership")?;
        // Tables are allocated up to the largest community number.
        if membership
            .iter()
            .any(|&c| c as usize >= self.hg.node_count())
        {
            return Err(value_error("membership must be below node_count"));
        }
        let membership: Vec<usize> = membership.into_iter().map(|c| c as usize).collect();
        Ok(nh::hyper_modularity(&self.hg, &membership, mode))
    }

    /// Forman curvature of each hyperedge.
    fn forman_curvature<'py>(&self, py: Python<'py>) -> Floats<'py> {
        array(py, py.detach(|| nh::hyper_forman_curvature(&self.hg)))
    }
}

impl Hypergraph {
    fn project(
        edges: &[(u32, u32)],
        nodes: usize,
        weights: Vec<f64>,
        labels: Option<Vec<String>>,
    ) -> PyResult<Network> {
        let net = networky::Network::from_edges(nodes as u32, edges.iter().copied());
        Ok(Network {
            net: net.map_err(value_error)?,
            weights: Some(weights),
            labels,
        })
    }
}

fn generate(py: Python<'_>, model: HyperGenerator, seed: u64) -> PyResult<Hypergraph> {
    py.detach(|| nh::generate_hypergraph(model, seed))
        .map(Hypergraph::from)
        .map_err(hyper_error)
}

/// Attendance of 18 women at 14 social events (Davis et al. 1941).
#[pyfunction]
pub fn davis_southern_women() -> PyResult<Hypergraph> {
    let women = nh::datasets::davis_southern_women();
    let rows = women.edge_rows().map(<[u32]>::to_vec);
    let owned = |names: &[&str]| Some(names.iter().map(ToString::to_string).collect());
    Ok(Hypergraph {
        hg: nh::Hypergraph::from_hyperedges(women.node_count() as u32, rows)
            .map_err(hyper_error)?,
        labels: owned(women.nodes()),
        edge_labels: owned(women.edges()),
    })
}

/// Distinct random hyperedges, all of size `edge_size`.
#[pyfunction]
#[pyo3(signature = (node_count, edge_count, edge_size, *, seed=0))]
pub fn random_uniform_hypergraph(
    py: Python<'_>,
    node_count: u32,
    edge_count: usize,
    edge_size: usize,
    seed: u64,
) -> PyResult<Hypergraph> {
    let model = HyperGenerator::ErdosRenyiUniform {
        n: node_count,
        m: edge_count,
        k: edge_size,
    };
    generate(py, model, seed)
}

/// Equal blocks with `edges_in` hyperedges inside each and `edges_out` spanning blocks.
#[pyfunction]
#[pyo3(signature = (blocks, block_size, edge_size, edges_in, edges_out, *, seed=0))]
pub fn planted_hypergraph(
    py: Python<'_>,
    blocks: usize,
    block_size: usize,
    edge_size: usize,
    edges_in: usize,
    edges_out: usize,
    seed: u64,
) -> PyResult<Hypergraph> {
    let model = HyperGenerator::PlantedPartition {
        blocks,
        block_size,
        edge_size,
        m_in: edges_in,
        m_out: edges_out,
    };
    generate(py, model, seed)
}

/// Random edges with probability `p_edge`, and filled triangles with probability
/// `p_triangle`.
#[pyfunction]
#[pyo3(signature = (node_count, p_edge, p_triangle, *, seed=0))]
pub fn random_simplicial_complex(
    py: Python<'_>,
    node_count: u32,
    p_edge: f64,
    p_triangle: f64,
    seed: u64,
) -> PyResult<Hypergraph> {
    let model = HyperGenerator::RandomSimplicial {
        n: node_count,
        p_edge,
        p_tri: p_triangle,
    };
    generate(py, model, seed)
}
