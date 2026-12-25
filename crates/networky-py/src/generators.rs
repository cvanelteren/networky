//! Canonical datasets and random network models.

use crate::convert::{Ids, array, value_error};
use crate::directed::DiNetwork;
use crate::network::Network;
use networky::{self as core, DiGenerator, Generator, datasets, directed::generate_directed};
use pyo3::prelude::*;

fn build(result: Result<core::Network, core::NetworkError>) -> PyResult<Network> {
    result.map(Network::from).map_err(value_error)
}

fn build_directed(py: Python<'_>, model: DiGenerator, seed: u64) -> PyResult<DiNetwork> {
    let net = py.detach(|| generate_directed(model, seed));
    net.map(DiNetwork::from).map_err(value_error)
}

/// Zachary's karate club: 34 members and 78 ties.
#[pyfunction]
pub fn karate_club() -> Network {
    datasets::karate_club().into()
}

/// Faction of each karate club member after the split, 0 or 1.
#[pyfunction]
pub fn karate_club_factions(py: Python<'_>) -> Ids<'_> {
    array(py, datasets::karate_club_factions())
}

/// Marriage ties among 15 Renaissance Florentine families, labelled by name.
#[pyfunction]
pub fn florentine_families() -> PyResult<Network> {
    let families = datasets::florentine_families();
    let edges = families.endpoints().iter().copied();
    let net = core::Network::from_edges(families.node_count() as u32, edges);
    Ok(Network {
        net: net.map_err(value_error)?,
        weights: None,
        labels: Some(families.nodes().iter().map(ToString::to_string).collect()),
    })
}

/// Erdos-Renyi network: each pair is linked with probability `p`.
#[pyfunction]
#[pyo3(signature = (node_count, p, *, seed=0))]
pub fn erdos_renyi(py: Python<'_>, node_count: u32, p: f64, seed: u32) -> PyResult<Network> {
    build(py.detach(|| core::erdos_renyi(node_count, p, seed)))
}

/// Watts-Strogatz small world: a ring where each node has `degree` neighbours and each
/// edge is rewired with probability `p`.
#[pyfunction]
#[pyo3(signature = (node_count, degree, p, *, seed=0))]
pub fn watts_strogatz(
    py: Python<'_>,
    node_count: u32,
    degree: u32,
    p: f64,
    seed: u32,
) -> PyResult<Network> {
    build(py.detach(|| core::watts_strogatz(node_count, degree, p, seed)))
}

/// Barabasi-Albert preferential attachment with `links` edges per new node.
#[pyfunction]
#[pyo3(signature = (node_count, links, *, seed=0))]
pub fn barabasi_albert(
    py: Python<'_>,
    node_count: u32,
    links: u32,
    seed: u32,
) -> PyResult<Network> {
    build(py.detach(|| core::barabasi_albert(node_count, links, seed)))
}

/// Planted blocks with link probability `p_in` inside and `p_out` between them.
/// Returns the network and the block of each node.
#[pyfunction]
#[pyo3(signature = (sizes, p_in, p_out, *, seed=0))]
pub fn stochastic_block_model(
    py: Python<'_>,
    sizes: Vec<u32>,
    p_in: f64,
    p_out: f64,
    seed: u32,
) -> PyResult<(Network, Ids<'_>)> {
    let (net, blocks) = py
        .detach(|| core::stochastic_block_model(&sizes, p_in, p_out, seed))
        .map_err(value_error)?;
    Ok((net.into(), array(py, blocks)))
}

/// Ring where each node links to its `degree` nearest neighbours. `degree` must be even.
#[pyfunction]
pub fn ring_lattice(py: Python<'_>, node_count: u32, degree: u32) -> PyResult<Network> {
    build(py.detach(|| core::generate(node_count, Generator::Ring { degree })))
}

/// Square grid with `ceil(sqrt(node_count))` columns.
#[pyfunction]
pub fn square_lattice(py: Python<'_>, node_count: u32) -> PyResult<Network> {
    build(py.detach(|| core::generate(node_count, Generator::Lattice)))
}

/// Binary tree in heap order, rooted at node 0.
#[pyfunction]
pub fn binary_tree(py: Python<'_>, node_count: u32) -> PyResult<Network> {
    build(py.detach(|| core::generate(node_count, Generator::BinaryTree)))
}

/// Star with node 0 at the centre.
#[pyfunction]
pub fn star_graph(py: Python<'_>, node_count: u32) -> PyResult<Network> {
    build(py.detach(|| core::generate(node_count, Generator::Hub)))
}

/// Every pair of nodes linked.
#[pyfunction]
pub fn complete_graph(py: Python<'_>, node_count: u32) -> PyResult<Network> {
    build(py.detach(|| core::generate(node_count, Generator::All)))
}

/// Directed acyclic network where each arc `u -> v` with `u < v` has probability `p`.
#[pyfunction]
#[pyo3(signature = (node_count, p, *, seed=0))]
pub fn random_dag(py: Python<'_>, node_count: u32, p: f64, seed: u64) -> PyResult<DiNetwork> {
    build_directed(py, DiGenerator::RandomDag { n: node_count, p }, seed)
}

/// Directed acyclic network with arcs between consecutive layers.
#[pyfunction]
#[pyo3(signature = (layers, p, *, seed=0))]
pub fn layered_dag(py: Python<'_>, layers: Vec<u32>, p: f64, seed: u64) -> PyResult<DiNetwork> {
    build_directed(py, DiGenerator::LayeredDag { layers, p }, seed)
}

/// Directed scale-free network (Bollobas et al. 2003). The three probabilities sum to one.
#[pyfunction]
#[pyo3(signature = (node_count, *, alpha=0.41, beta=0.54, gamma=0.05, seed=0))]
pub fn directed_scale_free(
    py: Python<'_>,
    node_count: u32,
    alpha: f64,
    beta: f64,
    gamma: f64,
    seed: u64,
) -> PyResult<DiNetwork> {
    let model = DiGenerator::DirectedScaleFree {
        n: node_count,
        alpha,
        beta,
        gamma,
    };
    build_directed(py, model, seed)
}
