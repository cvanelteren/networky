//! Graph files.

use crate::convert::value_error;
use crate::directed::DiNetwork;
use crate::network::Network;
use networky as core;
use networky_io::{EdgeRecord, Format, GraphData, ImportOptions, IoError};
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(IntoPyObject)]
pub enum AnyNetwork {
    Undirected(Network),
    Directed(DiNetwork),
}

#[derive(FromPyObject)]
pub enum AnyNetworkRef<'py> {
    Undirected(Bound<'py, Network>),
    Directed(Bound<'py, DiNetwork>),
}

fn io_error(error: IoError) -> PyErr {
    match error {
        // Keeps the errno, so Python raises FileNotFoundError and friends.
        IoError::Io(error) => PyErr::from(error),
        other => value_error(other),
    }
}

fn parse_format(name: &str) -> PyResult<Format> {
    Ok(match name {
        "edgelist" => Format::EdgeList,
        "csv" => Format::Csv,
        "tsv" => Format::Tsv,
        "adjlist" => Format::AdjList,
        "graphml" => Format::GraphMl,
        "gexf" => Format::Gexf,
        "gml" => Format::Gml,
        "pajek" => Format::Pajek,
        "dot" => Format::Dot,
        "json" => Format::JsonNodeLink,
        "mtx" => Format::MatrixMarket,
        other => return Err(value_error(format!("unknown format {other:?}"))),
    })
}

fn file_format(path: &PathBuf, format: Option<&str>) -> PyResult<Format> {
    match format {
        Some(name) => parse_format(name),
        None => Format::from_path(path).map_err(io_error),
    }
}

/// Weights become optional: a file without any weight gives an unweighted network, and
/// edges that lack one in a weighted file count as 1.
fn collect_weights(edges: &[EdgeRecord]) -> Option<Vec<f64>> {
    let weights: Vec<_> = edges.iter().map(EdgeRecord::effective_weight).collect();
    weights
        .iter()
        .any(Option::is_some)
        .then(|| weights.into_iter().map(|w| w.unwrap_or(1.0)).collect())
}

/// Names that merely repeat the node IDs carry no information.
fn collect_labels(ids: Vec<String>) -> Option<Vec<String>> {
    let trivial = ids
        .iter()
        .enumerate()
        .all(|(id, name)| *name == id.to_string());
    (!trivial).then_some(ids)
}

fn import(data: &GraphData, options: ImportOptions) -> Result<AnyNetwork, IoError> {
    if data.directed {
        let (net, ids) = data.to_directed_network_with_options(options)?;
        let edges = net.endpoints().iter().copied();
        Ok(AnyNetwork::Directed(DiNetwork {
            net: core::DiNetwork::from_edges(net.node_count() as u32, edges)?,
            weights: collect_weights(net.edges()),
            labels: collect_labels(ids),
        }))
    } else {
        let (net, ids) = data.to_network_with_options(options)?;
        let edges = net.endpoints().iter().copied();
        Ok(AnyNetwork::Undirected(Network {
            net: core::Network::from_edges(net.node_count() as u32, edges)?,
            weights: collect_weights(net.edges()),
            labels: collect_labels(ids),
        }))
    }
}

fn label(
    labels: Option<&Vec<String>>,
    id: u32,
) -> (String, BTreeMap<String, networky_io::AttrValue>) {
    let name = labels.map_or_else(|| id.to_string(), |labels| labels[id as usize].clone());
    (name, BTreeMap::new())
}

fn export(network: &AnyNetworkRef<'_>) -> GraphData {
    match network {
        AnyNetworkRef::Undirected(network) => {
            let network = network.get();
            let mut weights = network.weights.iter().flatten();
            GraphData::from_network(
                &network.net,
                |id, ()| label(network.labels.as_ref(), id),
                |_, _, ()| (weights.next().copied(), BTreeMap::new()),
            )
        }
        AnyNetworkRef::Directed(network) => {
            let network = network.get();
            let mut weights = network.weights.iter().flatten();
            GraphData::from_directed_network(
                &network.net,
                |id, ()| label(network.labels.as_ref(), id),
                |_, _, ()| (weights.next().copied(), BTreeMap::new()),
            )
        }
    }
}

fn import_options(drop_self_loops: bool, deduplicate: bool) -> ImportOptions {
    ImportOptions {
        allow_drop_self_loops: drop_self_loops,
        deduplicate_edges: deduplicate,
    }
}

/// Read a network file. The format follows from the extension unless given.
///
/// Directed files give a `DiNetwork`, others a `Network`. Weights and node names are
/// kept. Other attributes are not. Self-loops and duplicate edges raise `ValueError`
/// unless the matching option is set.
#[pyfunction]
#[pyo3(signature = (path, format=None, *, drop_self_loops=false, deduplicate=false))]
pub fn read(
    py: Python<'_>,
    path: PathBuf,
    format: Option<&str>,
    drop_self_loops: bool,
    deduplicate: bool,
) -> PyResult<AnyNetwork> {
    let format = file_format(&path, format)?;
    py.detach(|| {
        let file = std::fs::File::open(&path)?;
        let data = networky_io::read_reader(format, file)?;
        import(&data, import_options(drop_self_loops, deduplicate))
    })
    .map_err(io_error)
}

/// Read a network from text. See `read`.
#[pyfunction]
#[pyo3(signature = (text, format, *, drop_self_loops=false, deduplicate=false))]
pub fn read_str(
    py: Python<'_>,
    text: &str,
    format: &str,
    drop_self_loops: bool,
    deduplicate: bool,
) -> PyResult<AnyNetwork> {
    let format = parse_format(format)?;
    py.detach(|| {
        let data = networky_io::read_str(format, text)?;
        import(&data, import_options(drop_self_loops, deduplicate))
    })
    .map_err(io_error)
}

/// Write a network file. The format follows from the extension unless given.
#[pyfunction]
#[pyo3(signature = (network, path, format=None))]
pub fn write(
    py: Python<'_>,
    network: AnyNetworkRef<'_>,
    path: PathBuf,
    format: Option<&str>,
) -> PyResult<()> {
    let format = file_format(&path, format)?;
    let data = export(&network);
    py.detach(|| {
        // Serialize first, so a failure leaves an existing file untouched.
        let text = networky_io::write_string(format, &data).map_err(io_error)?;
        std::fs::write(&path, text).map_err(PyErr::from)
    })
}

/// Serialize a network to text.
#[pyfunction]
pub fn write_str(py: Python<'_>, network: AnyNetworkRef<'_>, format: &str) -> PyResult<String> {
    let format = parse_format(format)?;
    let data = export(&network);
    py.detach(|| networky_io::write_string(format, &data))
        .map_err(io_error)
}
