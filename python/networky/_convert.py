"""Conversion to and from NetworkX. NetworkX is imported only when needed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._networky import DiNetwork, Network

if TYPE_CHECKING:
    import networkx as nx


def from_networkx(graph: nx.Graph[Any], weight: str | None = None) -> Network | DiNetwork:
    """Convert a NetworkX graph.

    Nodes are numbered in iteration order. Their names become labels, unless they already
    are ``0, 1, 2, ...``. ``weight`` names the edge attribute to read as edge weight.
    Edges without it count as 1. Self-loops and parallel edges raise ``ValueError``.
    """
    nodes = list(graph)
    index = {node: i for i, node in enumerate(nodes)}
    edges = [(index[u], index[v]) for u, v in graph.edges()]
    weights = None
    if weight is not None:
        weights = [w for _, _, w in graph.edges(data=weight, default=1.0)]
    labels = None
    if nodes != list(range(len(nodes))):
        labels = [str(node) for node in nodes]
    kind = DiNetwork if graph.is_directed() else Network
    return kind(len(nodes), edges, weights=weights, labels=labels)


def to_networkx(network: Network | DiNetwork) -> nx.Graph[Any]:
    """Convert to a NetworkX graph.

    Labels, if present, become the node names. Weights are stored under ``"weight"``.
    """
    import networkx as nx

    graph = nx.DiGraph() if isinstance(network, DiNetwork) else nx.Graph()
    names = network.labels or range(network.node_count)
    graph.add_nodes_from(names)
    edges = [(names[u], names[v]) for u, v in network.edges.tolist()]
    if network.weights is None:
        graph.add_edges_from(edges)
    else:
        weights = network.weights.tolist()
        graph.add_weighted_edges_from((u, v, w) for (u, v), w in zip(edges, weights))
    return graph
