"""Reading and writing network files."""

import networkx as nx
import numpy as np
import pytest

import networky as ny

# An adjacency list has no place for weights.
WEIGHTED = [name for name in ny.io.FORMATS if name != "adjlist"]


def same(first, second):
    return nx.utils.graphs_equal(ny.to_networkx(first), ny.to_networkx(second))


@pytest.mark.parametrize("name", WEIGHTED)
@pytest.mark.parametrize("kind", [ny.Network, ny.DiNetwork])
def test_weighted_round_trip(name, kind, tmp_path):
    network = kind(4, [(0, 1), (1, 2), (0, 3)], weights=[0.5, 2.0, 3.25])
    text = ny.io.write_str(network, name)
    for extension in ny.io.FORMATS[name]:
        path = tmp_path / f"graph{extension}"
        ny.write(network, path)
        assert path.read_text() == text
    found = ny.read(path)
    # Plain edge tables do not record direction.
    if name in {"edgelist", "csv", "tsv"}:
        found = kind(4, found.edges, found.weights, found.labels)
    assert type(found) is kind
    names = found.labels or ["0", "1", "2", "3"]
    edges = {
        (names[u], names[v]): w for (u, v), w in zip(found.edges.tolist(), found.weights)
    }
    if kind is ny.Network:
        edges = {tuple(sorted(edge)): w for edge, w in edges.items()}
    assert edges == {("0", "1"): 0.5, ("1", "2"): 2.0, ("0", "3"): 3.25}


@pytest.mark.parametrize("name", ["graphml", "gexf", "gml", "pajek", "dot", "json"])
def test_labels_survive(name):
    families = ny.florentine_families()
    assert same(ny.io.read_str(ny.io.write_str(families, name), name), families)


def test_files_exchange_with_networkx(tmp_path):
    families = ny.florentine_families()
    graph = ny.to_networkx(families)
    path = tmp_path / "ours.graphml"
    ny.write(families, path)
    assert nx.utils.graphs_equal(
        nx.Graph(nx.read_graphml(path).edges), nx.Graph(graph.edges)
    )
    path = tmp_path / "theirs.gml"
    nx.write_gml(graph, path)
    assert same(ny.read(path), families)


def test_import_rules_and_errors(tmp_path):
    text = "a b\nb a\nc c\nb c\n"
    with pytest.raises(ValueError, match="duplicate"):
        ny.io.read_str(text, "edgelist", drop_self_loops=True)
    with pytest.raises(ValueError, match="self-link"):
        ny.io.read_str(text, "edgelist", deduplicate=True)
    network = ny.io.read_str(text, "edgelist", drop_self_loops=True, deduplicate=True)
    assert network.labels == ["a", "b", "c"]
    assert network.edges.tolist() == [[0, 1], [1, 2]]
    assert network.weights is None
    with pytest.raises(FileNotFoundError):
        ny.read(tmp_path / "missing.gml")
    with pytest.raises(ValueError, match="unsupported graph format"):
        ny.read(tmp_path / "graph.unknown")
    with pytest.raises(ValueError, match="unknown format"):
        ny.io.write_str(network, "other")
    with pytest.raises(ValueError, match="parse error"):
        ny.io.read_str("<graphml><graph>", "graphml")


def test_partial_weights_default_to_one():
    network = ny.io.read_str("0 1 2.5\n1 2\n", "edgelist")
    np.testing.assert_array_equal(network.weights, [2.5, 1.0])
