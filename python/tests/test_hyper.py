"""Hypergraphs."""

import networkx as nx
import numpy as np
import pytest

import networky as ny
from networky import hyper


@pytest.fixture
def women():
    return hyper.davis_southern_women()


def test_dataset_matches_networkx(women):
    graph = nx.davis_southern_women_graph()
    assert women.labels == graph.graph["top"]
    assert women.edge_labels == graph.graph["bottom"]
    for event, members in zip(women.edge_labels, women.hyperedges):
        assert {women.labels[u] for u in members} == set(graph[event])


def test_projections_match_the_incidence_matrix(women):
    incidence = np.zeros((18, 14), int)
    for event, members in enumerate(women.hyperedges):
        incidence[members, event] = 1
    np.testing.assert_array_equal(women.degree(), incidence.sum(axis=1))
    np.testing.assert_array_equal(women.edge_sizes(), incidence.sum(axis=0))

    shared = np.triu(incidence @ incidence.T, 1)
    clique = women.clique_expansion()
    np.testing.assert_array_equal(clique.edges, np.argwhere(shared))
    np.testing.assert_array_equal(clique.weights, shared[shared > 0])
    overlap = np.triu(incidence.T @ incidence, 1)
    for s in (1, 3):
        line = women.line_graph(s)
        np.testing.assert_array_equal(line.edges, np.argwhere(overlap >= s))
        np.testing.assert_array_equal(line.weights, overlap[overlap >= s])
    assert women.incidence_graph().edge_count == incidence.sum()
    dual = women.dual()
    assert (dual.node_count, dual.edge_count) == (14, 18)
    assert dual.dual().hyperedges == women.hyperedges
    assert dual.labels == women.edge_labels


@pytest.mark.parametrize("s", [1, 2, 4])
def test_walk_scores_match_line_graphs(women, s):
    line = nx.Graph()
    line.add_nodes_from(e for e, size in enumerate(women.edge_sizes()) if size >= s)
    line.add_edges_from(women.line_graph(s).edges.tolist())
    betweenness = nx.betweenness_centrality(line)
    expected = [betweenness.get(e, 0.0) for e in range(14)]
    np.testing.assert_allclose(women.edge_betweenness(s), expected, atol=1e-12)
    components = sorted(sorted(c) for c in nx.connected_components(line))
    assert women.s_components(s) == components


def test_centralities_and_curvature(women):
    ranks = women.pagerank()
    assert ranks.sum() == pytest.approx(1) and (ranks > 0).all()
    nodes, edges = women.nonlinear_centrality()
    assert (nodes.shape, edges.shape) == ((18,), (14,))
    assert women.forman_curvature().shape == (14,)
    assert women.node_closeness().shape == (18,)
    assert women.edge_closeness(2).shape == (14,)
    assert women.node_betweenness(2).shape == (18,)
    with pytest.raises(ValueError, match="uniform"):
        women.eigenvector("h")
    # On ordinary graphs the clique measure is the usual eigenvector centrality.
    karate = ny.karate_club()
    pairs = ny.Hypergraph(34, karate.edges)
    expected = karate.eigenvector(max_iter=20_000, tol=1e-12)
    found = pairs.eigenvector("clique")
    np.testing.assert_allclose(found / np.linalg.norm(found), expected, atol=1e-8)


def test_communities_recover_planted_groups():
    planted = hyper.planted_hypergraph(3, 8, 3, 16, 4, seed=42)
    blocks = np.repeat([0, 1, 2], 8)
    found = planted.communities("strict")
    np.testing.assert_array_equal(found.membership, blocks)
    assert planted.modularity(blocks, "strict") == pytest.approx(found.quality)


def test_generators_and_triangles():
    uniform = hyper.random_uniform_hypergraph(20, 15, 4, seed=1)
    assert set(uniform.edge_sizes()) == {4}
    assert uniform.edge_count == 15
    assert uniform.eigenvector("h").shape == (20,)
    simplicial = hyper.random_simplicial_complex(20, 0.4, 0.5, seed=1)
    assert set(simplicial.edge_sizes()) <= {2, 3}
    triangles = ny.Hypergraph.from_triangles(ny.karate_club())
    assert triangles.edge_count == 45
    np.testing.assert_array_equal(triangles.degree(), ny.karate_club().triangles())


def test_invalid_hypergraphs_raise():
    graph = ny.Hypergraph(4, [[2, 0, 1], (1, 3)])
    assert graph.hyperedges == [[0, 1, 2], [1, 3]]
    assert graph.incident_edges(1).tolist() == [0, 1]
    assert graph.s_neighbors(0).tolist() == [1]
    with pytest.raises(ValueError, match="empty"):
        ny.Hypergraph(4, [[]])
    with pytest.raises(ValueError, match="unknown node"):
        ny.Hypergraph(2, [[0, 2]])
    with pytest.raises(ValueError, match="at least 1"):
        graph.line_graph(0)
    with pytest.raises(IndexError):
        graph.incident_edges(4)
    with pytest.raises(IndexError):
        graph.s_neighbors(2)
    with pytest.raises(ValueError, match="objective"):
        graph.communities("other")
