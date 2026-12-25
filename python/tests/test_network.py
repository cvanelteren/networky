"""Networks, scores and communities, checked against NetworkX."""

import networkx as nx
import numpy as np
import pytest

import networky as ny


def vector(scores):
    return np.array([scores[node] for node in range(len(scores))], dtype=float)


GRAPHS = {
    "karate": ny.karate_club,
    "florentine": ny.florentine_families,
    "small_world": lambda: ny.watts_strogatz(60, 6, 0.2, seed=3),
    "scale_free": lambda: ny.barabasi_albert(60, 2, seed=3),
    "tree": lambda: ny.generators.binary_tree(31),
}


@pytest.fixture(params=GRAPHS)
def pair(request):
    network = GRAPHS[request.param]()
    graph = nx.Graph()
    graph.add_nodes_from(range(network.node_count))
    graph.add_edges_from(network.edges.tolist())
    return network, graph


# Reference results, computed by an independent implementation.
SCORES = {
    "degree": (lambda n: n.degree(), lambda g: dict(g.degree)),
    "degree_centrality": (lambda n: n.degree_centrality(), nx.degree_centrality),
    "closeness": (lambda n: n.closeness(), nx.closeness_centrality),
    "harmonic": (lambda n: n.harmonic(), nx.harmonic_centrality),
    "betweenness": (lambda n: n.betweenness(), nx.betweenness_centrality),
    "betweenness_raw": (
        lambda n: n.betweenness(normalized=False, endpoints=True),
        lambda g: nx.betweenness_centrality(g, normalized=False, endpoints=True),
    ),
    "load": (lambda n: n.load(), nx.load_centrality),
    "eigenvector": (
        lambda n: n.eigenvector(max_iter=20_000, tol=1e-12),
        lambda g: nx.eigenvector_centrality(g, max_iter=20_000, tol=1e-12),
    ),
    "pagerank": (
        lambda n: n.pagerank(tol=1e-12),
        lambda g: nx.pagerank(g, tol=1e-12, max_iter=1000),
    ),
    "katz": (
        lambda n: n.katz(alpha=0.03, tol=1e-12),
        lambda g: nx.katz_centrality(g, alpha=0.03, tol=1e-12),
    ),
    "subgraph": (lambda n: n.subgraph(), nx.subgraph_centrality),
    "current_flow_closeness": (
        lambda n: n.current_flow_closeness(),
        nx.current_flow_closeness_centrality,
    ),
    "current_flow_betweenness": (
        lambda n: n.current_flow_betweenness(),
        nx.current_flow_betweenness_centrality,
    ),
    "laplacian": (lambda n: n.laplacian(), nx.laplacian_centrality),
    "local_reaching": (
        lambda n: n.local_reaching(),
        lambda g: {v: nx.local_reaching_centrality(g, v) for v in g},
    ),
    "clustering": (lambda n: n.clustering(), nx.clustering),
    "triangles": (lambda n: n.triangles(), nx.triangles),
    "core_number": (lambda n: n.core_number(), nx.core_number),
    "onion_layers": (lambda n: n.onion_layers(), nx.onion_layers),
    "constraint": (lambda n: n.constraint(), nx.constraint),
    "effective_size": (lambda n: n.effective_size(), nx.effective_size),
}


@pytest.mark.parametrize("name", SCORES)
def test_node_scores_match_networkx(pair, name):
    network, graph = pair
    ours, theirs = SCORES[name]
    np.testing.assert_allclose(ours(network), vector(theirs(graph)), atol=1e-8, rtol=1e-8)


def test_whole_network_measures_match_networkx(pair):
    network, graph = pair
    assert network.density() == pytest.approx(nx.density(graph))
    assert network.average_clustering() == pytest.approx(nx.average_clustering(graph))
    assert network.transitivity() == pytest.approx(nx.transitivity(graph))
    assert network.diameter() == nx.diameter(graph)
    assert network.average_path_length() == pytest.approx(
        nx.average_shortest_path_length(graph)
    )
    assert network.is_connected()


def test_edge_betweenness_follows_edge_order(pair):
    network, graph = pair
    expected = nx.edge_betweenness_centrality(graph)
    expected = {tuple(sorted(edge)): score for edge, score in expected.items()}
    found = network.edge_betweenness()
    for edge, score in zip(network.edges.tolist(), found):
        assert score == pytest.approx(expected[tuple(edge)], abs=1e-12)


def test_leiden_quality_matches_networkx_modularity(pair):
    network, graph = pair
    found = network.leiden()
    membership = found.membership
    groups = [set(np.flatnonzero(membership == c).tolist()) for c in range(found.count)]
    assert len(found) == found.count == len(set(membership.tolist()))
    assert found.quality == pytest.approx(nx.community.modularity(graph, groups))
    assert network.modularity(membership) == pytest.approx(found.quality)


def test_leiden_recovers_planted_blocks():
    network, blocks = ny.stochastic_block_model([40, 40, 40], 0.4, 0.01, seed=1)
    np.testing.assert_array_equal(network.leiden().membership, blocks)
    assert network.leiden(resolution=0.05, objective="cpm").count == 3


@pytest.fixture
def weighted():
    rng = np.random.default_rng(0)
    base = ny.watts_strogatz(40, 4, 0.3, seed=1)
    network = base.with_edge_weights(rng.integers(1, 9, base.edge_count))
    return network, ny.to_networkx(network)


def test_weights_and_distances_match_networkx(weighted):
    network, graph = weighted
    lengths = network.weights.astype(int)
    checks = [
        (network.strength(), dict(graph.degree(weight="weight"))),
        (
            network.pagerank(weighted=True, tol=1e-12),
            nx.pagerank(graph, tol=1e-12, max_iter=1000),
        ),
        (
            network.eigenvector(weighted=True, max_iter=20_000, tol=1e-12),
            nx.eigenvector_centrality(graph, 20_000, 1e-12, weight="weight"),
        ),
        (network.closeness(lengths), nx.closeness_centrality(graph, distance="weight")),
        (network.harmonic(lengths), nx.harmonic_centrality(graph, distance="weight")),
        (network.betweenness(lengths), nx.betweenness_centrality(graph, weight="weight")),
    ]
    for ours, theirs in checks:
        np.testing.assert_allclose(ours, vector(theirs), atol=1e-8)


def test_cuts_and_matchings_match_networkx(weighted):
    network, graph = weighted
    value, side = network.minimum_cut(0, 20, weighted=True)
    assert value == nx.maximum_flow_value(graph, 0, 20, capacity="weight")
    assert 0 in side and 20 not in side
    assert len(network.maximum_matching()) == len(nx.max_weight_matching(graph, True, None))
    pairs, total = network.max_weight_matching()
    reference = nx.max_weight_matching(graph)
    assert total == sum(graph.edges[edge]["weight"] for edge in reference)
    assert total == sum(graph.edges[tuple(edge)]["weight"] for edge in pairs.tolist())
    assert len(set(pairs.ravel().tolist())) == pairs.size


def test_sampled_betweenness_keeps_its_error_bound():
    network = ny.karate_club()
    error = np.abs(network.betweenness_approx(0.05, 0.01, seed=1) - network.betweenness())
    assert error.max() <= 0.05


def test_curvature_and_spreading():
    network = ny.karate_club()
    degree = network.degree().astype(float)
    u, v = network.edges.T
    np.testing.assert_allclose(network.forman_ricci(), 4 - degree[u] - degree[v])
    assert (network.forman_ricci(augmented=True) >= network.forman_ricci()).all()
    # Edges of a complete graph with n nodes and idleness 0 have curvature (n - 2) / (n - 1).
    complete = ny.generators.complete_graph(6)
    np.testing.assert_allclose(complete.ollivier_ricci(0.0), 0.8)
    expected = nx.voterank(ny.to_networkx(network), 5)
    assert network.voterank(5).tolist() == expected
    assert network.collective_influence(1).shape == (34,)
    assert network.nonbacktracking().shape == (34,)


def test_construction_sorts_edges_and_moves_weights():
    network = ny.Network(4, [(3, 1), (0, 2), (1, 0)], weights=[3.0, 2.0, 1.0])
    assert network.edges.tolist() == [[0, 1], [0, 2], [1, 3]]
    assert network.weights.tolist() == [1.0, 2.0, 3.0]
    assert network.neighbors(1).tolist() == [0, 3]
    assert network.has_edge(3, 1) and not network.has_edge(2, 3)
    assert not network.has_edge(9, 1)
    assert (len(network), network.edge_count) == (4, 3)
    assert repr(network) == "Network(node_count=4, edge_count=3, weighted=True)"
    assert network.with_edge_weights(None).weights is None


@pytest.mark.parametrize("dtype", ["int32", "uint8", "int64", "uint64"])
def test_edges_accept_arrays_and_iterables(dtype):
    pairs = [(0, 1), (1, 2)]
    fortran = np.asfortranarray(np.array(pairs, dtype=dtype))
    for edges in (fortran, pairs, iter(pairs), set(pairs), (p for p in pairs)):
        assert ny.Network(3, edges).edges.tolist() == [[0, 1], [1, 2]]
    assert ny.Network(3, []).edges.shape == (0, 2)
    assert ny.Network(0, np.empty((0, 2), int)).node_count == 0


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((3, [(0, 0)]), "self-link"),
        ((3, [(0, 1), (1, 0)]), "duplicate edge"),
        ((3, [(0, 3)]), "unknown node 3"),
        ((3, [(0, -1)]), "out of range"),
        ((3, [(0, 1, 2)]), "shape"),
        ((3, [0, 1]), "shape"),
        ((3, [(0, 1)], [1.0, 2.0]), "needs 1 values, got 2"),
        ((3, [(0, 1)], [np.nan]), "finite"),
        ((3, [(0, 1)], None, ["a", "b"]), "needs 3 values, got 2"),
        ((3, [(0, 1)], None, ["a", "b", "a"]), "duplicate label"),
    ],
)
def test_invalid_networks_raise_value_error(arguments, message):
    with pytest.raises(ValueError, match=message):
        ny.Network(*arguments)


def test_invalid_calls_raise_clear_errors():
    network = ny.karate_club()
    split = ny.Network(4, [(0, 1), (2, 3)])
    with pytest.raises(TypeError, match="integers"):
        ny.Network(3, [(0.5, 1.0)])
    with pytest.raises(IndexError):
        network.neighbors(34)
    with pytest.raises(ValueError, match="no weights"):
        network.pagerank(weighted=True)
    with pytest.raises(ValueError, match="objective"):
        network.leiden(objective="other")
    with pytest.raises(ValueError, match="connected"):
        split.diameter()
    with pytest.raises(ValueError, match="positive distance"):
        split.closeness([0, 1])
    with pytest.raises(RuntimeError, match="convergence"):
        network.eigenvector(max_iter=1, tol=1e-15)
    assert split.connected_components() == [[0, 1], [2, 3]]


def test_generators_have_known_sizes_and_reproduce():
    sizes = {
        "ring_lattice": (ny.generators.ring_lattice(10, 4), 20),
        "square_lattice": (ny.generators.square_lattice(9), 12),
        "star_graph": (ny.generators.star_graph(7), 6),
        "complete_graph": (ny.generators.complete_graph(5), 10),
        "barabasi_albert": (ny.barabasi_albert(50, 3, seed=1), 141),
        "watts_strogatz": (ny.watts_strogatz(50, 4, 0.5, seed=1), 100),
    }
    for name, (network, edges) in sizes.items():
        assert network.edge_count == edges, name
    first, second = (ny.erdos_renyi(100, 0.1, seed=7) for _ in range(2))
    np.testing.assert_array_equal(first.edges, second.edges)
    with pytest.raises(ValueError):
        ny.erdos_renyi(10, 1.5)


def test_datasets_match_networkx():
    karate = nx.karate_club_graph()
    assert ny.karate_club().edges.tolist() == sorted(map(sorted, karate.edges))
    officer = [karate.nodes[v]["club"] == "Officer" for v in karate]
    assert ny.generators.karate_club_factions().tolist() == officer
    florence = nx.florentine_families_graph()
    assert ny.florentine_families().labels == list(florence)
    assert nx.utils.graphs_equal(ny.to_networkx(ny.florentine_families()), florence)


def test_networkx_round_trip():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([("a", "b", 2.0), ("b", "a", 3.0), ("c", "a", 1.5)])
    network = ny.from_networkx(graph, weight="weight")
    assert isinstance(network, ny.DiNetwork)
    assert nx.utils.graphs_equal(ny.to_networkx(network), graph)
    assert ny.from_networkx(nx.path_graph(4)).labels is None


def reachable_dag():
    return ny.generators.layered_dag([4, 6, 5], 0.6, seed=2)


def test_directed_scores_match_networkx():
    network = ny.generators.directed_scale_free(60, seed=4)
    graph = ny.to_networkx(network)
    checks = [
        (network.in_degree(), dict(graph.in_degree)),
        (network.out_degree(), dict(graph.out_degree)),
        (network.pagerank(tol=1e-12), nx.pagerank(graph, tol=1e-12, max_iter=1000)),
        (
            network.katz(alpha=0.02, tol=1e-12),
            nx.katz_centrality(graph, alpha=0.02, tol=1e-12),
        ),
        (network.betweenness(), nx.betweenness_centrality(graph)),
        (network.closeness(), nx.closeness_centrality(graph)),
        (network.closeness(outward=True), nx.closeness_centrality(graph.reverse())),
    ]
    for ours, theirs in checks:
        np.testing.assert_allclose(ours, vector(theirs), atol=1e-8)
    hubs, authorities = network.hits()
    assert hubs.sum() == pytest.approx(1) and authorities.sum() == pytest.approx(1)
    strong = {frozenset(c) for c in network.strongly_connected_components()}
    assert strong == set(map(frozenset, nx.strongly_connected_components(graph)))


def test_directed_acyclic_structure():
    dag = reachable_dag()
    graph = ny.to_networkx(dag)
    assert dag.is_dag()
    position = np.argsort(dag.topological_sort())
    source, target = dag.edges.T
    assert (position[source] < position[target]).all()
    np.testing.assert_allclose(dag.trophic_levels(), vector(nx.trophic_levels(graph)))
    assert dag.trophic_incoherence() == pytest.approx(
        nx.trophic_incoherence_parameter(graph), abs=1e-12
    )
    assert dag.successors(0).tolist() == sorted(graph.successors(0))
    assert dag.predecessors(5).tolist() == sorted(graph.predecessors(5))
    assert dag.to_undirected().edge_count == dag.edge_count
    cycle = ny.DiNetwork(3, [(0, 1), (1, 2), (2, 0)])
    assert cycle.topological_sort() is None and cycle.has_edge(2, 0)
    assert not cycle.has_edge(0, 2)
