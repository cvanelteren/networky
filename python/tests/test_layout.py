"""Layouts and layout quality."""

import networkx as nx
import numpy as np
import pytest

import networky as ny
from networky import layout

NEEDS_SCORES = {"concentric", "hive_plot"}


def compute(name, network, **options):
    function = getattr(layout, name)
    if name == "sugiyama":
        directed = ny.DiNetwork(network.node_count, network.edges)
        return function(directed, **options).positions
    if name in NEEDS_SCORES:
        return function(network, network.degree(), **options)
    if name == "multipartite":
        return function(network, network.leiden().membership, **options)
    return function(network, **options)


@pytest.mark.parametrize("name", layout.ALGORITHMS)
def test_every_algorithm_is_finite_and_repeatable(name):
    dims = 3 if name.endswith("_3d") else 2
    for network in (ny.karate_club(), ny.erdos_renyi(80, 0.02, seed=1)):
        first = compute(name, network)
        assert first.shape == (network.node_count, dims)
        assert first.dtype == np.float64
        assert np.isfinite(first).all()
        assert len(np.unique(first.round(9), axis=0)) > network.node_count // 2
        np.testing.assert_array_equal(first, compute(name, network))


@pytest.mark.parametrize("name", layout.ALGORITHMS)
def test_every_algorithm_accepts_trivial_networks(name):
    dims = 3 if name.endswith("_3d") else 2
    for nodes in (0, 1, 2):
        network = ny.Network(nodes, [(0, 1)] if nodes == 2 else [])
        assert compute(name, network).shape == (nodes, dims)


def test_algorithm_names_are_complete():
    assert len(set(layout.ALGORITHMS)) == 24
    helpers = {"ALGORITHMS", "LayoutMetrics", "SugiyamaLayout"}
    helpers |= {"layout_metrics", "remove_overlaps"}
    assert set(layout.__all__) - helpers == set(layout.ALGORITHMS)


def reference_stress(network, points):
    hops = dict(nx.all_pairs_shortest_path_length(ny.to_networkx(network)))
    ratios = np.array(
        [
            np.linalg.norm(points[u] - points[v]) / hops[u][v]
            for u in range(len(points))
            for v in range(u)
        ]
    )
    return 1 - ratios.sum() ** 2 / ((ratios**2).sum() * ratios.size)


def test_metrics_match_a_direct_computation():
    network = ny.karate_club()
    points = layout.stress_sgd(network)
    found = layout.layout_metrics(network, points)
    u, v = network.edges.T
    lengths = np.linalg.norm(points[u] - points[v], axis=1)
    assert found.normalized_stress == pytest.approx(reference_stress(network, points))
    assert found.edge_length_mean == pytest.approx(lengths.mean())
    assert found.edge_length_cv == pytest.approx(lengths.std() / lengths.mean())
    moved = layout.layout_metrics(network, 3 * points + 5)
    assert moved.normalized_stress == pytest.approx(found.normalized_stress)
    assert moved.edge_crossings == found.edge_crossings


def test_crossings_on_a_square():
    network = ny.Network(4, [(0, 1), (2, 3)])
    crossed = [[0, 0], [1, 1], [0, 1], [1, 0]]
    apart = [[0, 0], [1, 0], [0, 1], [1, 1]]
    assert layout.layout_metrics(network, crossed).edge_crossings == 1
    assert layout.layout_metrics(network, apart).edge_crossings == 0


def test_stress_layout_beats_a_circle():
    network = ny.generators.square_lattice(49)
    circle = layout.layout_metrics(network, layout.circular(network))
    stress = layout.layout_metrics(network, layout.stress_sgd(network))
    assert stress.normalized_stress < 0.05 < circle.normalized_stress


def test_options_and_starting_points_take_effect():
    network = ny.karate_club()
    base = layout.force_atlas2(network)
    assert not np.array_equal(base, layout.force_atlas2(network, gravity=5.0))
    start = np.random.default_rng(0).normal(size=(34, 2))
    assert not np.array_equal(base, layout.force_atlas2(network, initial=start))
    orders = [layout.circular(network, order=o) for o in ("node_id", "degree", "bfs")]
    assert not np.array_equal(orders[0], orders[1])
    assert not np.array_equal(orders[0], orders[2])


def test_sugiyama_layers_follow_the_arcs():
    dag = ny.generators.layered_dag([3, 5, 4], 0.5, seed=1)
    result = layout.sugiyama(dag)
    layers = np.array(result.layers)
    source, target = dag.edges.T
    assert (layers[source] < layers[target]).all()
    assert result.reversed_edges == []
    for (u, v), route in zip(dag.edges.tolist(), result.edge_routes):
        np.testing.assert_allclose(route[[0, -1]], result.positions[[u, v]])
    narrow = layout.sugiyama(dag, max_width=2)
    assert max(np.bincount(narrow.layers)) <= 2
    cycle = layout.sugiyama(ny.DiNetwork(3, [(0, 1), (1, 2), (2, 0)]))
    assert len(cycle.reversed_edges) == 1


def test_overlap_removal_separates_discs():
    points = np.random.default_rng(1).random((30, 2))
    before = points.copy()
    moved = layout.remove_overlaps(points, np.full(30, 0.1), max_iter=1000)
    np.testing.assert_array_equal(points, before)
    gaps = np.linalg.norm(moved[:, None] - moved[None], axis=-1)
    assert gaps[np.triu_indices(30, 1)].min() >= 0.2 - 1e-6


def test_invalid_layout_arguments():
    network = ny.karate_club()
    with pytest.raises(ValueError, match="order"):
        layout.circular(network, order="random")
    with pytest.raises(IndexError):
        layout.radial_tree(network, root=34)
    with pytest.raises(ValueError, match="needs 34 values"):
        layout.concentric(network, [1.0, 2.0])
    with pytest.raises(ValueError, match="axes"):
        layout.hive_plot(network, network.degree(), axes=[3] * 34)
    with pytest.raises(ValueError, match="below node_count"):
        layout.multipartite(network, [2**31] * 34)
    with pytest.raises(ValueError, match="shape"):
        layout.layout_metrics(network, np.zeros((34, 3)))
    with pytest.raises(ValueError, match="resolution"):
        layout.community(network, resolution=-1.0)
