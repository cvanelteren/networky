"""Example programs for the Python pages. Every program is run before release.

`program(symbol)` returns the full text. Symbols without an entry in `PROGRAMS`
get the short pattern of their class or module.
"""

NY = "import networky as ny\n\n"
NP = "import networky as ny\nimport numpy as np\n\n"
NET = "net = ny.florentine_families()\n"
KARATE = "net = ny.karate_club()\n"
W = "# Weights are tie strengths, one per edge.\nnet = ny.Network(4, [(0, 1), (0, 2), (1, 2), (2, 3)], weights=[2.0, 1.0, 3.0, 0.5])\n"
DI = "# A small food web: arcs run from prey to predator.\nweb = ny.DiNetwork(5, [(0, 2), (1, 2), (1, 3), (2, 4), (3, 4)])\n"
DW = "web = ny.DiNetwork(4, [(0, 1), (0, 2), (1, 3), (2, 3)], weights=[1.0, 3.0, 1.0, 1.0])\n"
HG = "# Three meetings among five people.\nhg = ny.Hypergraph(5, [[0, 1, 2], [1, 2, 3], [3, 4]])\n"
LABEL = NY + 'net = ny.Network(3, [(0, 1), (1, 2)], labels=["Ada", "Ben", "Cleo"])\n'

ARRAY = ("NDArray[np.float64]",)

LAYOUT = "import networky as ny\nfrom networky import layout\n\n" + KARATE
SUGI = "import networky as ny\nfrom networky import layout\n\n" + "dag = ny.DiNetwork(5, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)])\ndrawing = layout.sugiyama(dag)\n"
METRICS = LAYOUT + "xy = layout.stress_sgd(net)\nquality = layout.layout_metrics(net, xy)\n"

PROGRAMS = {
    # Network
    "Network": NY + 'net = ny.Network(\n    4,\n    [(0, 1), (0, 2), (1, 2), (2, 3)],\n    weights=[2.0, 1.0, 3.0, 0.5],\n    labels=["Ada", "Ben", "Cleo", "Dev"],\n)\nprint(net)\nprint(net.degree())',
    "Network.weights": NY + W + "print(net.weights)",
    "Network.labels": LABEL + "print(net.labels)",
    "Network.neighbors": NY + NET + "medici = net.labels.index(\"Medici\")\nprint([net.labels[i] for i in net.neighbors(medici)])",
    "Network.has_edge": NY + NET + "print(net.has_edge(0, 1), net.has_edge(0, 2))",
    "Network.edges": NY + "net = ny.Network(4, [(2, 0), (0, 1), (3, 2)])\nprint(net.edges)",
    "Network.with_edge_weights": NY + W + "print(net.with_edge_weights([1, 1, 1, 5]).strength())",
    "Network.strength": NY + W + "print(net.strength())",
    "Network.closeness": NY + W + "# `distance` takes positive integer lengths, one per edge.\nprint(net.closeness().round(3))\nprint(net.closeness(distance=[1, 5, 1, 2]).round(3))",
    "Network.harmonic": NY + W + "print(net.harmonic())\nprint(net.harmonic(distance=[1, 5, 1, 2]).round(3))",
    "Network.betweenness": NY + NET + "scores = net.betweenness()\nbest = scores.argmax()\nprint(net.labels[best], scores[best].round(3))",
    "Network.betweenness_approx": NY + KARATE + "exact = net.betweenness()\nsampled = net.betweenness_approx(epsilon=0.05, delta=0.1, seed=42)\nprint(abs(exact - sampled).max() < 0.05)",
    "Network.edge_betweenness": NY + "net = ny.Network(4, [(0, 1), (1, 2), (2, 3)])\nfor (u, v), score in zip(net.edges, net.edge_betweenness()):\n    print(u, v, round(score, 3))",
    "Network.pagerank": NY + W + "print(net.pagerank().round(3))\nprint(net.pagerank(weighted=True).round(3))",
    "Network.eigenvector": NY + W + "print(net.eigenvector().round(3))\nprint(net.eigenvector(weighted=True).round(3))",
    "Network.voterank": NY + NET + "print([net.labels[i] for i in net.voterank(limit=3)])",
    "Network.forman_ricci": NY + W + "print(net.forman_ricci())\nprint(net.forman_ricci(augmented=True))",
    "Network.ollivier_ricci": NY + W + "print(net.ollivier_ricci(alpha=0.5).round(3))",
    "Network.leiden": NY + KARATE + "found = net.leiden(seed=1)\nprint(found.count, round(found.quality, 3))",
    "Network.modularity": NY + KARATE + "factions = ny.generators.karate_club_factions()\nprint(round(net.modularity(factions), 3))",
    "Network.minimum_cut": NY + W + "value, side = net.minimum_cut(0, 3, weighted=True)\nprint(value, side)",
    "Network.maximum_matching": NY + "net = ny.Network(4, [(0, 1), (1, 2), (2, 3)])\nprint(net.maximum_matching())",
    "Network.max_weight_matching": NY + "net = ny.Network(4, [(0, 1), (1, 2), (2, 3)], weights=[1.0, 5.0, 1.0])\nprint(net.max_weight_matching())\nprint(net.max_weight_matching(max_cardinality=True))",
    # Partition
    "Partition": NY + KARATE + "found = net.leiden(seed=1)\nprint(found)",
    "Partition.membership": NY + KARATE + "print(net.leiden(seed=1).membership)",
    "Partition.count": NY + KARATE + "print(net.leiden(seed=1).count)",
    "Partition.quality": NY + KARATE + "print(round(net.leiden(seed=1).quality, 3))",
    "Partition.iterations": NY + KARATE + "found = net.leiden(seed=1, max_iterations=20)\nprint(found.iterations <= 20)",
    # DiNetwork
    "DiNetwork": NY + DI + "print(web)\nprint(web.in_degree(), web.out_degree())",
    "DiNetwork.weights": NY + DW + "print(web.weights)",
    "DiNetwork.labels": NY + 'web = ny.DiNetwork(3, [(0, 1), (1, 2)], labels=["grass", "hare", "fox"])\nprint(web.labels)',
    "DiNetwork.successors": NY + DI + "print(web.successors(1))",
    "DiNetwork.predecessors": NY + DI + "print(web.predecessors(4))",
    "DiNetwork.has_edge": NY + DI + "print(web.has_edge(0, 2), web.has_edge(2, 0))",
    "DiNetwork.pagerank": NY + DW + "print(web.pagerank().round(3))\nprint(web.pagerank(weighted=True).round(3))",
    "DiNetwork.hits": NY + DI + "hubs, authorities = web.hits()\nprint(hubs.round(3))\nprint(authorities.round(3))",
    "DiNetwork.closeness": NY + DI + "print(web.closeness().round(3))\nprint(web.closeness(outward=True).round(3))",
    "DiNetwork.trophic_incoherence": NY + DI + "print(round(web.trophic_incoherence(), 3))",
    "DiNetwork.strongly_connected_components": NY + "net = ny.DiNetwork(4, [(0, 1), (1, 2), (2, 0), (2, 3)])\nprint(net.strongly_connected_components())",
    # Hypergraph
    "Hypergraph": NY + HG + "print(hg)\nprint(hg.degree(), hg.edge_sizes())",
    "Hypergraph.labels": NY + 'hg = ny.Hypergraph(3, [[0, 1, 2]], labels=["Ada", "Ben", "Cleo"])\nprint(hg.labels)',
    "Hypergraph.edge_labels": NY + 'hg = ny.Hypergraph(3, [[0, 1], [1, 2]], edge_labels=["lunch", "review"])\nprint(hg.edge_labels)',
    "Hypergraph.from_triangles": NY + "net = ny.Network(4, [(0, 1), (0, 2), (1, 2), (2, 3)])\nprint(ny.Hypergraph.from_triangles(net).hyperedges)",
    "Hypergraph.incident_edges": NY + HG + "print(hg.incident_edges(3))",
    "Hypergraph.s_neighbors": NY + HG + "print(hg.s_neighbors(1))\nprint(hg.s_neighbors(1, s=2))",
    "Hypergraph.dual": NY + HG + "print(hg.dual().hyperedges)",
    "Hypergraph.clique_expansion": NY + HG + "pairs = hg.clique_expansion()\nprint(pairs.edge_count, pairs.weights)",
    "Hypergraph.line_graph": NY + HG + "print(hg.line_graph().edges)\nprint(hg.line_graph(s=2).edges)",
    "Hypergraph.incidence_graph": NY + HG + "print(hg.incidence_graph())",
    "Hypergraph.s_components": NY + HG + "print(hg.s_components())\nprint(hg.s_components(s=2))",
    "Hypergraph.eigenvector": NY + "# The `z` and `h` kinds need hyperedges of equal size.\nhg = ny.Hypergraph(5, [[0, 1, 2], [1, 2, 3], [2, 3, 4]])\nfor kind in (\"clique\", \"h\"):\n    print(kind, hg.eigenvector(kind).round(3))",
    "Hypergraph.nonlinear_centrality": NY + "events = ny.hyper.davis_southern_women()\nwomen, parties = events.nonlinear_centrality(alpha=0.5)\nprint(events.labels[women.argmax()], events.edge_labels[parties.argmax()])",
    "Hypergraph.communities": NY + "hg = ny.hyper.planted_hypergraph(2, 8, 3, edges_in=40, edges_out=2, seed=1)\nprint(hg.communities(objective=\"strict\", seed=1).membership)",
    "Hypergraph.modularity": NY + HG + "print(round(hg.modularity([0, 0, 0, 1, 1]), 3))",
    # Generators
    "karate_club": NY + "print(ny.karate_club())",
    "karate_club_factions": NY + "print(ny.generators.karate_club_factions())",
    "florentine_families": NY + "net = ny.florentine_families()\nprint(net.labels[:4], net.edge_count)",
    "erdos_renyi": NY + "net = ny.erdos_renyi(200, 0.03, seed=42)\nprint(net)",
    "watts_strogatz": NY + "net = ny.watts_strogatz(200, 6, 0.1, seed=42)\nprint(round(net.average_clustering(), 3))",
    "barabasi_albert": NY + "net = ny.barabasi_albert(200, 2, seed=42)\nprint(net.edge_count, net.degree().max())",
    "stochastic_block_model": NY + "net, blocks = ny.stochastic_block_model([20, 20], 0.5, 0.02, seed=7)\nprint(net)\nprint(round(net.modularity(blocks), 3))",
    "ring_lattice": NY + "print(ny.generators.ring_lattice(12, 4).degree())",
    "square_lattice": NY + "print(ny.generators.square_lattice(9).edge_count)",
    "binary_tree": NY + "print(ny.generators.binary_tree(7).edges.tolist())",
    "star_graph": NY + "print(ny.generators.star_graph(6).degree())",
    "complete_graph": NY + "print(ny.generators.complete_graph(6).edge_count)",
    "random_dag": NY + "dag = ny.generators.random_dag(30, 0.1, seed=42)\nprint(dag, dag.is_dag())",
    "layered_dag": NY + "dag = ny.generators.layered_dag([2, 3, 2], 1.0, seed=42)\nprint(dag.trophic_levels())",
    "directed_scale_free": NY + "web = ny.generators.directed_scale_free(200, seed=42)\nprint(web.node_count, web.in_degree().max())",
    "davis_southern_women": NY + "events = ny.hyper.davis_southern_women()\nprint(events)\nprint(events.edge_sizes())",
    "random_uniform_hypergraph": NY + "hg = ny.hyper.random_uniform_hypergraph(20, 10, 3, seed=42)\nprint(hg.edge_sizes())",
    "planted_hypergraph": NY + "hg = ny.hyper.planted_hypergraph(2, 10, 3, edges_in=15, edges_out=3, seed=42)\nprint(hg)",
    "random_simplicial_complex": NY + "hg = ny.hyper.random_simplicial_complex(12, 0.4, 0.5, seed=42)\nprint(sorted(set(hg.edge_sizes().tolist())))",
    # Files
    "read": "import tempfile\nfrom pathlib import Path\n\n" + NY + 'path = Path(tempfile.mkdtemp()) / "ties.csv"\npath.write_text("source,target,weight\\nada,ben,2\\nben,cleo,1\\n")\nnet = ny.read(path)\nprint(net.labels, net.weights)',
    "write": "import tempfile\nfrom pathlib import Path\n\n" + NY + 'path = Path(tempfile.mkdtemp()) / "karate.graphml"\nny.write(ny.karate_club(), path)\nprint(ny.read(path))',
    "read_str": NY + 'net = ny.io.read_str("0 1\\n1 2\\n2 0\\n", "edgelist")\nprint(net)',
    "write_str": NY + 'net = ny.Network(3, [(0, 1), (1, 2)])\nprint(ny.io.write_str(net, "dot"))',
    "FORMATS": NY + 'print(ny.io.FORMATS["graphml"])\nprint(len(ny.io.FORMATS))',
    # NetworkX and package data
    "from_networkx": "import networkx as nx\nimport networky as ny\n\nnet = ny.from_networkx(nx.path_graph([\"a\", \"b\", \"c\"]))\nprint(net.labels, net.edges.tolist())",
    "to_networkx": NY + "graph = ny.to_networkx(ny.florentine_families())\nprint(type(graph).__name__, graph.degree[\"Medici\"])",
    "__version__": NY + "print(ny.__version__)",
    # Layouts
    "ALGORITHMS": "from networky import layout\n\nprint(len(layout.ALGORITHMS))\nprint(layout.ALGORITHMS[:3])",
    "concentric": LAYOUT + "# The highest score sits in the middle.\nxy = layout.concentric(net, net.betweenness(), rings=4)\nprint(xy.shape)",
    "hive_plot": LAYOUT + "xy = layout.hive_plot(net, net.degree())\nprint(xy.shape)",
    "multipartite": LAYOUT + "groups = net.leiden(seed=1).membership\nxy = layout.multipartite(net, groups)\nprint(xy.shape, len(set(xy[:, 0])))",
    "bipartite": "import networky as ny\nfrom networky import layout\n\n# Three workers (0, 1, 2) and three tasks (3, 4, 5).\nnet = ny.Network(6, [(0, 3), (0, 4), (1, 3), (1, 5), (2, 5)])\nxy = layout.bipartite(net)\nprint(xy.round(2))",
    "circular": LAYOUT + 'xy = layout.circular(net, order="spectral")\nprint(xy.shape)',
    "spiral": LAYOUT + 'xy = layout.spiral(net, order="degree")\nprint(xy.shape)',
    "arc": LAYOUT + 'xy = layout.arc(net, order="spectral")\nprint(xy.shape)',
    "radial_tree": LAYOUT + "xy = layout.radial_tree(net, root=0)\nprint(xy.shape)",
    "hyperbolic_poincare": LAYOUT + "xy = layout.hyperbolic_poincare(net, root=0)\nprint((xy**2).sum(axis=1).max() < 1)",
    "sugiyama": SUGI + "print(drawing)",
    "SugiyamaLayout": SUGI + "print(drawing)\nprint(drawing.layers)",
    "SugiyamaLayout.positions": SUGI + "print(drawing.positions.round(2))",
    "SugiyamaLayout.layers": SUGI + "print(drawing.layers)",
    "SugiyamaLayout.edge_routes": SUGI + "print(len(drawing.edge_routes), drawing.edge_routes[0].shape)",
    "SugiyamaLayout.reversed_edges": "import networky as ny\nfrom networky import layout\n\n# A cycle: one edge has to point backwards.\nloop = ny.DiNetwork(3, [(0, 1), (1, 2), (2, 0)])\nprint(len(layout.sugiyama(loop).reversed_edges))",
    "SugiyamaLayout.crossings": SUGI + "print(drawing.crossings)",
    "layout_metrics": METRICS + "print(round(quality.normalized_stress, 2))",
    "LayoutMetrics": METRICS + "print(quality.edge_crossings > 0, quality.aspect_ratio >= 1)",
    "remove_overlaps": "import numpy as np\nfrom networky import layout\n\nxy = np.array([[0.0, 0.0], [0.1, 0.0], [3.0, 0.0]])\nmoved = layout.remove_overlaps(xy, radii=[0.5, 0.5, 0.5])\nprint(moved.round(2))",
}


def program(sym) -> str:
    key = sym.symbol
    if key in PROGRAMS:
        return PROGRAMS[key]
    if sym.owner == "LayoutMetrics":
        shown = f"quality.{sym.name}"
        return METRICS + f"print({shown if sym.returns == 'int' else f'round({shown}, 2)'})"
    if sym.owner:
        recv, setup = {"Network": ("net", NET), "DiNetwork": ("web", DI), "Hypergraph": ("hg", HG)}[sym.owner]
        if any(not p["default"] for p in sym.params):
            raise KeyError(f"no Python example for {key}")
        call = f"{recv}.{sym.name}" + ("" if sym.kind == "property" else "()")
        if "float64" in sym.returns:
            call += ".round(3)"
        elif sym.returns == "float":
            call = f"round({call}, 3)"
        return NY + setup + f"print({call})"
    if sym.module == "layout" and [p["name"] for p in sym.params if not p["default"]] == ["network"]:
        return LAYOUT + f"xy = layout.{sym.name}(net)\nprint(xy.shape)" if "3d" not in sym.name else LAYOUT + f"xyz = layout.{sym.name}(net)\nprint(xyz.shape)"
    raise KeyError(f"no Python example for {key}")
