"""Place the nodes of the API network, draw their pictures and write both to _explorer.json.

Run from the repository root with networky importable:
    PYTHONPATH=python python website/src/pages/api/_explorer.py

Scores, partitions, projections and coordinates come from networky. NetworkX supplies flow values,
because networky exposes its flow solvers in Rust only.
"""

import json
import re
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import networky as ny
import numpy as np
from scipy.spatial import ConvexHull

W, H = 120, 90
CORAL, AMBER, TEAL, SAGE = "#e87d4b", "#ebb04d", "#28b7b4", "#9ec165"
BLUE, PINK, MINT, RED = "#8ab4f8", "#e0829d", "#6fd4c4", "#d95840"
PALETTE = [TEAL, CORAL, BLUE, AMBER, SAGE, PINK, MINT, RED]
WIRE, MUTED, INK, DARK = "#d4d7d4", "#5b6d78", "#faf4ec", "#101b24"

thumbs = {}


def add(key, caption, *parts):
    assert key not in thumbs, key
    thumbs[key] = {"caption": caption, "svg": "".join(parts)}


# ---------------------------------------------------------------- primitives
def n(value):
    return f"{value:.1f}".removesuffix(".0")


def line(a, b, color=WIRE, width=0.9, opacity=0.45, dash=""):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<path d="M{n(a[0])} {n(a[1])}L{n(b[0])} {n(b[1])}" stroke="{color}" '
        f'stroke-width="{width}" stroke-opacity="{opacity}" stroke-linecap="round"{extra}/>'
    )


def wires(p, edges, color=WIRE, width=0.8, opacity=0.4):
    d = "".join(f"M{n(p[a][0])} {n(p[a][1])}L{n(p[b][0])} {n(p[b][1])}" for a, b in edges)
    return f'<path d="{d}" stroke="{color}" stroke-width="{width}" stroke-opacity="{opacity}" fill="none"/>'


def dot(at, r=3.0, fill=AMBER, stroke=DARK, width=0.6):
    return f'<circle cx="{n(at[0])}" cy="{n(at[1])}" r="{n(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'


def box(x, y, w, h, fill, opacity=1.0, rx=0.0, stroke="none"):
    return (
        f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" rx="{n(rx)}" '
        f'fill="{fill}" fill-opacity="{opacity}" stroke="{stroke}"/>'
    )


def text(x, y, words, color=INK, size=8.0, anchor="start", weight=400):
    words = words.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f'<text x="{n(x)}" y="{n(y)}" fill="{color}" font-size="{size}" text-anchor="{anchor}" '
        f'font-weight="{weight}" font-family="JetBrains Mono, DejaVu Sans Mono, monospace" '
        f'xml:space="preserve">{words}</text>'
    )


def arrow(a, b, color=WIRE, width=1.0, opacity=0.7, stop=3.6, head=3.4):
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    tip = b - u * stop
    side = np.array([-u[1], u[0]]) * head * 0.45
    base = tip - u * head
    points = " ".join(f"{n(x)},{n(y)}" for x, y in (tip, base + side, base - side))
    return line(a, base, color, width, opacity) + (
        f'<polygon points="{points}" fill="{color}" fill-opacity="{min(1, opacity + 0.2):.1f}"/>'
    )


def blob(points, color, pad=6.0):
    points = np.asarray(points, float)
    if len(points) > 2:
        points = points[ConvexHull(points).vertices]
    d = "M" + "L".join(f"{n(x)} {n(y)}" for x, y in points) + "Z"
    return (
        f'<path d="{d}" fill="{color}" stroke="{color}" stroke-width="{2 * pad}" '
        f'stroke-linejoin="round" stroke-linecap="round" opacity="0.32"/>'
    )


# ---------------------------------------------------------------- helpers
def fit(pos, rect=(8, 8, W - 8, H - 8), square=False, turn=True):
    """Centre the layout, turn its long axis horizontal and scale it into rect."""
    p = np.asarray(pos, float)[:, :2]
    p = p - p.mean(0)
    if turn:
        _, _, axes = np.linalg.svd(p, full_matrices=False)
        p = p @ axes.T
    low, high = p.min(0), p.max(0)
    span = np.maximum(high - low, 1e-9)
    room = np.array([rect[2] - rect[0], rect[3] - rect[1]], float)
    scale = room / span
    if square:
        scale[:] = scale.min()
    middle = np.array([rect[0] + rect[2], rect[1] + rect[3]]) / 2
    return (p - (low + high) / 2) * scale + middle


def ramp(t):
    stops = ["#415058", "#b04a35", "#ebb04d", "#fff0c9"]
    rgb = np.array([[int(s[i : i + 2], 16) for i in (1, 3, 5)] for s in stops], float)
    x = np.clip(t, 0, 1) * (len(stops) - 1)
    i = min(int(x), len(stops) - 2)
    return "#" + "".join(f"{round(v):02x}" for v in rgb[i] + (rgb[i + 1] - rgb[i]) * (x - i))


def scored(p, edges, scores):
    s = np.asarray(scores, float)
    t = (s - s.min()) / (np.ptp(s) or 1)
    order = np.argsort(t)
    return wires(p, edges) + "".join(dot(p[i], 1.7 + 5.2 * t[i] ** 0.8, ramp(t[i])) for i in order)


def painted(p, edges, groups, r=2.7):
    return wires(p, edges) + "".join(dot(p[i], r, PALETTE[int(g) % 8]) for i, g in enumerate(groups))


def plain(p, edges, color=AMBER, r=2.7):
    return wires(p, edges) + "".join(dot(q, r, color) for q in p)


def graph(edges, count=None):
    edges = [tuple(map(int, e)) for e in edges]
    return ny.Network(count or max(map(max, edges)) + 1, edges)


club = ny.karate_club()
ties = [tuple(map(int, e)) for e in club.edges]
at = fit(ny.layout.stress_sgd(club))
faction = ny.generators.karate_club_factions()
degree = np.asarray(club.degree())
leiden = club.leiden()

# ---------------------------------------------------------------- core graphs
add("python-network", "The Karate Club as a Network", plain(at, ties))

dag = ny.generators.layered_dag([2, 3, 3, 2], 0.6, seed=4)
arcs = [tuple(map(int, e)) for e in dag.edges]
flat = np.asarray(ny.layout.sugiyama(dag).positions)
flat = fit(flat[:, ::-1] * [-1, 1], (12, 14, W - 12, H - 14), turn=False)
add(
    "python-dinetwork",
    "A small directed acyclic network",
    *(arrow(flat[a], flat[b], WIRE, 0.9, 0.6) for a, b in arcs),
    *(dot(q, 3.6, CORAL) for q in flat),
)

families = ny.florentine_families()
kin = [tuple(map(int, e)) for e in families.edges]
houses = fit(ny.layout.stress_sgd(families))
add("python-from_networkx", "Florentine marriage ties", plain(houses, kin, TEAL, 3.4))
add("python-generators-karate_club", "The two Karate Club factions", painted(at, ties, faction))

random = ny.erdos_renyi(30, 0.12, seed=3)
add(
    "python-generators-erdos_renyi",
    "A uniform random graph with 30 nodes",
    plain(fit(ny.layout.force_atlas2(random, iterations=800)), random.edges, BLUE),
)
hubs = ny.barabasi_albert(48, 1, seed=5)
hub_degree = np.asarray(hubs.degree())
p = fit(ny.layout.stress_sgd(hubs))
add(
    "python-generators-barabasi_albert",
    "Preferential attachment grows hubs",
    wires(p, hubs.edges),
    *(dot(q, 1.3 + 0.55 * d, PINK if d > 4 else AMBER) for q, d in zip(p, hub_degree)),
)
world = ny.watts_strogatz(24, 4, 0.12, seed=8)
links = [tuple(map(int, e)) for e in world.edges]
p = fit(ny.layout.circular(world), square=True, turn=False)
short = [(a, b) for a, b in links if min((a - b) % 24, (b - a) % 24) <= 2]
far = [(a, b) for a, b in links if min((a - b) % 24, (b - a) % 24) > 2]
add(
    "python-generators-watts_strogatz",
    "A ring with a few rewired shortcuts",
    wires(p, short),
    wires(p, far, CORAL, 1.2, 0.9),
    *(dot(q, 2.4, TEAL) for q in p),
)
blocks, block_of = ny.stochastic_block_model([12, 12, 12], 0.5, 0.03, seed=2)
block_at = fit(ny.layout.force_atlas2(blocks, iterations=1200))
add("python-generators-stochastic_block_model", "Three planted blocks", painted(block_at, blocks.edges, block_of))

deep = ny.generators.layered_dag([1, 3, 4, 3, 1], 0.55, seed=1)
p = np.asarray(ny.layout.sugiyama(deep).positions)
p = fit(p[:, ::-1] * [-1, 1], (10, 12, W - 10, H - 12), turn=False)
layer = np.unique(np.round(p[:, 0]), return_inverse=True)[1]
add(
    "python-generators-layered_dag",
    "Edges run from one layer to the next",
    *(arrow(p[a], p[b], WIRE, 0.8, 0.5) for a, b in deep.edges),
    *(dot(q, 3.2, PALETTE[k]) for q, k in zip(p, layer)),
)
near = set(map(int, club.neighbors(0)))
add(
    "python-network-neighbors",
    "Member 0 and its 16 neighbors",
    wires(at, [e for e in ties if 0 not in e], opacity=0.18),
    wires(at, [e for e in ties if 0 in e], AMBER, 1.1, 0.85),
    *(dot(q, 5 if i == 0 else 3 if i in near else 2, AMBER if i == 0 else TEAL if i in near else MUTED) for i, q in enumerate(at)),
)
p = np.array([[20, 24], [22, 66], [54, 44], [88, 20], [96, 66]])
add(
    "rust-networky-networkbuilder",
    "Edges join the graph one at a time",
    *(line(p[a], p[b], WIRE, 1.3, 0.7) for a, b in [(0, 1), (0, 2), (1, 2)]),
    *(line(p[a], p[b], AMBER, 1.3, 0.95, "3 3") for a, b in [(2, 3), (2, 4), (3, 4)]),
    *(dot(q, 5, TEAL if i < 3 else AMBER) for i, q in enumerate(p)),
)
p = np.array([[14, 22], [14, 68], [48, 22], [48, 68], [72, 22], [72, 68], [106, 22], [106, 68]])
add(
    "rust-networky-edgerewirer",
    "A double edge swap keeps every degree",
    line(p[0], p[2], TEAL, 1.6, 0.95),
    line(p[1], p[3], TEAL, 1.6, 0.95),
    line(p[4], p[7], CORAL, 1.6, 0.95),
    line(p[5], p[6], CORAL, 1.6, 0.95),
    arrow((54, 45), (67, 45), INK, 1.1, 0.8, 0),
    *(dot(q, 4.2, AMBER) for q in p),
)

# ---------------------------------------------------------------- centrality
betweenness = np.asarray(club.betweenness())
closeness = np.asarray(club.closeness())
for name, scores, caption in [
    ("degree", degree, "Karate Club by number of contacts"),
    ("closeness", closeness, "Karate Club by closeness"),
    ("harmonic", club.harmonic(), "Karate Club by harmonic closeness"),
    ("betweenness", betweenness, "Karate Club by betweenness"),
    ("betweenness_approx", club.betweenness_approx(0.1, seed=1), "Karate Club by sampled betweenness"),
    ("eigenvector", club.eigenvector(), "Karate Club by eigenvector centrality"),
    ("katz", club.katz(), "Karate Club by Katz centrality"),
    ("pagerank", club.pagerank(), "Karate Club by PageRank"),
    ("collective_influence", club.collective_influence(), "Karate Club by collective influence"),
]:
    add(f"python-network-{name}", caption, scored(at, ties, scores))

chosen = list(map(int, club.voterank(5)))
add(
    "python-network-voterank",
    "The first five spreaders VoteRank elects",
    wires(at, ties, opacity=0.3),
    *(dot(q, 2.1, MUTED) for i, q in enumerate(at) if i not in chosen),
    *(dot(at[i], 4.6, AMBER) + text(at[i][0], at[i][1] + 2.3, str(k + 1), DARK, 6.6, "middle", 700) for k, i in enumerate(chosen)),
)
bend = np.asarray(club.forman_ricci(), float)
low, high = bend.min(), bend.max()
add(
    "python-network-forman_ricci",
    "Ties colored by Forman curvature",
    *(line(at[a], at[b], [RED, CORAL, AMBER, MINT, TEAL][min(4, int(5 * (c - low) / (high - low)))], 1.5, 0.95) for (a, b), c in zip(ties, bend)),
    *(dot(q, 2, INK) for q in at),
)
winners = {}
for color, scores in [(TEAL, club.eigenvector()), (CORAL, betweenness), (AMBER, degree)]:
    winners[int(np.argmax(scores))] = color
runner = {int(np.argsort(-np.asarray(closeness))[1]): BLUE, int(np.argsort(-betweenness)[2]): PINK}
marks = {**runner, **winners}
add(
    "guide-central",
    "Leaders under different definitions",
    wires(at, ties, opacity=0.3),
    *(dot(q, 2.1, MUTED) for i, q in enumerate(at) if i not in marks),
    *(dot(at[i], 5.8, color) for i, color in marks.items()),
)
add(
    "guide-disagree",
    "Member 33 leads by degree, member 0 by closeness",
    wires(at, [e for e in ties if 0 in e], TEAL, 1, 0.8),
    wires(at, [e for e in ties if 33 in e], CORAL, 1, 0.8),
    *(dot(q, 2.1, MUTED) for i, q in enumerate(at) if i not in (0, 33)),
    dot(at[0], 6.2, TEAL),
    dot(at[33], 6.2, CORAL),
)

# ---------------------------------------------------------------- communities
member = np.asarray(leiden.membership)
hue = np.empty(leiden.count, int)
hue[np.argsort(-np.bincount(member))] = np.arange(leiden.count)
member = hue[member]
add(
    "python-partition",
    f"{leiden.count} groups of the Karate Club",
    *(blob(at[member == g], PALETTE[g], 5) for g in range(leiden.count)),
    painted(at, ties, member, 2.4),
)
add("python-network-leiden", "Leiden communities of the Karate Club", painted(at, ties, member, 3))


def matrix(order, ties, group, cell):
    rank = np.argsort(order)
    x0, y0 = (W - cell * len(order)) / 2, (H - cell * len(order)) / 2
    out = [box(x0, y0, cell * len(order), cell * len(order), "#19272f")]
    for a, b in ties:
        color = PALETTE[group[a]] if group[a] == group[b] else MUTED
        for i, j in ((a, b), (b, a)):
            out.append(box(x0 + rank[i] * cell, y0 + rank[j] * cell, cell, cell, color))
    return "".join(out)


add(
    "python-network-modularity",
    "Adjacency matrix sorted by community",
    matrix(np.lexsort((-degree, member)), ties, member, 2.3),
)
islands = ny.erdos_renyi(36, 0.045, seed=11)
parts = sorted(islands.connected_components(), key=len, reverse=True)
which = np.empty(36, int)
for k, part in enumerate(parts):
    which[part] = k
add(
    "python-network-connected_components",
    f"{len(parts)} components in one network",
    painted(fit(ny.layout.stress_sgd(islands)), islands.edges, which, 2.8),
)
six = fit(ny.layout.circular(ny.generators.complete_graph(7)), (22, 6, W - 22, H - 6), True, False)
present = {(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6), (0, 6), (1, 4)}
add(
    "python-network-density",
    "10 of 21 possible edges",
    *(line(six[a], six[b], AMBER if (a, b) in present else MUTED, 1.4 if (a, b) in present else 0.7, 0.9 if (a, b) in present else 0.6, "" if (a, b) in present else "2 2.5") for a in range(7) for b in range(a + 1, 7)),
    *(dot(q, 3.6, INK) for q in six),
)
adjacent = set(ties)
tri = [(a, b, c) for a, b in ties for c in range(b + 1, 34) if (a, c) in adjacent and (b, c) in adjacent]
faces = "".join("M" + "L".join(f"{n(at[i][0])} {n(at[i][1])}" for i in t) + "Z" for t in tri)
add(
    "python-network-triangles",
    f"All {len(tri)} triangles of the Karate Club",
    *(f'<path d="{part}Z" fill="{TEAL}" fill-opacity="0.13"/>' for part in faces.split("Z") if part),
    wires(at, ties, WIRE, 0.7, 0.35),
    *(dot(q, 2, INK) for q in at),
)
add("python-network-clustering", "Karate Club by local clustering", scored(at, ties, club.clustering()))
a, b = np.array([[14, 66], [32, 22], [50, 66]]), np.array([[70, 66], [88, 22], [106, 66]])
add(
    "python-network-transitivity",
    "An open triple and a closed one",
    line(a[0], a[1], WIRE, 1.5, 0.8),
    line(a[1], a[2], WIRE, 1.5, 0.8),
    line(a[0], a[2], MUTED, 1.3, 1, "3 3"),
    f'<path d="M70 66L88 22L106 66Z" fill="{TEAL}" fill-opacity="0.28" stroke="{TEAL}" stroke-width="1.5"/>',
    *(dot(q, 4.6, AMBER) for q in (*a, *b)),
)
core = np.asarray(club.core_number())
add(
    "python-network-core_number",
    "Karate Club by core number",
    painted(fit(ny.layout.onion_shell(club), square=True, turn=False), ties, core - 1, 2.7),
)
onion = np.asarray(club.onion_layers())
add("python-network-onion_layers", "Karate Club by onion layer", scored(at, ties, onion))
gammas = np.linspace(0.2, 3, 24)
counts = [club.leiden(resolution=float(g)).count for g in gammas]
top = max(counts)
steps = " ".join(f"{n(14 + 96 * i / 23)},{n(78 - 64 * c / top)}" for i, c in enumerate(counts))
add(
    "rust-networky-communityobjective",
    "Higher resolution finds more communities",
    f'<path d="M12 8V80H112" stroke="{MUTED}" stroke-width="1" fill="none"/>',
    f'<polyline points="{steps}" fill="none" stroke="{AMBER}" stroke-width="2" stroke-linejoin="round"/>',
)
mix = np.zeros((2, 2))
for a, b in ties:
    mix[faction[a], faction[b]] += 1
    mix[faction[b], faction[a]] += 1
add(
    "rust-networky-role_assortativity",
    "Ties within and between the two factions",
    *(
        box(28 + 33 * j, 12 + 33 * i, 31, 31, ramp(0.15 + 0.6 * mix[i, j] / mix.max()), rx=2)
        + text(43.5 + 33 * j, 31 + 33 * i, str(int(mix[i, j] / (2 if i == j else 1))), INK, 10, "middle", 600)
        for i in range(2)
        for j in range(2)
    ),
)
add(
    "python-layout-community",
    "Each Leiden group in its own disk",
    painted(fit(ny.layout.community(club)), ties, member, 2.7),
)

# ---------------------------------------------------------------- paths and flows
g = nx.Graph(ties)
ends = max(((s, t) for s in g for t in g if s < t), key=lambda e: nx.shortest_path_length(g, *e))
route = nx.shortest_path(g, *ends)
assert len(route) - 1 == club.diameter()
add(
    "python-network-diameter",
    f"A longest shortest path, {club.diameter()} steps",
    wires(at, ties, opacity=0.25),
    wires(at, zip(route, route[1:]), CORAL, 2.4, 1),
    *(dot(q, 4 if i in route else 2, AMBER if i in route else MUTED) for i, q in enumerate(at)),
)
lengths = np.bincount([d for s, row in nx.all_pairs_shortest_path_length(g) for t, d in row.items() if s < t])[1:]
mean = club.average_path_length()
add(
    "python-network-average_path_length",
    f"Path lengths in the Karate Club, mean {mean:.2f}",
    *(box(14 + 19 * i, 78 - 62 * v / lengths.max(), 15, 62 * v / lengths.max(), TEAL, 0.85, 1) for i, v in enumerate(lengths)),
    f'<path d="M10 78H112" stroke="{MUTED}"/>',
    line((21.5 + 19 * (mean - 1), 8), (21.5 + 19 * (mean - 1), 78), AMBER, 1.5, 1, "3 2.5"),
)
barbell = graph([(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3), (3, 4), (2, 5), (4, 5), (4, 6), (5, 6), (4, 7), (5, 7), (6, 7)])
bar_edges = [tuple(map(int, e)) for e in barbell.edges]
p = fit(ny.layout.stress_sgd(barbell), (12, 14, W - 12, H - 14))
_, near_side = barbell.minimum_cut(0, 7)
side = [0 if i in set(map(int, near_side)) else 1 for i in range(8)]
crossing = [e for e in bar_edges if side[e[0]] != side[e[1]]]
add(
    "python-network-minimum_cut",
    f"{len(crossing)} edges separate the ends",
    wires(p, [e for e in bar_edges if e not in crossing], WIRE, 1.2, 0.6),
    *(line(p[a], p[b], RED, 2, 1, "4 3") for a, b in crossing),
    *(dot(q, 4.2, [TEAL, AMBER][s]) for q, s in zip(p, side)),
)


def matched(net, p, edges, pairs):
    pairs = {tuple(sorted(map(int, e))) for e in pairs}
    ends = {i for e in pairs for i in e}
    return (
        wires(p, [e for e in edges if e not in pairs], opacity=0.3)
        + wires(p, pairs, CORAL, 2.6, 1)
        + "".join(dot(q, 3, AMBER if i in ends else MUTED) for i, q in enumerate(p))
    )


add("python-network-maximum_matching", "A largest set of disjoint ties", matched(club, at, ties, club.maximum_matching()))
heavy = families.with_edge_weights(np.random.default_rng(3).integers(1, 9, len(kin)).astype(float))
mates, _ = heavy.max_weight_matching()
add(
    "python-network-max_weight_matching",
    "The heaviest disjoint ties",
    *(line(houses[a], houses[b], WIRE, 0.4 + 0.35 * w, 0.4) for (a, b), w in zip(kin, np.asarray(heavy.weights))),
    matched(heavy, houses, kin, mates),
)
add(
    "python-network-current_flow_betweenness",
    "Karate Club by current flow",
    scored(at, ties, club.current_flow_betweenness()),
)
pipe = nx.DiGraph()
pipe.add_weighted_edges_from(
    [(0, 1, 7), (0, 2, 5), (1, 3, 4), (1, 4, 4), (2, 3, 2), (2, 4, 4), (3, 5, 6), (4, 5, 6)], weight="capacity"
)
stage = np.array([[12, 45], [42, 20], [42, 70], [78, 20], [78, 70], [108, 45]])
value, flow = nx.maximum_flow(pipe, 0, 5)


def network_flow(flow, color, capacity=True):
    out = []
    for a, b, c in pipe.edges(data="capacity"):
        if capacity:
            out.append(line(stage[a], stage[b], WIRE, c * 1.05, 0.2))
        if flow[a][b]:
            out.append(line(stage[a], stage[b], color, flow[a][b] * 1.05, 0.85))
    return "".join(out) + "".join(dot(q, 4.6, INK if i in (0, 5) else AMBER) for i, q in enumerate(stage))


add("rust-networky-maximum_flow", f"A maximum flow of {value} units", network_flow(flow, TEAL))
level = nx.single_source_shortest_path_length(pipe, 0)
add(
    "rust-networky-dinic_max_flow",
    "Dinic sends flow along distance levels",
    *(box(4 + 28.7 * k, 6, 26, 78, PALETTE[k], 0.13, 3) for k in range(4)),
    *(arrow(np.array([17 + 28.7 * level[a], stage[a][1]]), np.array([17 + 28.7 * level[b], stage[b][1]]), WIRE, 1.1, 0.7, 5) for a, b in pipe.edges),
    *(dot((17 + 28.7 * level[i], q[1]), 4.4, PALETTE[level[i]]) for i, q in enumerate(stage)),
)
shortest = nx.shortest_path(pipe, 0, 5)
add(
    "rust-networky-edmonds_karp",
    "A shortest augmenting path",
    *(arrow(stage[a], stage[b], WIRE, 1.1, 0.45, 5) for a, b in pipe.edges),
    *(arrow(stage[a], stage[b], CORAL, 2.4, 1, 5, 5) for a, b in zip(shortest, shortest[1:])),
    *(dot(q, 4.6, CORAL if i in shortest else MUTED) for i, q in enumerate(stage)),
)
add(
    "rust-networky-flownetwork",
    "Arc capacities",
    *(arrow(stage[a], stage[b], AMBER, 1.1, 0.7, 5) for a, b in pipe.edges),
    *(
        box(*(stage[a] * 0.58 + stage[b] * 0.42 - [4.5, 5]), 9, 10, DARK)
        + text(*(stage[a] * 0.58 + stage[b] * 0.42 + [0, 2.8]), str(c), INK, 8, "middle")
        for a, b, c in pipe.edges(data="capacity")
    ),
    *(dot(q, 4.6, TEAL) for q in stage),
)
priced = pipe.copy()
for (a, b), cost in zip(priced.edges, [1, 4, 6, 1, 1, 5, 2, 1]):
    priced[a][b]["weight"] = cost
nx.set_node_attributes(priced, {0: -6, 5: 6}, "demand")
add("rust-networky-min_cost_flow", "The cheapest way to send six units", network_flow(nx.min_cost_flow(priced), SAGE))
trio = graph([(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)])
p = fit(ny.layout.stress_sgd(trio), (12, 18, W - 12, H - 18))
add(
    "rust-networky-global_min_cut",
    "One edge splits this network",
    blob(p[:3], TEAL, 8),
    blob(p[3:], CORAL, 8),
    wires(p, [e for e in trio.edges if tuple(e) != (2, 3)], WIRE, 1.3, 0.7),
    line(p[2], p[3], RED, 2.2, 1, "4 3"),
    *(dot(q, 4.2, TEAL if i < 3 else CORAL) for i, q in enumerate(p)),
)
tree = nx.gomory_hu_tree(nx.Graph([(*map(int, e), {"capacity": 1}) for e in trio.edges]))
tree_edges = list(tree.edges(data="weight"))
p = fit(ny.layout.stress_sgd(graph([(a, b) for a, b, _ in tree_edges])), (12, 16, W - 12, H - 16))
add(
    "rust-networky-gomory_hu_tree",
    "A tree that stores every minimum cut",
    *(line(p[a], p[b], RED if w == 1 else SAGE, 1.4 * w, 0.9) for a, b, w in tree_edges),
    *(dot(q, 4.6, AMBER) for q in p),
)

# ---------------------------------------------------------------- layouts
for name, pos, caption, square in [
    ("force_atlas2", ny.layout.force_atlas2(club, iterations=1200), "Karate Club, ForceAtlas2", False),
    ("fruchterman_reingold", ny.layout.fruchterman_reingold(club), "Karate Club, Fruchterman-Reingold", False),
    ("stress_sgd", ny.layout.stress_sgd(club), "Karate Club, stress layout", False),
    ("circular", ny.layout.circular(club, order="bfs"), "Karate Club on a circle", True),
]:
    add(f"python-layout-{name}", caption, painted(fit(pos, square=square), ties, faction, 2.6))
grid = ny.generators.square_lattice(64)
for name, net, color, caption in [
    ("pivot_mds", grid, BLUE, "A lattice, pivot MDS"),
    ("multilevel", ny.generators.binary_tree(63), CORAL, "A binary tree, multilevel layout"),
    ("spectral", grid, SAGE, "A lattice, spectral layout"),
]:
    p = fit(getattr(ny.layout, name)(net), (14, 8, W - 14, H - 8), name != "multilevel", name == "multilevel")
    add(f"python-layout-{name}", caption, plain(p, net.edges, color, 1.8))
twig = ny.generators.binary_tree(31)
p = fit(ny.layout.radial_tree(twig), square=True, turn=False)
generation = np.floor(np.log2(np.arange(31) + 1)).astype(int)
add("python-layout-radial_tree", "A binary tree around its root", painted(p, twig.edges, generation, 2.4))
drawing = ny.layout.sugiyama(deep)
p = fit(np.asarray(drawing.positions) * [1, -1], (12, 8, W - 12, H - 8), turn=False)
add(
    "python-layout-sugiyama",
    "A layered drawing of a directed network",
    *(arrow(p[a], p[b], WIRE, 0.8, 0.6) for a, b in deep.edges),
    *(box(q[0] - 5, q[1] - 2.6, 10, 5.2, TEAL, 1, 1.5) for q in p),
)
rng = np.random.default_rng(5)
crowd = rng.normal(0, 1, (12, 2)) * [16, 11]
apart = np.asarray(ny.layout.remove_overlaps(crowd, np.full(12, 5.5)))
before = crowd - crowd.mean(0) + [30, 45]
after = apart - apart.mean(0)
after = after * min(1, 26 / np.abs(after[:, 0]).max(), 36 / np.abs(after[:, 1]).max()) + [89, 45]
add(
    "python-layout-remove_overlaps",
    "Disks before and after",
    *(f'<circle cx="{n(np.clip(q[0], 8, 54))}" cy="{n(q[1])}" r="5.5" fill="{CORAL}" fill-opacity="0.55" stroke="{CORAL}"/>' for q in before),
    *(f'<circle cx="{n(q[0])}" cy="{n(q[1])}" r="5" fill="{TEAL}" fill-opacity="0.55" stroke="{TEAL}"/>' for q in after),
    f'<path d="M60 10V80" stroke="{MUTED}" stroke-dasharray="2 3"/>',
)


def crossings(p, edges):
    out = []
    for i, (a, b) in enumerate(edges):
        for c, d in edges[i + 1 :]:
            if {a, b} & {c, d}:
                continue
            m = np.array([p[b] - p[a], p[c] - p[d]]).T
            if abs(np.linalg.det(m)) < 1e-9:
                continue
            s, t = np.linalg.solve(m, p[c] - p[a])
            if 0 < s < 1 and 0 < t < 1:
                out.append(p[a] + s * (p[b] - p[a]))
    return out


ring = fit(ny.layout.circular(families), square=True, turn=False)
hits = crossings(ring, kin)
add(
    "python-layout-layout_metrics",
    f"{len(hits)} edge crossings marked",
    wires(ring, kin, WIRE, 1, 0.55),
    *(f'<path d="M{n(x - 2)} {n(y - 2)}l4 4m0-4l-4 4" stroke="{RED}" stroke-width="1.4"/>' for x, y in hits),
    *(dot(q, 3, TEAL) for q in ring),
)
tiles = [(4, 4, 57, 43), (63, 4, 116, 43), (4, 47, 57, 86), (63, 47, 116, 86)]
small = [ny.layout.stress_sgd(club), ny.layout.circular(club), ny.layout.spectral(club), ny.layout.community(club)]
add(
    "guide-atlas",
    "One network, four layouts",
    *(
        wires(q := fit(pos, (r[0] + 3, r[1] + 3, r[2] - 3, r[3] - 3), k == 1), ties, WIRE, 0.4, 0.4)
        + "".join(dot(v, 1.3, PALETTE[k], width=0.2) for v in q)
        for k, (pos, r) in enumerate(zip(small, tiles))
    ),
)
add(
    "guide-reading",
    "The same ties, drawn twice",
    *(
        wires(q := fit(pos, r, square), ties, WIRE, 0.5, 0.45) + "".join(dot(v, 1.7, PALETTE[f], width=0.3) for v, f in zip(q, faction))
        for pos, r, square in [
            (ny.layout.stress_sgd(club), (6, 18, 55, 72), False),
            (ny.layout.circular(club), (64, 18, 114, 72), True),
        ]
    ),
    f'<path d="M60 12V78" stroke="{MUTED}" stroke-dasharray="2 3"/>',
)

# ---------------------------------------------------------------- hypergraphs
events = [[0, 1, 2, 3], [3, 4, 5], [5, 6, 7, 8], [2, 8, 9], [6, 10, 11]]
hyper = ny.Hypergraph(12, events)
spots = fit(ny.layout.stress_sgd(hyper.clique_expansion()), (13, 13, W - 13, H - 13))


def hulls(p=spots, sets=events):
    return "".join(blob(p[s], PALETTE[k], 5.5) for k, s in enumerate(sets))


def on_events(scores):
    s = np.asarray(scores, float)
    t = (s - s.min()) / (np.ptp(s) or 1)
    return hulls() + "".join(dot(q, 2.2 + 4 * v, ramp(0.25 + 0.75 * v)) for q, v in zip(spots, t))


add("python-hypergraph", "Five group events among twelve people", hulls(), *(dot(q, 2.8, INK) for q in spots))
add("python-hypergraph-clique_expansion", "Every group becomes pairs", plain(spots, hyper.clique_expansion().edges, INK, 2.8))
overlap = hyper.line_graph()
centers = np.array([spots[s].mean(0) for s in events])
add(
    "python-hypergraph-line_graph",
    "Events linked by shared people",
    wires(centers, overlap.edges, WIRE, 1.6, 0.7),
    *(dot(q, 6.4, PALETTE[k]) for k, q in enumerate(centers)),
)
dual = hyper.dual()
star = fit(ny.layout.stress_sgd(dual.clique_expansion()), (22, 18, W - 22, H - 18))
add(
    "python-hypergraph-dual",
    "Events and people trade places",
    *(blob(star[list(map(int, s))], [AMBER, PINK, MINT, BLUE][k % 4], 6) for k, s in enumerate(x for x in dual.hyperedges if len(x) > 1)),
    *(dot(q, 4.2, PALETTE[k]) for k, q in enumerate(star)),
)
people = np.array([[20, 8 + 74 * i / 11] for i in range(12)])
meets = np.array([[100, 14 + 62 * i / 4] for i in range(5)])
add(
    "python-hypergraph-incidence_graph",
    "People on the left, events on the right",
    *(line(people[i], meets[k], PALETTE[k], 0.9, 0.75) for k, s in enumerate(events) for i in s),
    *(dot(q, 2.6, INK) for q in people),
    *(box(q[0] - 4, q[1] - 4, 8, 8, PALETTE[k], 1, 1.5) for k, q in enumerate(meets)),
)
apart_events = [[0, 1, 2], [2, 3, 4], [5, 6, 7], [7, 8], [9, 10, 11]]
split = ny.Hypergraph(12, apart_events)
tied = fit(ny.layout.stress_sgd(split.clique_expansion()), (13, 13, W - 13, H - 13))
group = {e: k for k, part in enumerate(split.s_components(1)) for e in part}
add(
    "python-hypergraph-s_components",
    "Events joined by a shared member",
    *(blob(tied[s], PALETTE[group[k]], 5.5) for k, s in enumerate(apart_events)),
    *(dot(q, 2.8, INK) for q in tied),
)
add("python-hypergraph-node_betweenness", "People who link events", on_events(hyper.node_betweenness()))
add("python-hypergraph-pagerank", "People by hypergraph PageRank", on_events(hyper.pagerank()))
add("python-hypergraph-eigenvector", "People by hypergraph eigenvector score", on_events(hyper.eigenvector()))
found = hyper.communities().membership
add("python-hypergraph-communities", "Communities of a hypergraph", hulls(), *(dot(q, 3.4, PALETTE[int(c) + 3]) for q, c in zip(spots, found)))
women = ny.hyper.davis_southern_women()
attended = [list(map(int, s)) for s in women.hyperedges]
cell = 4.4


def incidence(order_people, group):
    x0, y0 = (W - 18 * cell) / 2, (H - 14 * cell) / 2
    rank = np.argsort(order_people)
    grid = box(x0, y0, 18 * cell, 14 * cell, "#19272f")
    return grid + "".join(
        box(x0 + rank[i] * cell + 0.3, y0 + k * cell + 0.3, cell - 0.6, cell - 0.6, PALETTE[int(group[i]) % 8], 1, 0.6)
        for k, s in enumerate(attended)
        for i in s
    )


blocs = np.asarray(women.communities().membership)
add("python-hypergraph-modularity", "Attendance sorted by community", incidence(np.argsort(blocs, kind="stable"), blocs))
add("python-hyper-davis_southern_women", "18 women at 14 events", incidence(np.arange(18), np.zeros(18)))
tri_a, tri_b = np.array([[14, 66], [32, 22], [50, 66]]), np.array([[70, 66], [88, 22], [106, 66]])
add(
    "guide-cliques",
    "One meeting of three, or three pairs",
    blob(tri_a, TEAL, 8),
    wires(tri_b, [(0, 1), (1, 2), (0, 2)], CORAL, 1.8, 0.95),
    *(dot(q, 4.6, AMBER) for q in (*tri_a, *tri_b)),
)

# ---------------------------------------------------------------- graph files
tiny = ny.Network(4, [(0, 1), (0, 2), (1, 2), (2, 3)], labels=["Ada", "Ben", "Cleo", "Dev"])


def sheet(lines, accent=AMBER, size=6.4):
    lines = [s[:27] for s in lines][:9]
    return box(5, 4, 110, 82, "#19272f", 1, 3, "#2c3b44") + "".join(
        text(10, 14 + 8.6 * i, s, accent if i % 3 == 0 else "#d4d7d4", size) for i, s in enumerate(lines)
    )


def source(fmt):
    return [s.replace("\t", " ") for s in ny.io.write_str(tiny, fmt).splitlines() if s.strip()]


def mini(x, y, scale=1.0):
    q = np.array([[0, 0], [2, 26], [24, 14], [42, 26]]) * scale + [x, y]
    return wires(q, tiny.edges, WIRE, 1.3, 0.7) + "".join(dot(v, 3.8, TEAL) for v in q)


def page(x, y, accent, w=36, h=46):
    rows = "".join(box(x + 6, y + 9 + 7 * i, [24, 18, 22, 14, 20][i], 2.2, accent if i % 2 == 0 else MUTED, 1, 1) for i in range(5))
    return box(x, y, w, h, "#19272f", 1, 3, accent) + rows


add("python-io-read", "A file becomes a network", page(8, 22, AMBER), arrow((48, 45), (62, 45), INK, 1.4, 0.8, 0, 5), mini(68, 32))
add("python-io-write", "A network becomes a file", mini(8, 32), arrow((58, 45), (72, 45), INK, 1.4, 0.8, 0, 5), page(77, 22, CORAL))
names = list(ny.io.FORMATS)
add(
    "python-io-formats",
    f"All {len(names)} supported formats",
    *(
        box(6 + 56 * (i % 2), 4 + 14 * (i // 2), 52, 11.5, PALETTE[i % 8], 0.2, 2.5) + text(32 + 56 * (i % 2), 12.4 + 14 * (i // 2), s, INK, 7.4, "middle")
        for i, s in enumerate(names)
    ),
)
add("rust-networky-io-read_file", "A path in, a graph out", page(8, 22, TEAL), arrow((48, 45), (62, 45), INK, 1.4, 0.8, 0, 5), mini(68, 32))
rows = [("0", "Ada"), ("1", "Ben"), ("2", "Cleo"), ("3", "Dev")]
add(
    "rust-networky-io-graphdata",
    "Node and edge records",
    box(6, 8, 50, 74, "#19272f", 1, 3, TEAL),
    box(64, 8, 50, 74, "#19272f", 1, 3, AMBER),
    text(12, 20, "nodes", TEAL, 7.4),
    text(70, 20, "edges", AMBER, 7.4),
    *(text(12, 34 + 12 * i, f"{a} {b}", INK, 7.4) for i, (a, b) in enumerate(rows)),
    *(text(70, 34 + 12 * i, f"{a} - {b}", INK, 7.4) for i, (a, b) in enumerate(tiny.edges)),
)
add(
    "rust-networky-io-importoptions",
    "Both switches start off",
    *(
        text(8, 30 + 34 * i, a, INK, 6.6) + text(8, 40 + 34 * i, b, INK, 6.6)
        + box(86, 28 + 34 * i, 24, 11, TEAL if on else MUTED, 1, 5.5) + box(99 if on else 88, 29.7 + 34 * i, 9, 7.6, INK, 1, 3.8)
        for i, (a, b, on) in enumerate([("allow_drop_", "self_loops", False), ("deduplicate_", "edges", False)])
    ),
)
add(
    "rust-networky-io-format",
    "The extension selects the format",
    *(
        text(8, 21 + 17 * i, s, INK, 7.4) + arrow((44, 18.5 + 17 * i), (58, 18.5 + 17 * i), MUTED, 1.2, 1, 0, 4) + text(64, 21 + 17 * i, t, PALETTE[i], 7.4)
        for i, (s, t) in enumerate([("a.gml", "Gml"), ("a.csv", "Csv"), ("a.gexf", "Gexf"), ("a.net", "Pajek")])
    ),
)
for name, fmt, accent in [("read_graphml", "graphml", AMBER), ("read_gml", "gml", CORAL), ("read_csv", "csv", TEAL), ("read_json_nodelink", "json", BLUE)]:
    lines = source(fmt)
    if len(lines) == 1:
        lines = [lines[0][i : i + 26] for i in range(0, len(lines[0]), 26)]
    add(f"rust-networky-io-{name}", f"Four people as {fmt.upper() if fmt != 'graphml' else 'GraphML'}", sheet(lines, accent))
try:
    ny.io.read_str("source,target,weight\nAda,Ben,1.0\nAda,Cleo,x\n", "csv")
    raise SystemExit("the broken file was accepted")
except ValueError as error:
    reason = str(error)
print("reader error:", reason)
add(
    "rust-networky-io-ioerror",
    "An error names the line that failed",
    box(5, 8, 110, 74, "#19272f", 1, 3, "#2c3b44"),
    text(11, 21, "2 Ada,Ben,1.0", "#d4d7d4", 7),
    text(11, 33, "3 Ada,Cleo,x", INK, 7),
    f'<path d="M56.5 36l2 1.6 2-1.6 2 1.6" stroke="{RED}" stroke-width="1.3" fill="none"/>',
    *(text(11, 49 + 9 * i, row, RED, 6.4) for i, row in enumerate(textwrap.wrap(reason, 25)[:4])),
)
path = nx.shortest_path(nx.Graph(kin), 1, 11)
recipe = (
    wires(houses, kin, opacity=0.35)
    + wires(houses, zip(path, path[1:]), TEAL, 2.4, 1)
    + "".join(dot(q, 4 if i in path else 2.6, TEAL if i in path else MUTED) for i, q in enumerate(houses))
)
add("guide-cookbook", "A shortest path between two families", recipe)
add("guide-recipes", "A shortest path between two families", recipe)

# ---------------------------------------------------------------- networks
# Identifier, title, subtitle, accent, nodes by API slug, and pairs of related nodes.
# A slug that starts with "guide-" opens a page instead of a symbol.
GRAPHS = [
    (
        "core",
        "Core graphs",
        "Networks, datasets, random models and builders",
        TEAL,
        {
            "network": "python-network",
            "dinetwork": "python-dinetwork",
            "from_networkx": "python-from_networkx",
            "karate_club": "python-generators-karate_club",
            "erdos_renyi": "python-generators-erdos_renyi",
            "barabasi_albert": "python-generators-barabasi_albert",
            "watts_strogatz": "python-generators-watts_strogatz",
            "stochastic_block_model": "python-generators-stochastic_block_model",
            "layered_dag": "python-generators-layered_dag",
            "neighbors": "python-network-neighbors",
            "builder": "rust-networky-networkbuilder",
            "rewirer": "rust-networky-edgerewirer",
            "cookbook": "guide-cookbook",
        },
        "network dinetwork, network from_networkx, dinetwork from_networkx, network karate_club, network erdos_renyi, network barabasi_albert, network watts_strogatz, network stochastic_block_model, network neighbors, network builder, network rewirer, dinetwork layered_dag, erdos_renyi watts_strogatz, erdos_renyi stochastic_block_model, cookbook network, cookbook karate_club",
    ),
    (
        "centrality",
        "Centrality",
        "Contacts, distance, brokerage, prestige and influence",
        AMBER,
        {
            "network": "python-network",
            "degree": "python-network-degree",
            "closeness": "python-network-closeness",
            "harmonic": "python-network-harmonic",
            "betweenness": "python-network-betweenness",
            "betweenness_approx": "python-network-betweenness_approx",
            "eigenvector": "python-network-eigenvector",
            "katz": "python-network-katz",
            "pagerank": "python-network-pagerank",
            "collective_influence": "python-network-collective_influence",
            "voterank": "python-network-voterank",
            "forman_ricci": "python-network-forman_ricci",
            "central": "guide-central",
            "disagree": "guide-disagree",
        },
        "network degree, network closeness, network betweenness, network eigenvector, network forman_ricci, degree eigenvector, degree voterank, degree collective_influence, voterank collective_influence, closeness harmonic, closeness betweenness, betweenness betweenness_approx, eigenvector katz, eigenvector pagerank, katz pagerank, central degree, central closeness, central betweenness, disagree degree, disagree closeness",
    ),
    (
        "community",
        "Communities",
        "Leiden groups, cores, components and triangles",
        BLUE,
        {
            "network": "python-network",
            "partition": "python-partition",
            "leiden": "python-network-leiden",
            "modularity": "python-network-modularity",
            "connected_components": "python-network-connected_components",
            "density": "python-network-density",
            "triangles": "python-network-triangles",
            "clustering": "python-network-clustering",
            "transitivity": "python-network-transitivity",
            "core_number": "python-network-core_number",
            "onion_layers": "python-network-onion_layers",
            "objective": "rust-networky-communityobjective",
            "role_assortativity": "rust-networky-role_assortativity",
            "community": "python-layout-community",
        },
        "network leiden, leiden partition, leiden objective, objective modularity, partition modularity, modularity role_assortativity, leiden community, network connected_components, network density, network triangles, triangles clustering, triangles transitivity, clustering transitivity, network core_number, core_number onion_layers",
    ),
    (
        "paths",
        "Paths and flows",
        "Distances, flows, cuts and matchings",
        CORAL,
        {
            "network": "python-network",
            "diameter": "python-network-diameter",
            "average_path_length": "python-network-average_path_length",
            "minimum_cut": "python-network-minimum_cut",
            "maximum_matching": "python-network-maximum_matching",
            "max_weight_matching": "python-network-max_weight_matching",
            "current_flow_betweenness": "python-network-current_flow_betweenness",
            "maximum_flow": "rust-networky-maximum_flow",
            "dinic_max_flow": "rust-networky-dinic_max_flow",
            "edmonds_karp": "rust-networky-edmonds_karp",
            "flownetwork": "rust-networky-flownetwork",
            "min_cost_flow": "rust-networky-min_cost_flow",
            "global_min_cut": "rust-networky-global_min_cut",
            "gomory_hu_tree": "rust-networky-gomory_hu_tree",
        },
        "network diameter, diameter average_path_length, network maximum_flow, maximum_flow minimum_cut, minimum_cut global_min_cut, minimum_cut gomory_hu_tree, global_min_cut gomory_hu_tree, gomory_hu_tree dinic_max_flow, maximum_flow dinic_max_flow, dinic_max_flow edmonds_karp, flownetwork dinic_max_flow, flownetwork edmonds_karp, flownetwork min_cost_flow, network maximum_matching, maximum_matching max_weight_matching, network current_flow_betweenness",
    ),
    (
        "layout",
        "Layouts",
        "Forces, stress, spectra, circles and layers",
        SAGE,
        {
            "network": "python-network",
            "force_atlas2": "python-layout-force_atlas2",
            "fruchterman_reingold": "python-layout-fruchterman_reingold",
            "stress_sgd": "python-layout-stress_sgd",
            "pivot_mds": "python-layout-pivot_mds",
            "multilevel": "python-layout-multilevel",
            "spectral": "python-layout-spectral",
            "circular": "python-layout-circular",
            "radial_tree": "python-layout-radial_tree",
            "sugiyama": "python-layout-sugiyama",
            "community": "python-layout-community",
            "remove_overlaps": "python-layout-remove_overlaps",
            "layout_metrics": "python-layout-layout_metrics",
            "atlas": "guide-atlas",
            "reading": "guide-reading",
        },
        "network force_atlas2, force_atlas2 fruchterman_reingold, network stress_sgd, stress_sgd pivot_mds, stress_sgd multilevel, network spectral, network circular, circular spectral, network radial_tree, radial_tree sugiyama, network community, community remove_overlaps, remove_overlaps layout_metrics, atlas force_atlas2, atlas stress_sgd, atlas circular, reading layout_metrics, reading atlas",
    ),
    (
        "hyper",
        "Hypergraphs",
        "Group events, projections and s-walks",
        PINK,
        {
            "hypergraph": "python-hypergraph",
            "clique_expansion": "python-hypergraph-clique_expansion",
            "line_graph": "python-hypergraph-line_graph",
            "dual": "python-hypergraph-dual",
            "incidence_graph": "python-hypergraph-incidence_graph",
            "s_components": "python-hypergraph-s_components",
            "node_betweenness": "python-hypergraph-node_betweenness",
            "pagerank": "python-hypergraph-pagerank",
            "eigenvector": "python-hypergraph-eigenvector",
            "communities": "python-hypergraph-communities",
            "modularity": "python-hypergraph-modularity",
            "davis": "python-hyper-davis_southern_women",
            "cliques": "guide-cliques",
        },
        "hypergraph clique_expansion, hypergraph line_graph, hypergraph dual, hypergraph incidence_graph, hypergraph s_components, hypergraph pagerank, hypergraph communities, hypergraph davis, dual line_graph, dual clique_expansion, line_graph s_components, s_components node_betweenness, pagerank eigenvector, communities modularity, cliques clique_expansion, cliques hypergraph",
    ),
    (
        "io",
        "Graph files",
        "Readers and writers for 11 file formats",
        MINT,
        {
            "network": "python-network",
            "read": "python-io-read",
            "write": "python-io-write",
            "formats": "python-io-formats",
            "read_file": "rust-networky-io-read_file",
            "graphdata": "rust-networky-io-graphdata",
            "importoptions": "rust-networky-io-importoptions",
            "format": "rust-networky-io-format",
            "read_graphml": "rust-networky-io-read_graphml",
            "read_gml": "rust-networky-io-read_gml",
            "read_csv": "rust-networky-io-read_csv",
            "read_json_nodelink": "rust-networky-io-read_json_nodelink",
            "ioerror": "rust-networky-io-ioerror",
            "recipes": "guide-recipes",
        },
        "read network, write network, read write, read formats, write formats, read read_file, read_file format, read_file graphdata, read_file ioerror, graphdata read_graphml, graphdata read_gml, graphdata read_csv, graphdata read_json_nodelink, graphdata importoptions, graphdata write, importoptions network, recipes read",
    ),
]
STAGE = np.array([1004.0, 660.0])


def rim(count, shift, half, power=3.0):
    """Points at equal distances along a rounded rectangle around the middle of the stage."""
    a = np.linspace(-np.pi / 2, 1.5 * np.pi, 4001)
    curve = np.c_[np.cos(a), np.sin(a)]
    curve = np.sign(curve) * np.abs(curve) ** (2 / power) * half
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    want = ((np.arange(count) + shift) % count) / count * along[-1]
    return np.c_[np.interp(want, along, curve[:, 0]), np.interp(want, along, curve[:, 1])] + STAGE / 2


def cost(p, size, edges):
    """Penalize touching boxes, crossing links, long links and links behind other boxes."""
    i, j = np.triu_indices(len(p), 1)
    gap = (np.abs(p[i] - p[j]) - (size[i] + size[j]) / 2).max(1)
    a, b = p[[e[0] for e in edges]], p[[e[1] for e in edges]]
    t = np.linspace(0, 1, 30)[:, None, None]
    along = a + t * (b - a)
    behind = (np.abs(along[:, :, None] - p) < size / 2).all(3)
    for k, e in enumerate(edges):
        behind[:, k, list(e)] = False
    k, m = np.triu_indices(len(edges), 1)

    def turn(o, u, v):
        return np.sign((u - o)[:, 0] * (v - o)[:, 1] - (u - o)[:, 1] * (v - o)[:, 0])

    cross = (turn(a[k], b[k], a[m]) * turn(a[k], b[k], b[m]) < 0) & (turn(a[m], b[m], a[k]) * turn(a[m], b[m], b[k]) < 0)
    return (
        400 * np.maximum(0, 12 - gap).sum()
        + 90 * cross.sum()
        + 0.25 * np.linalg.norm(a - b, axis=1).sum()
        + 16 * behind.sum()
    )


def place(edges, size, half, power=3.0):
    """Order the nodes with ny.layout.circular and seat them on the rim of the stage."""
    net = graph(edges, len(size))
    best = (np.inf, None)
    for order, start in [("degree", 0), ("spectral", 0), *(("bfs", s) for s in range(len(size)))]:
        ring = np.asarray(ny.layout.circular(net, order=order, start=start))
        seats = np.argsort(np.argsort(np.arctan2(ring[:, 1], ring[:, 0])))
        for turn in range(len(size)):
            for flip in (1, -1):
                for shift in (0, 0.25, 0.5, 0.75):
                    p = rim(len(size), shift, half, power)[(seats * flip + turn) % len(size)]
                    p = np.clip(p, size / 2 + 14, STAGE - size / 2 - 14)
                    value = cost(p, size, edges)
                    if value < best[0]:
                        best = (value, p)
    return best[1]


HERE = Path(__file__).parent
# The page prints these names, so they set the width of each box.
LABEL = {e["slug"]: e["name"] for e in json.loads((HERE / "../../data/api_catalog.json").read_text())["symbols"]}
LABEL |= dict(re.findall(r"'(guide-[\w-]+)': \{\s*name: '([^']+)'", (HERE / "_catalog.ts").read_text()))
LABEL["guide-recipes"] = LABEL["guide-cookbook"]


def arrange(spec):
    nodes, pairs = spec[4:]
    keys = list(nodes)
    edges = [tuple(keys.index(k) for k in pair.split()) for pair in pairs.split(", ")]
    size = np.array([[max(124, 20 + 7.0 * len(LABEL[v])), 118] for v in nodes.values()], float)
    tries = [place(edges, size, np.array([425, 256]), power) for power in (3.0, 4.0, 6.0)]
    return edges, size, min(tries, key=lambda p: cost(p, size, edges))


with ProcessPoolExecutor() as pool:
    arranged = list(pool.map(arrange, GRAPHS))

clusters = []
for (key, title, subtitle, accent, nodes, pairs), (edges, size, p) in zip(GRAPHS, arranged):
    keys = list(nodes)
    missing = [v for v in nodes.values() if v not in thumbs]
    assert not missing, missing
    clusters.append(
        {
            "id": key,
            "title": title,
            "subtitle": subtitle,
            "accent": accent,
            "nodes": [
                {"key": k, "slug": nodes[k], "x": round(x / STAGE[0] * 100, 1), "y": round(y / STAGE[1] * 100, 1)}
                for k, (x, y) in zip(keys, p)
            ],
            "edges": [pair.split() for pair in pairs.split(", ")],
        }
    )
    gaps = [(np.abs(p[i] - p[j]) - (size[i] + size[j]) / 2).max() for i in range(len(p)) for j in range(i)]
    print(f"{key}: {len(keys)} nodes, {len(edges)} links, smallest gap {min(gaps):.0f}px")

links = "core centrality, centrality paths, paths community, community hyper, hyper layout, core io"
names = [c["id"] for c in clusters]
edges = [tuple(names.index(k) for k in pair.split()) for pair in links.split(", ")]
p = place(edges, np.full((7, 2), [210.0, 68.0]), np.array([350, 255]), 2.2)
for cluster, (x, y) in zip(clusters, p):
    cluster["x"], cluster["y"] = round(x / STAGE[0] * 100, 1), round(y / STAGE[1] * 100, 1)

out = Path(__file__).with_suffix(".json")
data = {"clusters": clusters, "links": [pair.split() for pair in links.split(", ")], "thumbs": thumbs}
out.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n")
print(len(thumbs), "pictures,", out.stat().st_size // 1024, "KB")
