"""Three editorial network-science figures for the networky brand, drawn with Plotato.

Run: micromamba run -n ultraplot-dev python brand/generate_editorial_figures.py
Layouts and centralities come from networkx (not from the networky crates).
"""

from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import plotato as plt

HERE = Path(__file__).resolve().parent
SLATE, TEAL, AMBER, TERRA = "#1B2A38", "#1D8A7E", "#E59520", "#C85A32"
PAPER, EDGE, MUTED = "#FAFBF9", "#AEB6BD", "#56636F"
# colour and shape together, so communities survive greyscale and CVD
# Plotato quirk: Figure.suptitle ignores color=, so suptitles stay default black
STYLES = [(TEAL, "o"), (AMBER, "s"), (TERRA, "D")]


def canvas(fig, ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_axis_off()
    ax.set_facecolor(PAPER)


def save(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{suffix}", dpi=300, facecolor=PAPER)
    plt.close(fig)


def draw_edges(ax, G, pos, color=EDGE, lw=0.7):
    for u, v in G.edges():
        ax.plot(*zip(pos[u], pos[v]), color=color, lw=lw, zorder=1)


def draw_nodes(ax, pos, nodes, color, marker="o", size=30):
    xy = np.array([pos[n] for n in nodes])
    ax.scatter(
        xy[:, 0], xy[:, 1], s=size, c=color, marker=marker,
        edgecolors=PAPER, linewidths=0.6, zorder=3,
    )


def unit_box(pos):
    """Centre a layout and scale it isotropically into [-1, 1]^2."""
    xy = np.array(list(pos.values()), dtype=float)
    mid = (xy.max(0) + xy.min(0)) / 2
    half = (xy.max(0) - xy.min(0)).max() / 2
    return {n: (np.asarray(p) - mid) / half for n, p in pos.items()}


def neighbour_agreement(pos, labels, k=5):
    """Mean share of the k nearest layout neighbours that share the node's community."""
    nodes = list(pos)
    xy = np.array([pos[n] for n in nodes])
    lab = np.array([labels[n] for n in nodes])
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    nearest = np.argsort(dist, axis=1, kind="stable")[:, :k]
    return float(np.mean(lab[nearest] == lab[:, None]))


def layout_atlas():
    karate = nx.karate_club_graph()
    karate_labels = {n: int(karate.nodes[n]["club"] != "Mr. Hi") for n in karate}

    sbm = nx.stochastic_block_model(
        [20, 20, 20], [[0.35, 0.02, 0.02], [0.02, 0.35, 0.02], [0.02, 0.02, 0.35]], seed=4
    )
    assert nx.is_connected(sbm)
    sbm_labels = {n: n // 20 for n in sbm}

    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(9.6, 5.6), share=False)
    rows = [(karate, karate_labels, "Karate club"), (sbm, sbm_labels, "3-block SBM")]
    for r, (G, labels, row_name) in enumerate(rows):
        # node order on the circle is random, so block-ordered IDs do not leak communities
        order = list(np.random.default_rng(1).permutation(list(G)))
        layouts = [
            ("Force-directed", nx.spring_layout(G, seed=3, weight=None, iterations=200)),
            ("Spectral", nx.spectral_layout(G, weight=None)),
            ("Stress (Kamada-Kawai)", nx.kamada_kawai_layout(G, weight=None)),
            ("Circular (random order)", nx.circular_layout(nx.Graph({int(n): [] for n in order}))),
        ]
        for c, (title, pos) in enumerate(layouts):
            ax = axes[r, c]
            pos = unit_box({n: pos[n] for n in G})
            draw_edges(ax, G, pos, lw=0.5)
            for k in sorted(set(labels.values())):
                color, marker = STYLES[k]
                draw_nodes(ax, pos, [n for n in G if labels[n] == k], color, marker, 26)
            canvas(fig, ax, (-1.12, 1.12), (-1.32, 1.12))
            ax.set_title(f"({'abcdefgh'[r * 4 + c]}) {title}", fontsize=10, color=SLATE)
            q = neighbour_agreement(pos, labels)
            ax.text(0, -1.27, f"Neighbor agreement ($q$) = {q:.2f}", fontsize=8.5,
                    color=MUTED, ha="center", va="bottom")
            print(f"{row_name:12s} {title:24s} q={q:.3f}")
    fig.suptitle(
        "Layout choice reveals or hides community structure\n"
        "Top row: Zachary karate club (2 factions). Bottom row: stochastic block model (3 blocks)",
        fontsize=11,
    )
    save(fig, "fig_layout_atlas")


def competition_rank(values):
    """1 = most central; equal scores share the best rank."""
    v = {k: round(x, 8) for k, x in values.items()}
    return {k: 1 + sum(y > x for y in v.values()) for k, x in v.items()}


def centrality_disagreement():
    G = nx.florentine_families_graph()
    measures = [
        ("Degree", nx.degree_centrality(G)),
        ("Between-\nness", nx.betweenness_centrality(G)),
        ("Eigen-\nvector", nx.eigenvector_centrality(G, max_iter=1000, tol=1e-12)),
        ("PageRank", nx.pagerank(G, alpha=0.85, tol=1e-12)),
    ]
    ranks = [competition_rank(m) for _, m in measures]
    spread = {n: max(r[n] for r in ranks) - min(r[n] for r in ranks) for n in G}
    order = sorted(G, key=lambda n: (np.mean([r[n] for r in ranks]), n))

    fig, axes = plt.subplots(ncols=2, figsize=(9.6, 5.4), share=False, wratios=(1.05, 1))
    net, table = axes[0], axes[1]

    highlight = {"Medici": AMBER, "Strozzi": TERRA, "Guadagni": TEAL}
    pos = unit_box(nx.kamada_kawai_layout(G))
    draw_edges(net, G, pos, lw=1.1)
    draw_nodes(net, pos, [n for n in G if n not in highlight], SLATE, size=70)
    for name, color in highlight.items():
        draw_nodes(net, pos, [name], color, size=170)
    # hand-placed label offsets (dx, dy, ha) keep names off the edges
    offsets = {
        "Medici": (-0.12, 0.11, "right"), "Strozzi": (0.07, -0.14, "left"),
        "Guadagni": (0.06, 0.13, "left"), "Ridolfi": (-0.09, 0.02, "right"),
        "Tornabuoni": (-0.02, -0.14, "center"), "Albizzi": (-0.09, -0.06, "right"),
        "Barbadori": (-0.1, 0.0, "right"), "Castellani": (-0.08, 0.1, "right"),
        "Peruzzi": (0.08, 0.1, "left"), "Bischeri": (0.1, 0.0, "left"),
        "Salviati": (-0.02, 0.13, "center"), "Pazzi": (0.0, -0.13, "center"),
        "Acciaiuoli": (0.0, -0.13, "center"), "Ginori": (0.0, -0.13, "center"),
        "Lamberteschi": (0.0, -0.13, "center"),
    }
    for n, (dx, dy, ha) in offsets.items():
        net.text(pos[n][0] + dx, pos[n][1] + dy, n, fontsize=8.5, color=SLATE,
                 ha=ha, va="center", zorder=4)
    canvas(fig, net, (-1.4, 1.4), (-1.25, 1.25))
    net.set_title("(a) Florentine marriage ties", fontsize=10, color=SLATE)

    ncol, nrow = len(measures) + 1, len(order)
    for i, name in enumerate(order):
        y = nrow - 1 - i
        for j, r in enumerate(ranks):
            shade = (r[name] - 1) / (nrow - 1)
            # teal (central) fading into paper (peripheral)
            rgb = [(1 - shade) * a + shade * b for a, b in ((0x1D, 0xEE), (0x8A, 0xF1), (0x7E, 0xEF))]
            fill = "#" + "".join(f"{int(round(c)):02X}" for c in rgb)
            table.add_rect((j + 0.03, y + 0.05), 0.94, 0.90, facecolor=fill, edgecolor=fill)
            table.text(j + 0.5, y + 0.5, str(r[name]), fontsize=9, ha="center", va="center",
                       color=PAPER if shade < 0.4 else SLATE, zorder=3)
        big = spread[name] >= 5
        table.text(len(measures) + 0.5, y + 0.5, str(spread[name]), fontsize=9, ha="center",
                   va="center", color=TERRA if big else MUTED, weight="bold" if big else "normal")
        table.text(-0.12, y + 0.5, name, fontsize=9, ha="right", va="center", color=SLATE)
    heads = [m for m, _ in measures] + ["Rank range\n($\\Delta r$)"]
    for j, head in enumerate(heads):
        table.text(j + 0.5, nrow + 0.15, head, fontsize=8.5, ha="center", va="bottom", color=SLATE)
    table.text(ncol / 2 - 1.2, -0.25, "Centrality rank ($r$): 1 = most central, ties share a rank",
               fontsize=8.5, ha="center", va="top", color=MUTED)
    canvas(fig, table, (-2.4, ncol + 0.25), (-1.1, nrow + 1.5))
    table.set_title("(b) Rank under four measures", fontsize=10, color=SLATE)

    fig.suptitle("Medici lead on every measure; below them the rankings diverge",
                 fontsize=11)
    for name in order:
        print(f"{name:13s}", [r[name] for r in ranks], spread[name])
    save(fig, "fig_centrality_disagreement")


def projection(hyperedges):
    """Weighted clique projection: how many hyperedges contain each node pair."""
    out = {}
    for e in hyperedges:
        for pair in combinations(sorted(e), 2):
            out[pair] = out.get(pair, 0) + 1
    return out


TRIANGLE = [(1, 2, 3)]
PAIRS = [(1, 2), (1, 3), (2, 3)]
# Octahedron (antipodes 1-6, 2-5, 3-4): its two alternating face classes.
OCTA_A = [(4, 5, 6), (1, 2, 4), (2, 3, 6), (1, 3, 5)]
OCTA_B = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (3, 5, 6)]


def hypergraph_vs_clique():
    assert projection(TRIANGLE) == projection(PAIRS)
    assert not set(OCTA_A) & set(OCTA_B)
    assert projection(OCTA_A) == projection(OCTA_B) and len(projection(OCTA_A)) == 12
    assert set(projection(OCTA_A).values()) == {1}

    tri = {1: np.array((-0.87, -0.5)), 2: np.array((0.87, -0.5)), 3: np.array((0.0, 1.0))}
    octa = {
        1: np.array((-1.1, -0.64)), 2: np.array((1.1, -0.64)), 3: np.array((0.0, 1.27)),
        4: np.array((0.0, -0.3)), 5: np.array((-0.26, 0.15)), 6: np.array((0.26, 0.15)),
    }

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(9.6, 7.0), share=False)

    def label(ax, pos, gap):
        centre = np.mean(list(pos.values()), axis=0)
        for n, p in pos.items():
            d = (p - centre) / np.linalg.norm(p - centre)
            # inner octahedron nodes: push sideways or down so labels sit clear of edges
            x, y = p + gap * d if np.linalg.norm(p - centre) > 0.6 else p + 0.13 * d
            ax.text(x, y, str(n), fontsize=9, color=SLATE, ha="center", va="center", zorder=5)

    def finish(ax, pos, title, note, gap, edge_color=None):
        draw_nodes(ax, pos, list(pos), SLATE, size=55)
        label(ax, pos, gap)
        ax.set_title(title, fontsize=10, color=SLATE)
        ax.text(0, -1.22, note, fontsize=8.5, color=MUTED, ha="center", va="center")
        canvas(fig, ax, (-1.55, 1.55), (-1.4, 1.65))

    def lines(ax, pos, pairs, color, lw=2.0):
        for u, v in pairs:
            ax.plot(*zip(pos[u], pos[v]), color=color, lw=lw, zorder=2)

    def face(ax, pos, e, color, zorder=1):
        ax.add_polygon([tuple(pos[n]) for n in e], facecolor=color, edgecolor=color,
                       linewidth=1.0, zorder=zorder)

    ax = axes[0, 0]
    face(ax, tri, (1, 2, 3), "#9CCBC5")
    finish(ax, tri, "(a) One 3-body interaction", "hyperedge {1,2,3}", 0.22)
    ax = axes[0, 1]
    lines(ax, tri, PAIRS, AMBER, 3.0)
    finish(ax, tri, "(b) Three pairwise interactions", "edges {1,2}, {1,3}, {2,3}", 0.22)
    ax = axes[0, 2]
    lines(ax, tri, projection(TRIANGLE), SLATE)
    finish(ax, tri, "(c) Clique projection of (a) and (b)", "identical: every pair has weight 1", 0.22)

    ax = axes[1, 0]
    for e in OCTA_A:
        face(ax, octa, e, "#9CCBC5")
    lines(ax, octa, projection(OCTA_A), SLATE, 0.8)
    finish(ax, octa, "(d) 3-uniform hypergraph A", "{4,5,6} {1,2,4} {2,3,6} {1,3,5}", 0.2)

    ax = axes[1, 1]
    # {1,2,3} is the unbounded face of this drawing, so it is shaded outside the big triangle
    ax.add_rect((-1.45, -1.02), 2.9, 2.64, facecolor="#F6D9A8", edgecolor="#F6D9A8", zorder=0)
    face(ax, octa, (1, 2, 3), PAPER, zorder=0.5)
    for e in OCTA_B[1:]:
        face(ax, octa, e, "#F6D9A8")
    lines(ax, octa, projection(OCTA_B), SLATE, 0.8)
    finish(ax, octa, "(e) 3-uniform hypergraph B", "{1,2,3} (outer) {1,4,5} {2,4,6} {3,5,6}", 0.2)

    ax = axes[1, 2]
    lines(ax, octa, projection(OCTA_A), SLATE)
    finish(ax, octa, "(f) Clique projection of A and B", "identical: 12 edges, each of weight 1", 0.2)

    fig.suptitle("Different higher-order structures, the same pairwise graph",
                 fontsize=11)
    save(fig, "fig_hypergraph_vs_clique")


if __name__ == "__main__":
    layout_atlas()
    centrality_disagreement()
    hypergraph_vs_clique()
