from collections.abc import Iterable, Sequence
from os import PathLike
from typing import Literal, TypeAlias, final

import numpy as np
from numpy.typing import ArrayLike, NDArray

_Floats: TypeAlias = NDArray[np.float64]
_Ids: TypeAlias = NDArray[np.uint32]
_Counts: TypeAlias = NDArray[np.uint64]
_Edges: TypeAlias = ArrayLike | Iterable[tuple[int, int]]
_Order: TypeAlias = Literal["node_id", "degree", "spectral", "bfs"]
_HyperObjective: TypeAlias = Literal["strict", "linear", "majority"]
_Format: TypeAlias = Literal[
    "edgelist",
    "csv",
    "tsv",
    "adjlist",
    "graphml",
    "gexf",
    "gml",
    "pajek",
    "dot",
    "json",
    "mtx",
]

__version__: str

@final
class Network:
    """Undirected simple network with optional edge weights and node labels.

    Nodes are the integers `0` to `node_count - 1`. Edges are stored once with the smaller
    endpoint first, sorted by endpoint pair. Edge arrays follow that order.
    """
    def __new__(
        cls,
        node_count: int,
        edges: _Edges,
        weights: ArrayLike | None = None,
        labels: Sequence[str] | None = None,
    ) -> Network: ...
    @property
    def node_count(self) -> int: ...
    @property
    def edge_count(self) -> int: ...
    @property
    def edges(self) -> _Ids:
        """Edges as an `(m, 2)` array with `u < v` in each row."""
    @property
    def weights(self) -> _Floats | None:
        """Edge weights, or `None` for an unweighted network."""
    @property
    def labels(self) -> list[str] | None:
        """Node labels, or `None` for an unlabelled network."""
    def __len__(self) -> int: ...
    def neighbors(self, node: int) -> _Ids:
        """Neighbours of one node in ascending order."""
    def has_edge(self, u: int, v: int) -> bool: ...
    def with_edge_weights(self, weights: ArrayLike | None) -> Network:
        """Copy with other edge weights, or without weights."""
    def density(self) -> float: ...
    def connected_components(self) -> list[list[int]]:
        """Connected components, ordered by their smallest node."""
    def is_connected(self) -> bool: ...
    def triangles(self) -> _Counts:
        """Number of triangles through each node."""
    def clustering(self) -> _Floats:
        """Local clustering coefficient of each node."""
    def average_clustering(self) -> float: ...
    def transitivity(self) -> float: ...
    def diameter(self) -> int:
        """Longest shortest path. Raises `ValueError` if the network is disconnected."""
    def average_path_length(self) -> float:
        """Mean shortest-path length. Raises `ValueError` if the network is disconnected."""
    def degree(self) -> _Ids:
        """Number of neighbours of each node."""
    def degree_centrality(self) -> _Floats:
        """Degree divided by the number of possible neighbours."""
    def strength(self) -> _Floats:
        """Sum of incident edge weights."""
    def laplacian(self) -> _Floats:
        """Relative drop in Laplacian energy when each node is removed."""
    def effective_size(self) -> _Floats:
        """Burt's effective size of each ego network."""
    def constraint(self) -> _Floats:
        """Burt's constraint of each ego network."""
    def core_number(self) -> _Ids:
        """k-core number of each node."""
    def onion_layers(self) -> _Ids:
        """Onion peeling layer of each node. Isolated nodes are in layer 0."""
    def closeness(self, distance: ArrayLike | None = None) -> _Floats:
        """Closeness with the Wasserman-Faust correction.

        `distance` gives a positive integer length per edge. Without it, edges count one.
        """
    def harmonic(self, distance: ArrayLike | None = None) -> _Floats:
        """Sum of inverse distances to all other nodes."""
    def betweenness(
        self,
        distance: ArrayLike | None = None,
        normalized: bool = True,
        endpoints: bool = False,
    ) -> _Floats:
        """Exact shortest-path betweenness."""
    def betweenness_approx(
        self, epsilon: float = 0.01, delta: float = 0.1, seed: int = 0
    ) -> _Floats:
        """Sampled betweenness (KADABRA) within `epsilon` of the exact normalized score with
        probability at least `1 - delta`.
        """
    def edge_betweenness(self, distance: ArrayLike | None = None) -> _Floats:
        """Normalized shortest-path betweenness of each edge."""
    def load(self) -> _Floats:
        """Newman load centrality."""
    def local_reaching(self) -> _Floats:
        """Share of the network each node can reach, weighted by distance."""
    def eigenvector(
        self, weighted: bool = False, max_iter: int = 1000, tol: float = 1e-6
    ) -> _Floats:
        """Eigenvector centrality with unit Euclidean norm."""
    def pagerank(
        self,
        alpha: float = 0.85,
        weighted: bool = False,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> _Floats:
        """PageRank with damping `alpha`."""
    def katz(
        self,
        alpha: float = 0.1,
        beta: float = 1.0,
        weighted: bool = False,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> _Floats:
        """Katz centrality with unit Euclidean norm. Converges for `alpha` below the inverse
        of the largest adjacency eigenvalue.
        """
    def nonbacktracking(self) -> _Floats:
        """Hashimoto non-backtracking centrality."""
    def subgraph(self) -> _Floats:
        """Subgraph centrality. Limited to 512 nodes."""
    def current_flow_closeness(self) -> _Floats:
        """Current-flow (information) closeness. Needs a connected network of up to 1024 nodes."""
    def current_flow_betweenness(self) -> _Floats:
        """Current-flow betweenness. Needs a connected network of up to 1024 nodes."""
    def voterank(self, limit: int | None = None) -> _Ids:
        """Up to `limit` seed nodes chosen by VoteRank, best first."""
    def collective_influence(self, radius: int = 2) -> _Counts:
        """Morone-Makse collective influence at the given radius."""
    def forman_ricci(self, augmented: bool = False) -> _Floats:
        """Forman-Ricci curvature of each edge, optionally counting triangles."""
    def ollivier_ricci(self, alpha: float = 0.5) -> _Floats:
        """Ollivier-Ricci curvature of each edge with idleness `alpha`."""
    def leiden(
        self,
        resolution: float = 1.0,
        objective: Literal["modularity", "cpm"] = "modularity",
        weighted: bool = False,
        seed: int = 0,
        max_iterations: int = 20,
    ) -> Partition:
        """Leiden communities. `objective` is `"modularity"` or `"cpm"`."""
    def modularity(
        self, membership: ArrayLike, resolution: float = 1.0, weighted: bool = False
    ) -> float:
        """Newman-Girvan modularity of a partition."""
    def minimum_cut(
        self, source: int, sink: int, weighted: bool = False
    ) -> tuple[float, _Ids]:
        """Value of a minimum cut between two nodes, and the nodes on the source side.
        Edge weights act as capacities if `weighted` is set.
        """
    def maximum_matching(self) -> _Ids:
        """Edges of a maximum-cardinality matching as a `(k, 2)` array."""
    def max_weight_matching(self, max_cardinality: bool = False) -> tuple[_Ids, float]:
        """Edges of a maximum-weight matching as a `(k, 2)` array, and its total weight."""

@final
class Partition:
    """Result of community detection."""
    @property
    def membership(self) -> _Ids:
        """Community of each node, numbered by first appearance."""
    @property
    def count(self) -> int:
        """Number of communities."""
    @property
    def quality(self) -> float:
        """Final value of the objective."""
    @property
    def iterations(self) -> int:
        """Number of outer iterations performed."""
    def __len__(self) -> int: ...

@final
class DiNetwork:
    """Directed simple network with optional arc weights and node labels.

    Arcs are sorted by `(source, target)`. Arc arrays follow that order.
    """
    def __new__(
        cls,
        node_count: int,
        edges: _Edges,
        weights: ArrayLike | None = None,
        labels: Sequence[str] | None = None,
    ) -> DiNetwork: ...
    @property
    def node_count(self) -> int: ...
    @property
    def edge_count(self) -> int: ...
    @property
    def edges(self) -> _Ids:
        """Arcs as an `(m, 2)` array of source and target."""
    @property
    def weights(self) -> _Floats | None:
        """Arc weights, or `None` for an unweighted network."""
    @property
    def labels(self) -> list[str] | None:
        """Node labels, or `None` for an unlabelled network."""
    def __len__(self) -> int: ...
    def successors(self, node: int) -> _Ids:
        """Targets of the arcs leaving one node."""
    def predecessors(self, node: int) -> _Ids:
        """Sources of the arcs entering one node."""
    def has_edge(self, u: int, v: int) -> bool: ...
    def to_undirected(self) -> Network:
        """Undirected projection. Weights are dropped, labels are kept."""
    def is_dag(self) -> bool: ...
    def topological_sort(self) -> _Ids | None:
        """Nodes in topological order, or `None` if there is a cycle."""
    def strongly_connected_components(self) -> list[list[int]]: ...
    def weakly_connected_components(self) -> list[list[int]]: ...
    def in_degree(self) -> _Ids: ...
    def out_degree(self) -> _Ids: ...
    def pagerank(
        self,
        alpha: float = 0.85,
        weighted: bool = False,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> _Floats:
        """PageRank with damping `alpha`."""
    def hits(self, max_iter: int = 1000, tol: float = 1e-8) -> tuple[_Floats, _Floats]:
        """HITS hub and authority scores."""
    def katz(
        self, alpha: float = 0.1, beta: float = 1.0, max_iter: int = 1000, tol: float = 1e-6
    ) -> _Floats:
        """Katz centrality over incoming arcs."""
    def betweenness(self) -> _Floats:
        """Normalized shortest-path betweenness."""
    def closeness(self, outward: bool = False) -> _Floats:
        """Closeness over incoming paths, or outgoing paths if `outward` is set."""
    def trophic_levels(self) -> _Floats:
        """Trophic level of each node. Every node must be reachable from a source node."""
    def trophic_incoherence(self) -> float:
        """Trophic incoherence (Johnson et al. 2014). Zero for perfectly layered networks."""

@final
class Hypergraph:
    """Hypergraph: nodes joined by hyperedges of any size."""
    def __new__(
        cls,
        node_count: int,
        hyperedges: Iterable[ArrayLike | Iterable[int]],
        labels: Sequence[str] | None = None,
        edge_labels: Sequence[str] | None = None,
    ) -> Hypergraph: ...
    @staticmethod
    def from_triangles(network: Network) -> Hypergraph:
        """Convert a function to be a static method.

        A static method does not receive an implicit first argument.
        To declare a static method, use this idiom:

             class C:
                 @staticmethod
                 def f(arg1, arg2, argN):
                     ...

        It can be called either on the class (e.g. C.f()) or on an instance
        (e.g. C().f()). Both the class and the instance are ignored, and
        neither is passed implicitly as the first argument to the method.

        Static methods in Python are similar to those found in Java or C++.
        For a more advanced concept, see the classmethod builtin.
        """
    @property
    def node_count(self) -> int: ...
    @property
    def edge_count(self) -> int: ...
    @property
    def hyperedges(self) -> list[list[int]]:
        """Members of every hyperedge, ascending."""
    @property
    def labels(self) -> list[str] | None: ...
    @property
    def edge_labels(self) -> list[str] | None: ...
    def __len__(self) -> int: ...
    def incident_edges(self, node: int) -> _Ids:
        """Hyperedges that contain one node."""
    def s_neighbors(self, edge: int, s: int = 1) -> _Ids:
        """Hyperedges that share at least `s` nodes with one hyperedge."""
    def degree(self) -> _Ids:
        """Number of hyperedges at each node."""
    def edge_sizes(self) -> _Ids:
        """Number of nodes in each hyperedge."""
    def dual(self) -> Hypergraph:
        """Swap the roles of nodes and hyperedges."""
    def clique_expansion(self) -> Network:
        """Network that links nodes sharing a hyperedge, weighted by the number shared."""
    def line_graph(self, s: int = 1) -> Network:
        """Network that links hyperedges sharing at least `s` nodes, weighted by the overlap."""
    def incidence_graph(self) -> Network:
        """Bipartite network of memberships. Hyperedge `e` becomes node `node_count + e`."""
    def s_components(self, s: int = 1) -> list[list[int]]:
        """Groups of hyperedges connected by overlaps of at least `s` nodes."""
    def node_betweenness(self, s: int = 1) -> _Floats:
        """Betweenness of nodes, linked when they share at least `s` hyperedges."""
    def edge_betweenness(self, s: int = 1) -> _Floats:
        """Betweenness of hyperedges, linked when they share at least `s` nodes."""
    def node_closeness(self, s: int = 1) -> _Floats:
        """Closeness of nodes, linked when they share at least `s` hyperedges."""
    def edge_closeness(self, s: int = 1) -> _Floats:
        """Closeness of hyperedges, linked when they share at least `s` nodes."""
    def pagerank(self, alpha: float = 0.85) -> _Floats:
        """Random-walk PageRank with damping `alpha`."""
    def eigenvector(self, kind: Literal["clique", "z", "h"] = "clique") -> _Floats:
        """Eigenvector centrality (Benson 2019). `kind` is `"clique"`, `"z"` or `"h"`. The
        last one needs hyperedges of equal size.
        """
    def nonlinear_centrality(self, alpha: float = 0.5) -> tuple[_Floats, _Floats]:
        """Coupled node and hyperedge centrality (Tudisco and Higham 2021), log-exp regime."""
    def communities(
        self, objective: _HyperObjective = "linear", seed: int = 0, max_iterations: int = 20
    ) -> Partition:
        """Communities that maximize hypergraph modularity (Kaminski et al. 2019).

        `"strict"` counts hyperedges that lie inside one community. `"majority"` counts
        those with more than half their nodes in one. `"linear"` weighs them by that share.
        """
    def modularity(
        self, membership: ArrayLike, objective: _HyperObjective = "linear"
    ) -> float:
        """Hypergraph modularity of a partition. See `communities` for `objective`."""
    def forman_curvature(self) -> _Floats:
        """Forman curvature of each hyperedge."""

def karate_club() -> Network:
    """Zachary's karate club: 34 members and 78 ties."""

def karate_club_factions() -> _Ids:
    """Faction of each karate club member after the split, 0 or 1."""

def florentine_families() -> Network:
    """Marriage ties among 15 Renaissance Florentine families, labelled by name."""

def erdos_renyi(node_count: int, p: float, *, seed: int = 0) -> Network:
    """Erdos-Renyi network: each pair is linked with probability `p`."""

def watts_strogatz(node_count: int, degree: int, p: float, *, seed: int = 0) -> Network:
    """Watts-Strogatz small world: a ring where each node has `degree` neighbours and each
    edge is rewired with probability `p`.
    """

def barabasi_albert(node_count: int, links: int, *, seed: int = 0) -> Network:
    """Barabasi-Albert preferential attachment with `links` edges per new node."""

def stochastic_block_model(
    sizes: Sequence[int], p_in: float, p_out: float, *, seed: int = 0
) -> tuple[Network, _Ids]:
    """Planted blocks with link probability `p_in` inside and `p_out` between them.
    Returns the network and the block of each node.
    """

def ring_lattice(node_count: int, degree: int) -> Network:
    """Ring where each node links to its `degree` nearest neighbours. `degree` must be even."""

def square_lattice(node_count: int) -> Network:
    """Square grid with `ceil(sqrt(node_count))` columns."""

def binary_tree(node_count: int) -> Network:
    """Binary tree in heap order, rooted at node 0."""

def star_graph(node_count: int) -> Network:
    """Star with node 0 at the centre."""

def complete_graph(node_count: int) -> Network:
    """Every pair of nodes linked."""

def random_dag(node_count: int, p: float, *, seed: int = 0) -> DiNetwork:
    """Directed acyclic network where each arc `u -> v` with `u < v` has probability `p`."""

def layered_dag(layers: Sequence[int], p: float, *, seed: int = 0) -> DiNetwork:
    """Directed acyclic network with arcs between consecutive layers."""

def directed_scale_free(
    node_count: int,
    *,
    alpha: float = 0.41,
    beta: float = 0.54,
    gamma: float = 0.05,
    seed: int = 0,
) -> DiNetwork:
    """Directed scale-free network (Bollobas et al. 2003). The three probabilities sum to one."""

def davis_southern_women() -> Hypergraph:
    """Attendance of 18 women at 14 social events (Davis et al. 1941)."""

def random_uniform_hypergraph(
    node_count: int, edge_count: int, edge_size: int, *, seed: int = 0
) -> Hypergraph:
    """Distinct random hyperedges, all of size `edge_size`."""

def planted_hypergraph(
    blocks: int,
    block_size: int,
    edge_size: int,
    edges_in: int,
    edges_out: int,
    *,
    seed: int = 0,
) -> Hypergraph:
    """Equal blocks with `edges_in` hyperedges inside each and `edges_out` spanning blocks."""

def random_simplicial_complex(
    node_count: int, p_edge: float, p_triangle: float, *, seed: int = 0
) -> Hypergraph:
    """Random edges with probability `p_edge`, and filled triangles with probability
    `p_triangle`.
    """

def read(
    path: str | PathLike[str],
    format: _Format | None = None,
    *,
    drop_self_loops: bool = False,
    deduplicate: bool = False,
) -> Network | DiNetwork:
    """Read a network file. The format follows from the extension unless given.

    Directed files give a `DiNetwork`, others a `Network`. Weights and node names are
    kept. Other attributes are not. Self-loops and duplicate edges raise `ValueError`
    unless the matching option is set.
    """

def read_str(
    text: str, format: _Format, *, drop_self_loops: bool = False, deduplicate: bool = False
) -> Network | DiNetwork:
    """Read a network from text. See `read`."""

def write(
    network: Network | DiNetwork, path: str | PathLike[str], format: _Format | None = None
) -> None:
    """Write a network file. The format follows from the extension unless given."""

def write_str(network: Network | DiNetwork, format: _Format) -> str:
    """Serialize a network to text."""

def force_atlas2(
    network: Network,
    *,
    iterations: int = 200,
    gravity: float = 1.0,
    scaling_ratio: float = 2.0,
    lin_log: bool = False,
    strong_gravity: bool = False,
    barnes_hut_theta: float = 0.8,
    seed: int = 42,
    initial: ArrayLike | None = None,
) -> _Floats:
    """ForceAtlas2 in 2D (Jacomy et al. 2014) with Barnes-Hut repulsion."""

def force_atlas2_3d(
    network: Network,
    *,
    iterations: int = 200,
    gravity: float = 1.0,
    scaling_ratio: float = 2.0,
    lin_log: bool = False,
    strong_gravity: bool = False,
    barnes_hut_theta: float = 0.8,
    seed: int = 42,
) -> _Floats:
    """ForceAtlas2 in 3D."""

def fruchterman_reingold(
    network: Network,
    *,
    iterations: int = 100,
    optimal_distance_scale: float = 1.0,
    barnes_hut_theta: float = 0.8,
    component_padding: float = 0.25,
    seed: int = 42,
) -> _Floats:
    """Fruchterman-Reingold spring layout in 2D."""

def fruchterman_reingold_3d(
    network: Network,
    *,
    iterations: int = 100,
    optimal_distance_scale: float = 1.0,
    barnes_hut_theta: float = 0.8,
    component_padding: float = 0.25,
    seed: int = 42,
) -> _Floats:
    """Fruchterman-Reingold spring layout in 3D."""

def multilevel(
    network: Network,
    *,
    min_coarse_nodes: int = 48,
    max_levels: int = 14,
    refine_iterations: int = 45,
    gravity: float = 0.4,
    seed: int = 42,
) -> _Floats:
    """Coarsen, lay out the coarse network by stress, then refine level by level."""

def stress_sgd(
    network: Network,
    *,
    iterations: int = 30,
    eps: float = 0.1,
    exact_threshold: int = 2000,
    sparse_pivots: int = 50,
    component_padding: float = 1.5,
    seed: int = 42,
    initial: ArrayLike | None = None,
) -> _Floats:
    """Stress minimization by stochastic gradient descent in 2D (Zheng et al. 2019).

    Components above `exact_threshold` nodes use `sparse_pivots` landmarks.
    """

def stress_sgd_3d(
    network: Network,
    *,
    iterations: int = 30,
    eps: float = 0.1,
    exact_threshold: int = 2000,
    sparse_pivots: int = 50,
    component_padding: float = 1.5,
    seed: int = 42,
) -> _Floats:
    """Stress minimization by stochastic gradient descent in 3D."""

def pivot_mds(
    network: Network, *, pivots: int = 50, component_padding: float = 1.5, seed: int = 42
) -> _Floats:
    """PivotMDS in 2D (Brandes and Pich 2007)."""

def pivot_mds_3d(
    network: Network, *, pivots: int = 50, component_padding: float = 1.5, seed: int = 42
) -> _Floats:
    """PivotMDS in 3D."""

def spectral(
    network: Network,
    *,
    max_iterations: int = 400,
    component_padding: float = 0.5,
    seed: int = 42,
) -> _Floats:
    """Normalized Laplacian eigenvector layout in 2D."""

def spectral_3d(
    network: Network,
    *,
    max_iterations: int = 400,
    component_padding: float = 0.5,
    seed: int = 42,
) -> _Floats:
    """Normalized Laplacian eigenvector layout in 3D."""

def community(
    network: Network,
    *,
    resolution: float = 1.0,
    polish_iterations: int = 40,
    community_padding: float = 1.5,
    seed: int = 42,
) -> _Floats:
    """Place Leiden communities first, then the nodes inside them."""

def community_ring(
    network: Network, *, total_gap_fraction: float = 0.14, radius: float = 1.0
) -> _Floats:
    """Leiden communities as arcs of one circle."""

def circular(network: Network, *, order: _Order = "node_id", start: int = 0) -> _Floats:
    """Nodes on a circle, ordered by `"node_id"`, `"degree"`, `"spectral"` or `"bfs"`.
    `start` is the first node of a `"bfs"` order.
    """

def spiral(network: Network, *, order: _Order = "node_id", start: int = 0) -> _Floats:
    """Nodes on a spiral. See `circular` for `order` and `start`."""

def arc(network: Network, *, order: _Order = "node_id", start: int = 0) -> _Floats:
    """Nodes on a line, for arc diagrams. See `circular` for `order` and `start`."""

def concentric(
    network: Network,
    scores: ArrayLike,
    *,
    rings: int = 6,
    inner_radius: float = 0.45,
    ring_spacing: float = 0.55,
) -> _Floats:
    """Concentric rings with the highest scores in the middle."""

def onion_shell(
    network: Network,
    *,
    inner_radius: float = 0.8,
    ring_spacing: float = 1.0,
    order_by_inner_neighbors: bool = True,
) -> _Floats:
    """Rings of k-core and onion layers with the densest core in the middle."""

def hive_plot(
    network: Network, scores: ArrayLike, *, axes: ArrayLike | None = None
) -> _Floats:
    """Three-axis hive plot. `scores` order the nodes along an axis. `axes` assigns each node
    to axis 0, 1 or 2 and is chosen automatically if omitted.
    """

def radial_tree(network: Network, root: int = 0) -> _Floats:
    """Breadth-first tree in concentric levels around `root`."""

def hyperbolic_poincare(network: Network, root: int = 0) -> _Floats:
    """Breadth-first tree around `root` embedded in the Poincare disk."""

def bipartite(
    network: Network,
    *,
    column_spacing: float = 2.2,
    node_spacing: float = 1.0,
    sweeps: int = 14,
) -> _Floats:
    """The two sides of a bipartite network in two columns. Other networks are split by
    Leiden community parity.
    """

def multipartite(
    network: Network,
    membership: ArrayLike,
    *,
    column_spacing: float = 2.2,
    node_spacing: float = 1.0,
    sweeps: int = 14,
) -> _Floats:
    """One column per group, with barycenter sweeps to reduce crossings."""

def sugiyama(
    network: DiNetwork,
    *,
    layer_spacing: float = 1.5,
    node_spacing: float = 1.0,
    crossing_sweeps: int = 24,
    max_width: int | None = None,
    top_to_bottom: bool = True,
) -> SugiyamaLayout:
    """Sugiyama layered layout. `max_width` bounds the nodes per layer (Coffman-Graham)."""

def layout_metrics(network: Network, positions: ArrayLike) -> LayoutMetrics:
    """Measure the quality of an `(n, 2)` layout."""

def remove_overlaps(
    positions: ArrayLike, radii: ArrayLike, *, padding: float = 0.0, max_iter: int = 100
) -> _Floats:
    """Copy of an `(n, 2)` layout with overlapping discs pushed apart."""

@final
class SugiyamaLayout:
    """Layered drawing of a directed network."""
    @property
    def positions(self) -> _Floats:
        """Node coordinates as an `(n, 2)` array."""
    @property
    def layers(self) -> list[int]:
        """Layer of each node."""
    @property
    def edge_routes(self) -> list[_Floats]:
        """Polyline of each edge as a `(k, 2)` array, in edge order."""
    @property
    def reversed_edges(self) -> list[int]:
        """Indices of edges reversed to break cycles."""
    @property
    def crossings(self) -> int:
        """Crossings between adjacent layers."""

@final
class LayoutMetrics:
    """Quality of a 2D layout."""
    @property
    def normalized_stress(self) -> float:
        """Normalized stress in `[0, 1]`. Lower is better."""
    @property
    def edge_length_mean(self) -> float: ...
    @property
    def edge_length_cv(self) -> float:
        """Standard deviation of edge length divided by its mean."""
    @property
    def edge_crossings(self) -> int:
        """Proper crossings between edges without a shared node."""
    @property
    def min_node_distance(self) -> float: ...
    @property
    def aspect_ratio(self) -> float:
        """Longer side of the bounding box divided by the shorter."""
