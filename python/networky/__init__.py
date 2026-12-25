"""Fast, deterministic graph analysis and layout, backed by Rust.

>>> import networky as ny
>>> karate = ny.karate_club()
>>> karate
Network(node_count=34, edge_count=78, weighted=False)
>>> karate.leiden().count
4
>>> ny.layout.stress_sgd(karate).shape
(34, 2)
"""

from . import generators, hyper, io, layout
from ._convert import from_networkx, to_networkx
from ._networky import DiNetwork, Hypergraph, Network, Partition, __version__
from .generators import (
    barabasi_albert,
    erdos_renyi,
    florentine_families,
    karate_club,
    stochastic_block_model,
    watts_strogatz,
)
from .io import read, write

__all__ = [
    "DiNetwork",
    "Hypergraph",
    "Network",
    "Partition",
    "__version__",
    "barabasi_albert",
    "erdos_renyi",
    "florentine_families",
    "from_networkx",
    "generators",
    "hyper",
    "io",
    "karate_club",
    "layout",
    "read",
    "stochastic_block_model",
    "to_networkx",
    "watts_strogatz",
    "write",
]
