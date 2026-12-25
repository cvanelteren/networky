"""Canonical datasets and random network models.

Every random model takes a ``seed`` and returns the same network for the same arguments.
"""

from ._networky import (
    barabasi_albert,
    binary_tree,
    complete_graph,
    directed_scale_free,
    erdos_renyi,
    florentine_families,
    karate_club,
    karate_club_factions,
    layered_dag,
    random_dag,
    ring_lattice,
    square_lattice,
    star_graph,
    stochastic_block_model,
    watts_strogatz,
)

__all__ = [
    "barabasi_albert",
    "binary_tree",
    "complete_graph",
    "directed_scale_free",
    "erdos_renyi",
    "florentine_families",
    "karate_club",
    "karate_club_factions",
    "layered_dag",
    "random_dag",
    "ring_lattice",
    "square_lattice",
    "star_graph",
    "stochastic_block_model",
    "watts_strogatz",
]
