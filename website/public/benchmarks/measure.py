"""Measure public Python calls on identical, already constructed graphs."""

import json
import os
import sys
from statistics import median
from time import perf_counter_ns

for key in (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

import networkx as nx
import numpy as np
import scipy

import networky as ny

SEED = 42
REPEATS = 6
SIZES = (64, 128, 256, 512, 1024)


def measure(n):
    graph = nx.barabasi_albert_graph(n, 3, seed=SEED)
    native = ny.Network(n, list(graph.edges()))
    options = {"alpha": 0.85, "tol": 1e-8, "max_iter": 1000}
    tasks = {
        "PageRank": (
            lambda: native.pagerank(**options),
            lambda: nx.pagerank(graph, weight=None, **options),
        ),
        "Betweenness": (native.betweenness, lambda: nx.betweenness_centrality(graph)),
        "Closeness": (native.closeness, lambda: nx.closeness_centrality(graph)),
        "Triangles": (native.triangles, lambda: nx.triangles(graph)),
        "Core number": (native.core_number, lambda: nx.core_number(graph)),
    }
    for task, calls in tasks.items():
        # One untimed warm-up per library also checks every node by ID.
        actual, expected = (call() for call in calls)
        np.testing.assert_allclose(
            actual, [expected[i] for i in range(n)], rtol=1e-7, atol=1e-10
        )
        samples = [[], []]
        for trial in range(REPEATS):
            for i in (trial % 2, 1 - trial % 2):
                call = calls[i]
                start = perf_counter_ns()
                result = call()
                elapsed = perf_counter_ns() - start
                del result
                samples[i].append(elapsed / 1e6)
        yield {
            "task": task,
            "nodes": n,
            "edges": graph.number_of_edges(),
            "networky": median(samples[0]),
            "networkx": median(samples[1]),
            "samples": {"networky": samples[0], "networkx": samples[1]},
        }


if __name__ == "__main__":
    versions = {
        "python": sys.version.split()[0],
        "networky": ny.__version__,
        "networkx": nx.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    rows = [row for n in SIZES for row in measure(n)]
    print(
        json.dumps(
            {
                "versions": versions,
                "seed": SEED,
                "repeats": REPEATS,
                "unit": "ms",
                "rows": rows,
            },
            indent=2,
        )
    )
