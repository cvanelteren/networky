"""Read and write network files.

``FORMATS`` maps each format name to the file extensions that select it.
"""

from ._networky import read, read_str, write, write_str

FORMATS: dict[str, tuple[str, ...]] = {
    "edgelist": (".edgelist", ".edges", ".el", ".txt"),
    "csv": (".csv",),
    "tsv": (".tsv", ".tab"),
    "adjlist": (".adjlist", ".adj"),
    "graphml": (".graphml", ".xml"),
    "gexf": (".gexf",),
    "gml": (".gml",),
    "pajek": (".net", ".paj", ".pajek"),
    "dot": (".dot", ".gv"),
    "json": (".json",),
    "mtx": (".mtx",),
}

__all__ = ["FORMATS", "read", "read_str", "write", "write_str"]
