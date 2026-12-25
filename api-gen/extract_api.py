#!/usr/bin/env python3
"""Build `api_catalog.json` from the networky source tree.

    python extract_api.py /path/to/crates              # rebuild the catalog
    python extract_api.py /path/to/crates --run-examples  # also run every example

The Rust side is parsed from source. The Python side is read
from the stub and the PyO3 crate next to it. The output has
no timestamps or absolute paths, so equal sources give equal bytes.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

import curated
import examples
import python_specs
from python_source import PythonPackage
from rust_source import IDENT, Crate, fn_parts, feature_of, impl_target, split_top, squash

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "crates"
SCHEMA_VERSION = 1

# Package names per canonical crate. The core package is `networky-rs` on
# crates.io; its library name is `networky` everywhere.
CRATES = {
    "networky": ("networky", "networky-rs"),
    "networky-io": ("networky-io",),
    "networky-layout": ("networky-layout",),
    "networky-hyper": ("networky-hyper",),
}

DOMAINS = [
    ("core", "Core graphs and types", "Networks, builders, directed graphs, generators and sparse products."),
    ("centrality", "Centrality and metrics", "Degree, paths, spectra, electrical flow, influence and curvature."),
    ("community", "Communities and structure", "Leiden, components, cores, matchings, flows and mixing."),
    ("layout", "Layouts", "2D and 3D layouts, their options, and quality metrics."),
    ("hyper", "Higher-order hypergraphs", "Incidence, s-walks, spectral scores, projections and communities."),
    ("io", "Graph I/O", "Readers and writers for every supported format."),
]

# (path pattern below src/, domain, group). First match wins.
FILE_GROUPS = {
    "networky": [
        (r"lib\.rs", "core", "Networks"),
        (r"directed/mod\.rs", "core", "Directed networks"),
        (r"directed/builder\.rs", "core", "Builders"),
        (r"centrality/(mod|local)\.rs", "centrality", "Degree and local measures"),
        (r"centrality/(distance|incremental)\.rs", "centrality", "Distance"),
        (r"centrality/(paths/.*|kadabra|sampled|parallel_paths)(\.rs)?", "centrality", "Betweenness and paths"),
        (r"centrality/(iterative|spectral|nonbacktracking).*", "centrality", "Spectral"),
        (r"centrality/flow\.rs", "centrality", "Electrical flow"),
        (r"centrality/walks.*", "centrality", "Walks"),
        (r"centrality/(reaching|group)\.rs", "centrality", "Groups and reach"),
        (r"centrality/influence\.rs", "centrality", "Influence and dismantling"),
        (r"centrality/curvature\.rs", "centrality", "Curvature"),
        (r"centrality/social\.rs", "centrality", "Social structure"),
        (r"directed/centrality/.*", "centrality", "Directed measures"),
        (r"directed/structure\.rs", "community", "Components and order"),
        (r"(directed/)?generators\.rs", "core", "Generators"),
        (r"community\.rs", "community", "Community detection"),
        (r"matching/.*", "community", "Matchings"),
        (r"maxflow/.*", "community", "Flows and cuts"),
        (r"mixing\.rs", "community", "Role mixing"),
        (r"structure\.rs", "community", "Clustering and distances"),
        (r"datasets\.rs", "core", "Datasets"),
        (r"multiply\.rs", "core", "Sparse products"),
        (r"builder\.rs", "core", "Builders"),
    ],
    "networky-io": [
        (r"lib\.rs", "io", "All formats"), (r"(model|error)\.rs", "io", "Graph data"),
        (r"adjlist\.rs", "io", "Adjacency list"), (r"edgelist\.rs", "io", "Edge list"), (r"csv\.rs", "io", "CSV and TSV"),
        (r"dot\.rs", "io", "Graphviz DOT"), (r"gexf\.rs", "io", "GEXF"), (r"gml\.rs", "io", "GML"), (r"graphml\.rs", "io", "GraphML"),
        (r"json_nodelink\.rs", "io", "JSON node-link"), (r"mtx\.rs", "io", "Matrix Market"), (r"pajek\.rs", "io", "Pajek"),
    ],
    "networky-layout": [
        (r"force\.rs", "layout", "Force-directed"), (r"mds/.*", "layout", "Stress and MDS"), (r"spectral\.rs", "layout", "Spectral layouts"),
        (r"extra/multilevel\.rs", "layout", "Multilevel"), (r"extra/community_layouts\.rs", "layout", "Groups and columns"),
        (r"(extra/geometric|structured)\.rs", "layout", "Circles, rings and trees"), (r"sugiyama\.rs", "layout", "Hierarchies"),
        (r"metrics/.*", "layout", "Quality and overlap"), (r"geometry\.rs", "layout", "Points and results"),
        (r"barnes_hut\.rs", "layout", "Barnes-Hut trees"), (r"rng\.rs", "layout", "Seeds and random numbers"),
    ],
    "networky-hyper": [
        (r"lib\.rs", "hyper", "Hypergraphs"), (r"builder\.rs", "hyper", "Builders"), (r"projections\.rs", "hyper", "Projections"),
        (r"swalks\.rs", "hyper", "s-walks"), (r"spectral/.*", "hyper", "Spectral scores"), (r"community\.rs", "hyper", "Communities"),
        (r"curvature\.rs", "hyper", "Curvature"), (r"generators\.rs", "hyper", "Generators and summaries"), (r"datasets\.rs", "hyper", "Datasets"),
    ],
}
# Single symbols that belong to another group than their file.
GROUP_OVERRIDES = {
    "Centrality": ("centrality", "Traits"), "ParallelCentrality": ("centrality", "Traits"), "DiCentrality": ("centrality", "Traits"),
    "core_number": ("community", "Cores"), "onion_decomposition": ("community", "Cores"), "OnionDecomposition": ("community", "Cores"),
    "community_layout": ("layout", "Groups and columns"), "CommunityLayoutOptions": ("layout", "Groups and columns"),
    "EdgeRewirer": ("core", "Rewiring"), "sorted_intersection_len": ("hyper", "Projections"),
}
PY_GROUPS = {"": ("core", "Networks"), "generators": ("core", "Generators"), "io": ("io", "All formats"),
             "layout": ("layout", "Quality and overlap"), "hyper": ("hyper", "Generators and summaries")}
PY_OVERRIDES = {
    "DiNetwork": ("core", "Directed networks"), "Partition": ("community", "Community detection"),
    "Hypergraph": ("hyper", "Hypergraphs"), "SugiyamaLayout": ("layout", "Hierarchies"),
}
# Result classes whose fields are read straight from a Rust struct.
PY_MIRRORS = {"Partition": "CommunityPartition", "LayoutMetrics": "LayoutMetrics", "SugiyamaLayout": "SugiyamaLayout"}
GUIDES = {
    "layout": [("/layouts/", "Layout Atlas"), ("/insights/layouts-and-illusions/", "Layouts and illusions")],
    "centrality": [("/insights/centrality-disagreement/", "When centralities disagree")],
    "hyper": [("/insights/hypergraphs-beyond-cliques/", "Hypergraphs beyond cliques")],
    None: [("/insights/", "Insights"), ("/cookbook/", "Cookbook")],
}
LANG_LABEL = {"rust": "Rust", "python": "Python"}
TYPE_KINDS = ("struct", "enum", "trait")
DOTS = str.maketrans({"\u00b7": "*", "\u2022": "-", "\u25cf": "-", "\u2219": "*", "\u22c5": "*"})


class ExtractError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Documentation text


class Linker:
    """Resolve intra-doc links to page slugs."""

    def __init__(self) -> None:
        self.by_symbol: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
        self.unresolved: Counter[str] = Counter()

    def add(self, lang: str, crate: str, symbol: str, slug: str) -> None:
        self.by_symbol[lang, symbol].setdefault(crate, slug)

    def find(self, lang: str, crate: str, name: str, owner: str = "") -> str:
        name = re.sub(r"\(\)$|<.*>$", "", name.strip().strip("`"))
        sep = "." if lang == "python" else "::"
        parts = [p for p in re.split(r"::|\.", name) if p not in ("crate", "self", "super")]
        if parts and parts[0] == "Self" and owner:
            parts[0] = owner
        tries = [sep.join(parts[i:]) for i in range(len(parts))]
        if owner and len(parts) == 1:
            tries.append(f"{owner}{sep}{parts[0]}")
        for t in tries:
            hits = self.by_symbol.get((lang, t))
            if hits:
                return hits.get(crate) or next(iter(hits.values()))
        return ""


def inline(text: str, link) -> str:
    """Render inline markdown to HTML. `link(name)` returns a slug or ''."""
    slots: list[str] = []

    def keep(markup: str) -> str:
        slots.append(markup)
        return f"\x00{len(slots) - 1}\x00"

    def anchor(label: str, target: str) -> str:
        label = re.sub(r"\b(?:crate|Self)::(?=\w)", "", label.strip())
        code = label.startswith("`") or bool(re.fullmatch(rf"(?:{IDENT}(?:::|\.))*{IDENT}", label))
        shown = html.escape(label.strip("`"), quote=False)
        shown = f"<code>{shown}</code>" if code else shown
        if re.match(r"https?://", target):
            return keep(f'<a href="{html.escape(target)}">{shown}</a>')
        slug = link(target)
        return keep(f'<a href="/api/{slug}/">{shown}</a>' if slug else shown)

    text = re.sub(r"\[([^\]\[]+)\]\((https?://[^)]+|[\w:.`]+)\)", lambda m: anchor(m[1], m[2]), text)
    text = re.sub(r"(?<![\w`])\[(`[^`\]]+`|[A-Za-z_][\w:]*)\]", lambda m: anchor(m[1], m[1]), text)

    def code(m):
        slug = link(m[1]) if re.fullmatch(r"[\w:.]+(\(\))?", m[1]) else ""
        body = f"<code>{html.escape(m[1], quote=False)}</code>"
        return keep(f'<a href="/api/{slug}/">{body}</a>' if slug else body)

    text = re.sub(r"`([^`]+)`", code, text)
    text = re.sub(r"\$([^$]+)\$", lambda m: keep(f"<code>{html.escape(detex(m[1]), quote=False)}</code>"), text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"<em>\1</em>", text)
    while "\x00" in text:
        text = re.sub(r"\x00(\d+)\x00", lambda m: slots[int(m[1])], text)
    return text


def detex(text: str) -> str:
    for a, b in ((r"\\mathbb\{H\}", "H"), (r"\\epsilon", "epsilon"), (r"\\delta", "delta"), (r"\\", "")):
        text = re.sub(a, b, text)
    return text


def plain(text: str) -> str:
    text = re.sub(r"\b(?:crate|Self)::(?=\w)", "", text)
    text = re.sub(r"\[([^\]\[]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[(`[^`\]]+`|[A-Za-z_][\w:]*)\]", r"\1", text)
    text = re.sub(r"\$([^$]+)\$", lambda m: detex(m[1]), text)
    return re.sub(r"\*\*([^*]+)\*\*", r"\1", text).replace("`", "").replace("\n", " ").strip()


def blocks(docs: str) -> list[str]:
    """Split doc text into paragraphs, lists and headings. Drop code fences."""
    docs = re.sub(r"(?ms)^\s*```.*?^\s*```\s*$", "", docs)
    docs = re.sub(r"(?ms)::\n\n((?: {4}.*\n?|\n)+)", ".\n\n", docs)
    return [b.strip("\n") for b in re.split(r"\n\s*\n", docs) if b.strip()]


def render(docs: str, link) -> str:
    out = []
    for block in blocks(docs):
        lines = block.splitlines()
        if m := re.match(r"#+\s+(.*)", lines[0]):
            out.append(f"<h3>{inline(m[1], link)}</h3>")
            lines = lines[1:]
        para: list[str] = []
        listing: list[str] = []
        ordered = False
        for ln in lines:
            if m := re.match(r"\s*(?:[-*]|(\d+)\.)\s+(.*)", ln):
                ordered = ordered or bool(m[1])
                listing.append(m[2])
            elif listing and ln.startswith((" ", "\t")):
                listing[-1] += " " + ln.strip()
            elif listing:
                listing[-1] += " " + ln.strip()
            else:
                para.append(ln.strip())
        if para:
            out.append(f"<p>{inline(' '.join(para), link)}</p>")
        if listing:
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x, link)}</li>" for x in listing) + f"</{tag}>")
    return "\n".join(out)


def summary(docs: str) -> str:
    """First sentence of the first paragraph, as plain text."""
    first = blocks(docs)
    if not first:
        return ""
    lines = []
    for ln in first[0].splitlines():
        if re.match(r"\s*(?:[-*]|\d+\.)\s", ln) or ln.startswith("#"):
            break
        lines.append(ln)
    text = " ".join(lines).strip()
    end = next((m.end(1) for m in re.finditer(r"([.:])(?=\s+[A-Z`(\[]|$)", text)
                if not re.search(r"\b(e\.g|i\.e|et al|vs|Sci|Rep|No|[A-Z])\.$", text[: m.end(1)])), len(text))
    text = plain(text[:end])
    text = re.sub(r":$", ".", text.strip())
    return text if text.endswith((".", "?", "!")) else text + "."


# --------------------------------------------------------------------------
# Signatures


def pretty_fn(header: str, width: int = 84) -> str:
    """Break a long function header over lines, the way rustfmt does."""
    header = header.replace("mut self", "\x02self") if "&" not in header.split(")")[0] else header
    header = re.sub(r"(?<=[(, ])mut (?=\w+:)", "", header).replace("\x02self", "mut self")
    parts = fn_parts(header)
    if len(header) <= width and not parts["where"]:
        return header
    start = header.index("(", re.search(r"\bfn \w+", header).end() + len(parts["generics"]))
    args = ([parts["receiver"]] if parts["receiver"] else []) + [f"{p['name']}: {p['type']}" for p in parts["params"]]
    ret = f" -> {parts['returns']}" if parts["returns"] else ""
    one = f"{header[:start]}({', '.join(args)}){ret}"
    text = one if len(one) <= width else header[:start] + "(\n" + "".join(f"    {a},\n" for a in args) + f"){ret}"
    if parts["where"]:
        text += "\nwhere\n" + "".join(f"    {w},\n" for w in split_top(parts["where"]))
    return text.rstrip()


def type_signature(item, header: str) -> str:
    if item.kind == "enum":
        rows = []
        for f in item.fields:
            ty = squash(f["type"])
            ty = re.sub(r"^\{ (.*?),? \}$", r"{ \1 }", ty)
            rows.append(f"    {f['name']}{' ' if ty.startswith('{') else ''}{ty},")
        return f"{header} {{\n" + "\n".join(rows) + "\n}"
    if item.kind == "struct":
        rows = [f"    pub {f['name']}: {f['type']}," for f in item.fields if f["public"]]
        if any(not f["public"] for f in item.fields):
            rows.append("    // private fields")
        return f"{header} {{\n" + "\n".join(rows) + "\n}"
    return header


def pretty_py(name: str, params: list[dict], returns: str, kind: str) -> str:
    if kind == "property":
        return f"{name}: {returns}"
    args, starred = [], False
    for p in params:
        if p["mode"] == "kw" and not starred:
            args.append("*")
            starred = True
        if p["mode"] == "*":
            starred = True
        prefix = p["mode"] if p["mode"] in ("*", "**") else ""
        ann = f": {p['type']}" if p["type"] else ""
        default = (f" = {p['default']}" if ann else f"={p['default']}") if p["default"] else ""
        args.append(f"{prefix}{p['name']}{ann}{default}")
    ret = f" -> {returns}" if returns else ""
    one = f"{name}({', '.join(args)}){ret}"
    return one if len(one) <= 84 else f"{name}(\n" + "".join(f"    {a},\n" for a in args) + f"){ret}"


# --------------------------------------------------------------------------
# Tables


def param_doc(symbol: str, owner: str, name: str, ty: str, used: set[str], lang: str = "rust") -> str:
    if lang == "python":
        for key in (f"{symbol}.{name}", name):
            if key in curated.PY_PARAMS:
                used.add(f"py:{key}")
                return curated.PY_PARAMS[key]
        raise ExtractError(f"no description for Python parameter `{name}` of {symbol}")
    bare = symbol.split("::")[-1] if "::" in symbol and owner.endswith("Centrality") else symbol
    for key in (f"{symbol}.{name}", f"{bare}.{name}"):
        if key in curated.PARAMS:
            used.add(key)
            return curated.PARAMS[key]
    best = ""
    for key in curated.PARAMS:
        n, _, prefix = key.partition("|")
        if n == name and prefix and ty.startswith(prefix) and len(key) > len(best):
            best = key
    key = best or name
    if key not in curated.PARAMS:
        raise ExtractError(f"no description for parameter `{name}: {ty}` of {symbol}")
    used.add(key)
    return curated.PARAMS[key]


EDGE_RESULTS = re.compile(
    r"^(directed_)?edge_|^forman_ricci(_augmented)?$|^ollivier_ricci$|^trophic_differences|^dispersions$|^edge_weights$"
    r"|^(forman|ollivier)_curvature$|^(augmented_)?hyper_forman_curvature$")


def return_doc(name: str, owner: str, ok: str, lang: str, first_sentence: str) -> str:
    """Describe a return value from its type and the kind of measure."""
    hyper = owner == "Hypergraph" or "hyper" in name or name.startswith(("edge_s_", "node_s_"))
    per_edge = EDGE_RESULTS.search(name) or name == "edge_betweenness_subset"
    if ok in ("Vec<f64>", "Vec<u32>", "Vec<u64>", "list[float]", "list[int]"):
        if name in ("neighbors", "out_neighbors", "in_neighbors", "edge_members", "incident_edges", "s_neighbors_edge", "csr_neighbor_nodes",
                    "ancestors", "descendants", "voterank", "rank", "collective_influence_dismantle", "into_roles", "as_flat_f64"):
            return {"rank": "Node IDs, best score first.", "voterank": "Selected node IDs, in order of selection.",
                    "collective_influence_dismantle": "Node IDs in the order of removal.", "into_roles": "Role of each node.",
                    "as_flat_f64": "All coordinates in one flat list.", "csr_neighbor_nodes": "Neighbour IDs of all nodes, row after row."
                    }.get(name, "IDs in ascending order.")
        if per_edge:
            order = "hyperedge ID" if hyper else "`edges()` order" if lang == "python" else "`endpoints()` order"
            return f"One value per {'hyperedge' if hyper else 'edge'}, in {order}."
        return "One value per node, indexed by node ID."
    fixed = {
        "Self": "The new value.", "bool": "`true` when the condition holds.", "()": "Nothing on success.", "None": "Nothing.",
        "usize": "A count.", "int": "A count.", "String": "The text.", "str": "The text.",
        "Vec<Vec<u32>>": "One sorted list of IDs per component.", "list[list[int]]": "One sorted list of IDs per component.",
        "GraphData": "The parsed graph with names and attributes.", "Layout2D": "One 2D point per node, plus convergence information.",
        "Layout3D": "One 3D point per node, plus convergence information.", "SugiyamaLayout": "Coordinates, layers and routed edges.",
        "NDArray[np.float64]": f"Array of shape `(n, {3 if name.endswith('3d') else 2})`, one row per node.",
        "(Matching, f64)": "The matching and its total weight.", "Option<Vec<bool>>": "One colour per node, or `None`.",
    }
    if name in ("next_u64", "next_u32", "next_f64", "next_signed", "next_usize"):
        return "The next number in the sequence."
    if name in ("topology_id",):
        return "An opaque identifier. Compare it only with other live graphs."
    if name in ("bounds",):
        return "The lowest and highest corner."
    if name in ("remove_overlaps",) and ok == "usize":
        return "Number of passes used."
    if name in ("add_hyperedge", "add_hyperedge_with"):
        return "ID of the new hyperedge."
    if ok == "bool" and lang == "python":
        return "`True` when the condition holds."
    if ok in fixed:
        return fixed[ok]
    if ok in ("f64", "float"):
        return "A single number."
    if ok.startswith("tuple[Any, Any]") or ok == "tuple[Any, Any]":
        return "Points and links, ready for Cosmograph." if name == "to_cosmograph" else "The figure and its axes."
    if ok.startswith("dict"):
        return "Dictionary with the named results."
    if ok.startswith("Option<") or ok.endswith("| None"):
        return "The value, or `None` when it does not exist."
    if ok.startswith("impl ExactSizeIterator"):
        return "An iterator that borrows from the graph."
    if ok.startswith("&"):
        return "A borrowed view. Nothing is copied."
    return first_sentence


def python_return(e: dict) -> str:
    """Describe a Python return value from its type, with overrides by symbol."""
    if e["symbol"] in curated.PY_RETURNS:
        return curated.PY_RETURNS[e["symbol"]]
    ty, name, three = e["returns"]["type"], e["name"], e["name"].endswith("3d")
    if ty.startswith("NDArray"):
        if e["module"].endswith("layout"):
            return f"Coordinates as an `(n, {3 if three else 2})` array, one row per node."
        if name.startswith("edge_") or name in ("forman_ricci", "ollivier_ricci", "forman_curvature"):
            return "One value per hyperedge, by hyperedge ID." if e["owner"] == "Hypergraph" else "One value per edge, in the order of `edges`."
        return "One value per node, indexed by node ID."
    fixed = {"int": "A count.", "float": "A single number.", "bool": "`True` when the condition holds.", "str": "The text.", "None": "Nothing.",
             "Network": "A [`Network`].", "DiNetwork": "A [`DiNetwork`].", "Hypergraph": "A [`Hypergraph`].", "Partition": "A [`Partition`].",
             "SugiyamaLayout": "A [`SugiyamaLayout`].", "LayoutMetrics": "A [`LayoutMetrics`].",
             "list[list[int]]": "One sorted list of IDs per component.", "list[str] | None": "The names in ID order, or `None`.",
             "Network | DiNetwork": "A [`DiNetwork`] for directed input, otherwise a [`Network`]."}
    if ty not in fixed:
        raise ExtractError(f"no description for the return value of {e['symbol']} ({ty})")
    return fixed[ty]


def default_values(crate: Crate) -> dict[str, dict[str, str]]:
    """Field defaults, read from `impl Default` bodies."""
    out: dict[str, dict[str, str]] = {}
    for im in crate.impls():
        trait, target = impl_target(im.header)
        if trait != "Default":
            continue
        name = re.match(IDENT, target)[0]
        body = next((f.body for f in im.items if f.name == "default"), "")
        m = re.search(r"(?:Self|%s)\s*\{(.*)\}" % name, body, re.S)
        if not m:
            continue
        rows = {}
        for part in split_top(re.sub(r"//[^\n]*", "", m[1])):
            k, _, v = part.partition(":")
            rows[k.strip()] = squash(v) or k.strip()
        out[name] = rows
    return out


# --------------------------------------------------------------------------
# Assembly


def slugify(*parts: str) -> str:
    return "-".join(re.sub(r"[^a-z0-9_]+", "-", p.lower()).strip("-") for p in parts if p)


def group_for(crate: str, file: str, symbol: str) -> tuple[str, str]:
    head = symbol.split("::")[0]
    for key in (symbol, head):
        if key in GROUP_OVERRIDES:
            return GROUP_OVERRIDES[key]
    rel = file.split("/src/", 1)[1]
    for pattern, domain, group in FILE_GROUPS[crate]:
        if re.fullmatch(pattern, rel):
            return domain, group
    raise ExtractError(f"no group for {crate}:{rel}")


def find_crates(root: Path) -> dict[str, Path]:
    found = {}
    for manifest in sorted(root.glob("*/Cargo.toml")):
        name = tomllib.loads(manifest.read_text()).get("package", {}).get("name", "")
        for canon, names in CRATES.items():
            if name in names:
                found[canon] = manifest.parent
    missing = set(CRATES) - set(found)
    if missing:
        raise ExtractError(f"{root} has no crate named {', '.join(sorted(missing))}")
    return {c: found[c] for c in CRATES}


def find_bindings(root: Path) -> Path | None:
    for manifest in sorted(root.glob("*/Cargo.toml")):
        if "pyo3" in tomllib.loads(manifest.read_text()).get("dependencies", {}):
            return manifest.parent
    return None


class Catalog:
    def __init__(self, root: Path, python: Path | None) -> None:
        self.root = root
        self.entries: list[dict] = []
        self.link = Linker()
        self.used_params: set[str] = set()
        self.used_docs: set[str] = set()
        self.exports: dict[str, str] = {}
        self.crate_dirs = find_crates(root)
        self.crates = {c: Crate(d, root) for c, d in self.crate_dirs.items()}
        for canon, crate in self.crates.items():
            self._rust(canon, crate)
        self.exports["datasets"] = "networky"
        package = (python or root.parent / "python" / "networky").resolve()
        self.binding_dir = find_bindings(root)
        if not (package / "__init__.py").exists() or not self.binding_dir:
            raise ExtractError(f"no Python package at {package}, or no PyO3 crate in {root}")
        self.pkg = PythonPackage(package, self.binding_dir)
        self._python()
        self._slugs()
        self._inherit()
        self._describe()
        self._relate()

    # ---- Rust ------------------------------------------------------------
    def _rust(self, canon: str, crate: Crate) -> None:
        lib = canon.replace("-", "_")
        defaults = default_values(crate)
        names: dict[str, dict] = {}
        reach = sorted(crate.reachable.values(), key=lambda x: (x[0].file, x[0].line))
        by_item: dict[int, dict] = {}
        for item, paths in reach:
            paths = sorted({p.replace(crate.lib, lib, 1) for p in paths}, key=lambda p: (p.count("::"), p))
            root_names = [p for p in paths if p.count("::") == 1]
            name = item.rename or item.name
            for p in root_names or paths[:1]:
                where, _, short = p.rpartition("::")
                self.exports.setdefault(short, where)
            e = self._entry(canon, crate, item, "", name)
            e["path"] = next((p for p in paths if p.endswith(f"::{name}")), paths[0])
            e["paths"] = paths
            if item.kind in ("struct", "enum"):
                e["signature"] = type_signature(item, item.header.replace(f" {item.name}", f" {name}", 1))
                dflt = defaults.get(item.name, {})
                e["fields"] = [
                    {"name": f["name"], "type": squash(f["type"]), "default": dflt.get(f["name"], ""),
                     "docs": f["docs"], "inner": f.get("fields", [])}
                    for f in item.fields if f["public"]]
                e["fields_title"] = "Variants" if item.kind == "enum" else "Fields"
                derives = next((a for a in item.attrs if a.startswith("derive")), "derive()")
                e["implements"] = [d.strip() for d in derives[7:-1].split(",") if d.strip()]
            names[item.name] = e
            by_item[id(item)] = e
            if item.kind == "trait":
                e["assoc_types"] = [t.name for t in item.items if t.kind == "type"]
                for m in item.items:
                    if m.kind == "fn":
                        self._method(canon, crate, m, name, trait=True, feature=e["feature"])
        for im in sorted(crate.impls(), key=lambda i: (i.file, i.line)):
            trait, target = impl_target(im.header)
            owner = re.match(IDENT, target)
            owner = names.get(owner[0]) if owner else None
            if not owner:
                continue
            if trait:
                short = re.sub(r"\b(?:\w+::)+", "", trait)
                if short not in owner["implements"]:
                    owner["implements"].append(short)
                continue
            for m in im.items:
                if m.public and m.kind in ("fn", "const"):
                    self._method(canon, crate, m, owner["name"], impl=im.header)
        if canon == "networky":
            names["Network"]["implements"].insert(0, "Centrality")

    def _method(self, canon, crate, item, owner, trait=False, impl="", feature="") -> None:
        e = self._entry(canon, crate, item, owner, item.name)
        lib = canon.replace("-", "_")
        e["path"] = f"{lib}::{owner}::{item.name}"
        e["paths"] = [e["path"]]
        e["trait_method"] = trait
        e["impl"] = impl
        e["feature"] = e["feature"] or feature

    def _entry(self, canon, crate, item, owner, name) -> dict:
        symbol = f"{owner}::{name}" if owner else name
        is_fn = item.kind == "fn"
        parts = fn_parts(item.header) if is_fn else {"params": [], "returns": "", "receiver": "", "generics": "", "where": ""}
        kind = ("method" if parts["receiver"] else "constructor" if re.search(r"\bSelf\b", parts["returns"]) else "associated function") if owner and is_fn else \
            "function" if is_fn else "constant" if item.kind == "const" else item.kind
        header = item.header
        if item.macro.startswith("alias:"):
            header = header.replace(f"fn {item.macro[6:]}", f"fn {name}")
        returns = parts["returns"]
        if canon == "networky":
            # `centrality::Error` is exported from the root as `CentralityError`.
            header, returns = (re.sub(r"(?<!:)\bError\b", "CentralityError", t) if is_fn else t for t in (header, returns))
        docs = item.docs
        if not docs and symbol in curated.DOCS:
            docs = curated.DOCS[symbol]
            self.used_docs.add(symbol)
        domain, group = group_for(canon, item.file, symbol)
        e = {
            "slug": "", "symbol": symbol, "name": name, "owner": owner, "lang": "rust", "kind": kind, "crate": canon,
            "module": "::".join((canon.replace("-", "_"), *item.module)), "path": "", "paths": [],
            "domain": domain, "group": group,
            "signature": pretty_fn(header) if is_fn else header,
            "receiver": parts["receiver"], "params": parts["params"],
            "returns": {"type": returns, "desc": "", "error": ""},
            "fields": [], "fields_title": "", "implements": [], "assoc_types": [],
            "docs": docs, "feature": feature_of(item.attrs),
            "alias_of": item.macro[6:] if item.macro.startswith("alias:") else "",
            "trait_method": False, "impl": "", "impl_of": "",
            "source": {"file": item.file, "line": item.line, "end_line": item.end_line},
            "binding": None, "counterparts": [],
        }
        self.entries.append(e)
        return e

    # ---- Python ----------------------------------------------------------
    def _python(self) -> None:
        rust: dict[str, dict] = {}
        for e in self.entries:
            rust.setdefault(e["symbol"], e)
        traits = {"Network": ("Centrality", "ParallelCentrality"), "DiNetwork": ("DiCentrality",)}
        for s in self.pkg.symbols:
            targets: list[dict] = []
            for path in s.free:
                parts = path.split("::")
                if len(parts) == 1 and parts[0] in self.pkg.bindings.local:
                    continue
                for cand in ("::".join(parts[-2:]), parts[-1], parts[-2] if len(parts) > 1 else ""):
                    if cand in rust:
                        targets.append(rust[cand])
                        break
            for m in s.methods:
                for cand in (f"{t}::{m}" for t in (s.owner, *traits.get(s.owner, ()))):
                    if cand in rust:
                        hit = rust[cand]
                        free = "in_degree" if m == "in_degrees" else "out_degree" if m == "out_degrees" else m
                        targets.append(rust.get(free, hit) if hit["trait_method"] else hit)
                        break
            mirror = PY_MIRRORS.get(s.owner or s.name, "")
            if s.kind == "class":
                targets = [rust[mirror or s.name]]
            elif mirror and not targets:
                targets = [rust[mirror]]
            targets = self._rank_targets(s, list({id(t): t for t in targets}.values()))
            domain, group = PY_OVERRIDES.get(s.owner or s.name) or PY_GROUPS[s.module]
            if targets and s.kind not in ("class", "property"):
                domain, group = targets[0]["domain"], targets[0]["group"]
            module = f"{self.pkg.name}.{s.module}" if s.module else self.pkg.name
            path = s.paths[0]
            shown = path if not s.owner else s.symbol
            docs = s.docs
            if not docs:
                docs = curated.PY_DOCS.get(s.symbol, "")
                self.used_docs.add(f"py:{s.symbol}")
            returns = s.returns
            self.entries.append({
                "slug": "", "symbol": s.symbol, "name": s.name, "owner": s.owner, "lang": "python", "kind": s.kind,
                "crate": self.pkg.name, "module": module, "path": path, "paths": s.paths, "domain": domain, "group": group,
                "signature": f"class {pretty_py(shown, s.params, '', 'class')}" if s.kind == "class" else
                f"{shown}: {returns}" + (f" = {self._value(s.value)}" if s.value else "") if s.kind == "constant" else
                pretty_py(shown, s.params, returns, s.kind),
                "receiver": "self" if s.owner and s.kind == "method" else "", "params": [dict(p) for p in s.params],
                "returns": {"type": returns if s.kind != "constant" else "", "desc": "", "error": ""},
                "fields": [], "fields_title": "", "implements": [], "assoc_types": [], "docs": docs,
                "feature": "", "alias_of": "", "trait_method": False, "impl": "", "impl_of": "",
                "source": {"file": s.file, "line": s.line, "end_line": s.end_line},
                "binding": s.binding, "counterparts": [], "_targets": targets[:4], "_sym": s,
            })

    @staticmethod
    def _value(text: str) -> str:
        return text if len(text) < 90 else text[:1] + "\n    " + ",\n    ".join(split_top(text[1:-1])) + ",\n" + text[-1:]

    @staticmethod
    def _rank_targets(s, targets: list[dict]) -> list[dict]:
        """Put the algorithm before the types and accessors it touches."""
        words = set(re.split(r"_|(?<=[a-z])(?=[A-Z])", s.name.lower()))

        def key(t):
            same = t["name"] == s.name
            overlap = len(words & set(t["name"].lower().split("_")))
            helper = t["kind"] in TYPE_KINDS or t["name"] in ("node_count", "edge_count", "endpoints", "edges", "from_edges", "from_parts", "new", "as_flat_f64", "with_attributes")
            return (not same, helper, -overlap)

        funcs = [t for t in targets if t["kind"] not in TYPE_KINDS]
        kept = targets if s.kind == "class" or not funcs else funcs + [t for t in targets if t["kind"] == "enum" and "enerator" in t["name"]]
        kept = [t for t in kept if t["name"] not in ("node_count", "edge_count", "with_attributes") or t["name"] == s.name]
        kept.sort(key=key)
        if len(kept) > 1:
            helpers = {"node_count", "edge_count", "endpoints", "edges", "nodes", "from_edges", "from_parts", "new", "rows", "neighbors", "with_attributes", "edge_rows", "node_rows", "from_hyperedges", "as_flat_f64", "directed_rows"}
            strong = [t for t in kept if t["name"] not in helpers or t["name"] == s.name]
            kept = strong or kept
        return kept

    # ---- Finishing -------------------------------------------------------
    def _slugs(self) -> None:
        taken: dict[str, dict] = {}
        for e in self.entries:
            crate = e["crate"] if e["lang"] == "rust" else "" if e["owner"] or e["kind"] == "class" else e["module"].partition(".")[2]
            base = slugify(e["lang"], crate, e["owner"], e["name"])
            if base in taken:
                # A type and a function can differ only by case, as in
                # `Spectral` and `spectral`. The function keeps the short slug.
                loser = e if e["kind"] in TYPE_KINDS or e["kind"] == "class" else taken[base]
                if loser is taken[base]:
                    taken[base] = e
                loser["slug"] = f"{base}-{loser['kind'].replace(' ', '-')}"
                if loser["slug"] in taken:
                    raise ExtractError(f"slug clash: {loser['slug']}")
                taken[loser["slug"]] = loser
                if loser is e:
                    continue
            taken.setdefault(base, e)
            e["slug"] = e["slug"] or base
        for e in self.entries:
            self.link.add(e["lang"], e["crate"], e["symbol"], e["slug"])

    def _inherit(self) -> None:
        """Give delegating methods the documentation of the free function."""
        free = {(e["crate"], e["name"]): e for e in self.entries if e["lang"] == "rust" and not e["owner"] and e["kind"] == "function"}
        renamed = {"in_degrees": "in_degree", "out_degrees": "out_degree"}
        for e in self.entries:
            if e["lang"] != "rust" or not e["owner"]:
                continue
            see = re.fullmatch(r"See \[`(\w+)`\]\.", e["docs"])
            target = see[1] if see else renamed.get(e["name"], e["name"]) if e["trait_method"] else ""
            src = free.get((e["crate"], target))
            if not src:
                if e["trait_method"] or see:
                    raise ExtractError(f"{e['symbol']} delegates to an unknown function")
                continue
            e["impl_of"] = src["name"]
            e["docs"] = src["docs"]
            e["domain"], e["group"] = src["domain"], src["group"]
        for e in self.entries:
            if e["alias_of"]:
                src = free[e["crate"], e["alias_of"]]
                e["docs"] = f"Another name for [`{src['name']}`].\n\n{src['docs']}"
                e["domain"], e["group"] = src["domain"], src["group"]

    def _describe(self) -> None:
        for e in self.entries:
            lang, crate = e["lang"], e["crate"]
            link = lambda n, e=e: s if (s := self.link.find(e["lang"], e["crate"], n, e["owner"])) != e["slug"] else ""
            docs = e.pop("docs").translate(DOTS)
            if not docs.strip():
                raise ExtractError(f"no description for {e['symbol']} ({e['source']['file']}:{e['source']['line']})")
            e["desc"] = curated.SUMMARIES.get(e["symbol"]) if lang == "rust" and e["symbol"] in curated.SUMMARIES else summary(docs)
            e["body_html"] = render(docs, link)
            for p in e["params"]:
                text = param_doc(e["symbol"], e["owner"], p["name"], p["type"], self.used_params, lang)
                p["desc_html"] = inline(text, link)
                p.setdefault("default", "")
                p.pop("mode", None)
            for f in e["fields"]:
                key = f"{e['name']}.{f['name']}"
                text = f.pop("docs").translate(DOTS)
                if not text:
                    if key not in curated.FIELDS:
                        raise ExtractError(f"no description for field {key}")
                    text = curated.FIELDS[key]
                    self.used_docs.add(key)
                inner = f.pop("inner")
                f["desc_html"] = inline(" ".join(text.split()), link)
                f["inner"] = [{"name": x["name"], "type": squash(x["type"]), "desc_html": inline(" ".join(x["docs"].split()), link)} for x in inner]
                f["name"], f["type"] = f["name"], re.sub(r",? \}$", " }", f["type"])
            ret = e["returns"]
            if ret["type"]:
                m = re.fullmatch(r"(?:PyResult|Result)<(.*)>", ret["type"])
                ok, *err = split_top(m[1]) if m else [ret["type"]]
                ret["error"] = err[0] if err else ""
                shown = re.sub(r"<'_[^>]*>", "", ok)
                text = python_return(e) if lang == "python" else curated.RETURNS.get(e["symbol"]) or curated.RETURNS.get(e["impl_of"]) or return_doc(e["name"], e["owner"], shown, lang, "")
                if not text:
                    slug = self.link.find(lang, crate, re.sub(r"<.*", "", shown))
                    target = next((x for x in self.entries if x["slug"] == slug), None) if slug else None
                    if not target:
                        raise ExtractError(f"no description for the return value of {e['symbol']} ({shown})")
                    text = f"{'An' if target['name'][0] in 'AEIO' else 'A'} [`{target['name']}`]."
                ret["desc_html"] = inline(text, link)
                ret["error_slug"] = self.link.find(lang, crate, ret["error"]) if ret["error"] else ""
            ret.pop("desc")
            ret.setdefault("desc_html", "")
            ret.setdefault("error_slug", "")
            text = " ".join([e["signature"], *(p["type"] for p in e["params"])])
            links = {}
            for word in dict.fromkeys(re.findall(r"\b[A-Z]\w+\b", re.sub(r'"[^"]*"|//.*', "", text))):
                slug = self.link.find(lang, crate, word)
                if slug and slug != e["slug"]:
                    links[word] = slug
            e["type_links"] = links
            stem, insight = self._insight(e)
            e["stem"] = stem
            e["insight"] = {"formula": insight[0], "note": insight[1]}
            costs = re.findall(r"O\((?:[^()]|\([^()]*\))*\)", docs)
            e["complexity"] = list(dict.fromkeys(costs))[:4]

    def _insight(self, e: dict) -> tuple[str, tuple[str, str]]:
        table = curated.INSIGHTS
        symbol = e["symbol"]
        if e["lang"] == "python":
            for t in e.get("_targets", []):
                stem = self._stem(t["symbol"], t["name"], t["impl_of"])
                if stem and t["name"] not in ("degree",):
                    return stem, table[stem]
            stem = self._stem(symbol, e["name"], "") if not e["owner"] or e["kind"] != "property" else ""
            if stem:
                return stem, table[stem]
            home = e["_targets"][0]["module"] if e.get("_targets") else {"io": "networky_io", "layout": "networky_layout"}.get(e["module"].partition(".")[2], "networky")
            key = home
            while key not in curated.MODULE_INSIGHTS:
                key = key.rpartition("::")[0]
            return "", curated.MODULE_INSIGHTS[key]
        stem = self._stem(symbol, e["name"], e["impl_of"] or (e["name"] if e["trait_method"] else "")) if (
            not e["owner"] or e["trait_method"] or e["impl_of"] or symbol in curated.STEMS or e["owner"] in ("Hypergraph", "Spectral", "CurrentFlow", "Network", "EdgeRewirer")) else ""
        if e["owner"] == "Network" and symbol not in curated.STEMS:
            stem = ""
        if stem:
            return stem, table[stem]
        module = e["module"]
        while module not in curated.MODULE_INSIGHTS:
            module = module.rpartition("::")[0]
        return "", curated.MODULE_INSIGHTS[module]

    @staticmethod
    def _stem(symbol: str, name: str, impl_of: str) -> str:
        """Reduce a variant name to the measure it computes."""
        for key in (symbol, impl_of, name):
            if key in curated.STEMS:
                return curated.STEMS[key]
        n = impl_of or name
        n = re.sub(r"^(directed_|in_|out_)", "", n)
        n = re.sub(r"_(3d|2d)$", "", n)
        for _ in range(4):
            if n in curated.INSIGHTS:
                return n
            n = re.sub(r"(_by_distance_with|_by_distance|_with_callback|_outward_hops|_outward|_with|_by|_hops|_node|_augmented|_normalized|_centrality|_parallel|_parameter)$", "", n)
        n = re.sub(r"^(edge|node)_(s_)", r"\2", n)
        return n if n in curated.INSIGHTS else ""

    def _relate(self) -> None:
        by_slug = {e["slug"]: e for e in self.entries}
        free = {(e["crate"], e["name"]): e for e in self.entries if e["lang"] == "rust" and not e["owner"]}
        delegates = defaultdict(list)
        for e in self.entries:
            if e["impl_of"]:
                delegates[free[e["crate"], e["impl_of"]]["slug"]].append(e["slug"])
        pairs: dict[str, list[str]] = defaultdict(list)
        for e in self.entries:
            for i, t in enumerate(e.pop("_targets", [])):
                pairs[e["slug"]].append(t["slug"])
                if i == 0:
                    for s in (t["slug"], *delegates[t["slug"]]):
                        pairs[s].append(e["slug"])
        stems = defaultdict(list)
        groups = defaultdict(list)
        members = defaultdict(list)
        for e in self.entries:
            if e["stem"]:
                stems[e["lang"], e["stem"]].append(e["slug"])
            groups[e["lang"], e["domain"], e["group"], e["owner"]].append(e["slug"])
            if e["owner"]:
                members[self.link.find(e["lang"], e["crate"], e["owner"])].append(e["slug"])
        for e in self.entries:
            me = e["slug"]
            e["counterparts"] = [s for s in dict.fromkeys(pairs[me]) if by_slug[s]["lang"] != e["lang"]][:4]
            e["members"] = members.get(me, [])
            see: list[str] = []
            if e["impl_of"]:
                see.append(free[e["crate"], e["impl_of"]]["slug"])
            if e["alias_of"]:
                see.append(free[e["crate"], e["alias_of"]]["slug"])
            see += delegates[me][:2]
            see += [s for s in stems[e["lang"], e["stem"]] if not (by_slug[s]["trait_method"] and not e["trait_method"])][:6] if e["stem"] else []
            see += re.findall(r'href="/api/([^/"]+)/"', e["body_html"])
            see += list(e["type_links"].values())
            if e["owner"]:
                see.append(self.link.find(e["lang"], e["crate"], e["owner"]))
            peers = groups[e["lang"], e["domain"], e["group"], e["owner"]]
            at = peers.index(me)
            see += [peers[(at + k) % len(peers)] for k in range(1, 4)]
            skip = {me, "", *e["counterparts"]}
            e["see_also"] = [s for s in dict.fromkeys(see) if s not in skip][:8]
            if not e["see_also"]:
                e["see_also"] = e["counterparts"][:4]
            e["guides"] = [{"href": h, "label": t} for h, t in GUIDES.get(e["domain"], GUIDES[None])]

    # ---- Examples --------------------------------------------------------
    def build_examples(self) -> dict[str, tuple[dict, str]]:
        rust = [e for e in self.entries if e["lang"] == "rust"]
        programs = []
        for e in rust:
            trait = e["owner"] if e["trait_method"] else e["name"] if e["kind"] == "trait" else ""
            programs.append(examples.rust_program(examples.rust_body(e), self.exports, trait))
        for e, code in zip(rust, examples.rustfmt(programs)):
            e["example"] = {"code": code, "lang": "rust", "output": "", "verified": False}
        for e in self.entries:
            if e["lang"] == "python":
                e["example"] = {"code": python_specs.program(e.pop("_sym")), "lang": "python", "output": "", "verified": False}

    def run_examples(self, target: Path) -> dict[str, str]:
        rust, python = {}, {}
        for e in self.entries:
            code = e["example"]["code"]
            (rust if e["lang"] == "rust" else python)[examples.digest(code)] = code
        libs = {c.replace("-", "_"): d.resolve() for c, d in self.crate_dirs.items()}
        out = examples.run_rust(rust, libs, target)
        site = examples.build_python(self.pkg.root, self.binding_dir.resolve(), target)
        return out | examples.run_python(python, site)

    def attach_outputs(self, cache: dict[str, str]) -> int:
        missing = 0
        for e in self.entries:
            key = examples.digest(e["example"]["code"])
            if key in cache:
                e["example"]["output"], e["example"]["verified"] = cache[key], True
            else:
                missing += 1
        return missing

    # ---- Output ----------------------------------------------------------
    def check_curated(self) -> None:
        rust_symbols = {e["symbol"] for e in self.entries if e["lang"] == "rust"}
        py_symbols = {e["symbol"] for e in self.entries if e["lang"] == "python"}
        fields = {f"{e['name']}.{f['name']}" for e in self.entries for f in e["fields"]}
        stale = (set(curated.DOCS) - rust_symbols) | (set(curated.FIELDS) - fields) | (set(curated.PY_DOCS) - py_symbols)
        stale |= {k for k in curated.STEMS if k not in rust_symbols}
        stale |= {k for k in curated.PARAMS if "." in k.split("|")[0] and k not in self.used_params}
        stale |= {f"py:{k}" for k in curated.PY_PARAMS} - self.used_params
        stale |= {f"rust example {k}" for k in examples.S.RUST if k not in rust_symbols}
        stale |= {f"python example {k}" for k in python_specs.PROGRAMS if k not in py_symbols}
        stale |= {k for k in curated.RETURNS if k not in rust_symbols}
        stale |= {f"py return {k}" for k in curated.PY_RETURNS if k not in py_symbols}
        stale |= {v for v in curated.STEMS.values() if v not in curated.INSIGHTS}
        if stale:
            raise ExtractError(f"curated text for unknown or documented symbols: {sorted(stale)}")

    def data(self) -> dict:
        order = {d: i for i, (d, *_) in enumerate(DOMAINS)}
        kind_rank = {"trait": 0, "class": 0, "struct": 0, "enum": 1, "constant": 2}
        first: dict[tuple, int] = {}
        for i, e in enumerate(self.entries):
            first.setdefault((e["domain"], e["group"]), i)
        listing = {(c, g): i for i, (c, g) in enumerate((c, r[2]) for c in FILE_GROUPS for r in FILE_GROUPS[c])}
        crate_of = {"core": "networky", "centrality": "networky", "community": "networky", "io": "networky-io", "layout": "networky-layout", "hyper": "networky-hyper"}

        def key(pair):
            i, e = pair
            g = listing.get((crate_of[e["domain"]], e["group"]), -1 if e["group"] == "Traits" else 10_000)
            return (order[e["domain"]], g, first[e["domain"], e["group"]], e["lang"] != "rust",
                    kind_rank.get(e["kind"], 3) if not e["owner"] else 4, i)

        ranked = [e for _, e in sorted(enumerate(self.entries), key=key)]
        for e in ranked:
            for k in ("impl", "alias_of", "stem"):
                e.pop(k, None)
        by = lambda f: dict(sorted(Counter(f(e) for e in ranked).items()))
        domains = []
        for did, title, blurb in DOMAINS:
            rows = [e for e in ranked if e["domain"] == did]
            groups = list(dict.fromkeys(e["group"] for e in rows))
            domains.append({
                "id": did, "title": title, "blurb": blurb, "count": len(rows),
                "rust": sum(e["lang"] == "rust" for e in rows), "python": sum(e["lang"] == "python" for e in rows),
                "groups": [{"title": g, "slugs": [e["slug"] for e in rows if e["group"] == g]} for g in groups]})
        return {
            "schema_version": SCHEMA_VERSION,
            "package": {
                "python": self.pkg.name, "python_modules": self.pkg.modules,
                "crates": [{"name": c, "package": cr.name, "lib": c.replace("-", "_"), "directory": cr.directory.name, "description": cr.description}
                           for c, cr in self.crates.items()]},
            "counts": {
                "total": len(ranked), "by_language": by(lambda e: e["lang"]), "by_crate": by(lambda e: e["crate"] if e["lang"] == "rust" else "python"),
                "by_domain": {d["id"]: d["count"] for d in domains}, "by_kind": by(lambda e: f"{e['lang']} {e['kind']}"),
                "fields_and_variants": sum(len(e["fields"]) for e in ranked)},
            "domains": domains,
            "symbols": ranked,
        }


def llms_txt(data: dict) -> str:
    by_slug = {e["slug"]: e for e in data["symbols"]}
    c = data["counts"]
    out = [
        "# networky", "",
        "> networky is a Rust library for graph analysis with a Python API. It covers undirected, directed, flow and "
        "higher-order networks: centrality, communities, matchings, cuts, curvature, hypergraphs, 2D and 3D layouts, "
        "and file I/O. Seeded algorithms return the same result for the same seed.", "",
        "## Packages", ""]
    out += [f"- `{p['package']}` (Rust, imported as `{p['lib']}`): {p['description']}." for p in data["package"]["crates"]]
    mods = ", ".join(f"`{data['package']['python']}.{m}`" for m in data["package"]["python_modules"])
    out.append(f"- Python modules: {mods}.")
    out += ["", "## Conventions", "",
            "- Node IDs are zero-based integers. Node scores follow node ID order.",
            "- Edge scores follow `endpoints()` in Rust and the `edges` property in Python.",
            "- In Rust, weights enter through a closure such as `|edge| edge.minutes`. Distances are positive integers and strengths are non-negative floats.",
            "- Rust centralities exist as free functions and as methods of the `Centrality` and `DiCentrality` traits.",
            "- The structure of a graph is fixed once built. In Rust, use a builder or `edit()` to change it. In Python, create a new object.", "",
            "## Documentation", "",
            f"- [API reference](/api/): {c['total']} symbols, {c['by_language'].get('rust', 0)} Rust and {c['by_language'].get('python', 0)} Python, each with a signature, parameters and an executed example.",
            "- [Layouts](/layouts/): the layout algorithms side by side.",
            "- [Insights](/insights/): what the measures mean and when they disagree.", ""]
    for d in data["domains"]:
        out += [f"## {d['title']}", ""]
        for g in d["groups"]:
            rows = [by_slug[s] for s in g["slugs"]]
            tops = [e for e in rows if not e["owner"] or e["lang"] == "python"]
            if not tops:
                continue
            out += [f"### {g['title']}", ""]
            out += [f"- [{e['path']}](/api/{e['slug']}/) ({LANG_LABEL[e['lang']]}): {e['desc']}" for e in tops]
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crates", nargs="?", type=Path, default=DEFAULT_ROOT, help="directory that holds the crates")
    ap.add_argument("--python", type=Path, help="Python package directory (default: ../python/networky)")
    ap.add_argument("--run-examples", action="store_true", help="compile and run every example, then store the output")
    ap.add_argument("--target-dir", type=Path, default=Path("/tmp/networky-api-gen"), help="build directory for --run-examples")
    ap.add_argument("--out", type=Path, default=HERE / "api_catalog.json")
    ap.add_argument("--llms", type=Path, default=HERE / "astro" / "public" / "llms.txt")
    args = ap.parse_args()

    cat = Catalog(args.crates.resolve(), args.python)
    cat.build_examples()
    cat.check_curated()
    if args.run_examples:
        outputs = cat.run_examples(args.target_dir)
        examples.CACHE.write_text(json.dumps(dict(sorted(outputs.items())), indent=1, ensure_ascii=False) + "\n")
    missing = cat.attach_outputs(examples.load_cache())
    data = cat.data()
    args.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    args.llms.parent.mkdir(parents=True, exist_ok=True)
    args.llms.write_text(llms_txt(data))
    print(json.dumps(data["counts"], indent=1))
    if missing:
        print(f"{missing} examples have no recorded output. Run again with --run-examples.")


if __name__ == "__main__":
    main()
