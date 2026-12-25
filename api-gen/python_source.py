"""Read the public Python API and trace each symbol down to Rust.

Signatures and types come from the stub `_networky.pyi`. Descriptions come from
the PyO3 source, where the docstrings live. The public modules decide which
names are exported and where. The Rust trace is mechanical: the body of each
binding calls Rust functions, and those names are looked up in the extracted
Rust symbols. Nothing is matched by similar spelling alone.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

from rust_source import SourceFile, impl_target

RUST_CALL = r"(?<![.\w])((?:\w+::)*[A-Za-z_]\w*)\s*(?:::<[^>]*>)?\("
RUST_PATH = r"(?<![.\w])((?:core|nl|nh|datasets|networky\w*|[A-Z]\w*)(?:::\w+)+)"
RUST_METHOD = r"\.\s*([a-z_]\w*)\s*(?:::<[^>]*>)?\("


@dataclass
class PySymbol:
    module: str  # home module: "", "generators", "layout", "io" or "hyper"
    owner: str
    name: str
    kind: str  # class, method, static method, property, function, constant
    params: list[dict]
    returns: str
    docs: str
    file: str
    line: int
    end_line: int
    paths: list[str]
    value: str = ""
    binding: dict | None = None
    free: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)

    @property
    def symbol(self) -> str:
        return f"{self.owner}.{self.name}" if self.owner else self.name


class _Expand(ast.NodeTransformer):
    def __init__(self, aliases):
        self.aliases = aliases

    def visit_Name(self, node):
        return self.aliases.get(node.id, node)


def literal(node) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return f'"{node.value}"'
    return ast.unparse(node)


def clean_doc(text: str) -> str:
    text = re.sub(r":\w+:`~?([^`]+)`", r"`\1`", text or "")
    return text.replace("``", "`").strip()


class PythonPackage:
    def __init__(self, root: Path, binding_dir: Path) -> None:
        self.root, self.name, self.rel = root, root.name, f"{root.parent.name}/{root.name}"
        self.stub = next(root.glob("_*.pyi"))
        self.bindings = Bindings(binding_dir)
        self.aliases: dict[str, ast.expr] = {}
        self.symbols: list[PySymbol] = []

        self.trees = {p.stem: ast.parse(p.read_text()) for p in sorted(root.glob("*.py"))}
        self.exports = {m: self._all(t) for m, t in self.trees.items() if not m.startswith("_") or m == "__init__"}
        self.top = self.exports.pop("__init__")
        self.modules = sorted(self.exports)
        stub = {}
        for node in ast.parse(self.stub.read_text()).body:
            if isinstance(node, ast.AnnAssign) and ast.unparse(node.annotation) == "TypeAlias":
                self.aliases[node.target.id] = node.value
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                stub[node.name] = node
            elif isinstance(node, ast.AnnAssign):
                stub[node.target.id] = node

        wanted: dict[str, None] = {}
        for names in (self.top, *self.exports.values()):
            wanted.update(dict.fromkeys(n for n in names if n not in self.exports))
        for name in wanted:
            homes = [m for m in self.modules if name in self.exports[m]]
            paths = ([f"{self.name}.{name}"] if name in self.top else []) + [f"{self.name}.{m}.{name}" for m in homes]
            local = next(((m, n) for m, t in self.trees.items() for n in t.body if self._defines(n, name)), None)
            if local:
                self._local(name, homes, paths, *local)
            elif name in stub:
                self._stub(name, homes, paths, stub[name])
            else:
                raise RuntimeError(f"{name} is exported but has no definition")

    @staticmethod
    def _all(tree) -> list[str]:
        for node in tree.body:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
                return ast.literal_eval(node.value)
        return []

    @staticmethod
    def _defines(node, name: str) -> bool:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            return node.name == name
        return isinstance(node, ast.AnnAssign) and ast.unparse(node.target) == name

    def _type(self, node) -> str:
        if node is None:
            return ""
        node = _Expand(self.aliases).visit(ast.parse(ast.unparse(node), mode="eval").body)
        return ast.unparse(node).replace("'", '"')

    def _params(self, fn: ast.FunctionDef, bound: bool) -> list[dict]:
        a = fn.args
        rows = list(zip(a.args, [None] * (len(a.args) - len(a.defaults)) + list(a.defaults), [""] * len(a.args)))
        rows = rows[1:] if bound else rows
        rows += [(p, d, "kw") for p, d in zip(a.kwonlyargs, a.kw_defaults)]
        return [{"name": p.arg, "type": self._type(p.annotation), "default": literal(d), "mode": m} for p, d, m in rows]

    def _local(self, name, homes, paths, module, node) -> None:
        file = f"{self.rel}/{module}.py"
        body = self.trees[module].body
        home = homes[0] if homes else ""
        if isinstance(node, ast.FunctionDef):
            sym = PySymbol(home, "", name, "function", self._params(node, False), self._type(node.returns),
                           clean_doc(ast.get_docstring(node)), file, node.lineno, node.end_lineno, paths)
        else:
            after = body[body.index(node) + 1] if node is not body[-1] else None
            docs = after.value.value if isinstance(after, ast.Expr) and isinstance(after.value, ast.Constant) else ""
            sym = PySymbol(home, "", name, "constant", [], self._type(node.annotation), clean_doc(docs), file,
                           node.lineno, node.end_lineno, paths, value=ast.unparse(node.value).replace("'", '"'))
        self.symbols.append(sym)

    def _stub(self, name, homes, paths, node) -> None:
        home = homes[0] if homes else ""
        file = f"{self.rel}/{self.stub.name}"

        def add(owner, name, kind, params, returns, at, paths):
            rec = self.bindings.find(owner, name)
            if not rec and kind != "constant":
                raise RuntimeError(f"the stub lists {owner}.{name}, but the bindings do not define it")
            start = min([at.lineno, *(d.lineno for d in getattr(at, "decorator_list", []))])
            sym = PySymbol(home, owner, name, kind, params, returns, clean_doc((rec or {}).get("docs") or (ast.get_docstring(at) if kind != "constant" else "")), file, start, at.end_lineno, paths)
            if rec:
                sym.binding = {"file": rec["file"], "line": rec["line"]}
                sym.free, sym.methods = self.bindings.calls(rec["body"])
            self.symbols.append(sym)
            return sym

        if isinstance(node, ast.FunctionDef):
            add("", name, "function", self._params(node, False), self._type(node.returns), node, paths)
        elif isinstance(node, ast.AnnAssign):
            add("", name, "constant", [], self._type(node.annotation), node, paths)
        else:
            members = [n for n in node.body if isinstance(n, ast.FunctionDef)]
            new = next((n for n in members if n.name == "__new__"), None)
            add("", name, "class", self._params(new, True) if new else [], "", node, paths)
            for fn in members:
                if fn.name.startswith("_"):
                    continue
                decos = [ast.unparse(d) for d in fn.decorator_list]
                static = "staticmethod" in decos
                kind = "property" if "property" in decos else "static method" if static else "method"
                add(name, fn.name, kind, self._params(fn, not static), self._type(fn.returns), fn, [f"{p}.{fn.name}" for p in paths])


class Bindings:
    """PyO3 classes and functions with their docs and the Rust calls in each body."""

    def __init__(self, crate_dir: Path) -> None:
        self.records: dict[tuple[str, str], dict] = {}
        self.helpers: dict[str, str] = {}
        for path in sorted((crate_dir / "src").rglob("*.rs")):
            rel = f"{crate_dir.parent.name}/{crate_dir.name}/{path.relative_to(crate_dir).as_posix()}"
            sf = SourceFile(path, rel)
            for it in sf.items(0, len(sf.code), ()):
                rec = {"docs": it.docs, "file": rel, "line": it.line, "body": ""}
                if it.kind == "struct" and (cls := next((a for a in it.attrs if a.startswith("pyclass")), "")):
                    self.records["", it.name] = rec
                    for f in it.fields:
                        if "get_all" in cls or "get" in self._field_attrs(sf, f):
                            self.records[it.name, f["name"]] = {**rec, "docs": f["docs"], "line": f["line"]}
                elif it.kind == "fn":
                    if any(a.startswith("pyfunction") for a in it.attrs):
                        self.records["", it.name] = {**rec, "body": it.body}
                    else:
                        self.helpers[it.name] = it.body
                elif it.kind == "impl" and not impl_target(it.header)[0]:
                    owner = impl_target(it.header)[1]
                    for fn in it.items:
                        if fn.kind != "fn":
                            continue
                        if any(a.startswith("pymethods") for a in it.attrs):
                            self.records[owner, fn.name] = {"docs": fn.docs, "file": rel, "line": fn.line, "body": fn.body}

        self.local = set(self.helpers) | {name for owner, name in self.records if not owner}

    @staticmethod
    def _field_attrs(sf: SourceFile, f: dict) -> str:
        above = sf.src.splitlines()[f["line"] - 2 : f["line"]]
        return " ".join(re.findall(r"#\[pyo3\((.*?)\)\]", "\n".join(above)))


    def find(self, owner: str, name: str) -> dict | None:
        return self.records.get((owner, name))

    def calls(self, body: str) -> tuple[list[str], list[str]]:
        """Free function paths and method names used by a body, one helper deep."""
        text = body
        for name in re.findall(r"(?<![.\w:])([a-z_]\w*)\s*\(", body):
            text += self.helpers.get(name, "") if name in ("build", "build_directed", "generate", "import", "export") else ""
        text = re.sub(r"//[^\n]*", "", text)
        free = re.findall(RUST_CALL, text) + re.findall(RUST_PATH, text)
        return list(dict.fromkeys(free)), list(dict.fromkeys(re.findall(RUST_METHOD, text)))
