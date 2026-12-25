"""Dependency-free reader for the public surface of a Rust crate.

The reader masks comments and literals, walks items by bracket matching, then
follows `mod` and `pub use` declarations to decide what a downstream crate can
actually name. Nothing here is specific to networky except the assumption that
`macro_rules!` generated traits list their methods as plain `fn` signatures.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
OPEN, CLOSE = "([{", ")]}"
KEYWORD = re.compile(
    r"(?P<vis>pub(?:\s*\([^)]*\))?\s+)?"
    r"(?P<quals>(?:(?:default|const|async|unsafe|extern)\s+)*?)"
    r"(?P<kw>fn|struct|enum|union|trait|impl|mod|use|type|static|const(?!\s+(?:fn|unsafe|async|extern)\b)|macro_rules)\b"
)


class ParseError(RuntimeError):
    pass


@dataclass
class Item:
    kind: str
    name: str
    vis: str
    header: str
    docs: str
    attrs: list[str]
    file: str
    line: int
    end_line: int
    body: str = ""
    items: list[Item] = field(default_factory=list)
    fields: list[dict] = field(default_factory=list)
    module: tuple[str, ...] = ()
    macro: str = ""
    rename: str = ""

    @property
    def public(self) -> bool:
        return self.vis == "pub"


def mask(src: str) -> tuple[str, list[tuple[int, str, str]]]:
    """Blank out comments and literals. Return masked text and doc comments."""
    out = list(src)
    docs: list[tuple[int, str, str]] = []
    i, n = 0, len(src)

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            text = src[i:j]
            if text.startswith("///") and not text.startswith("////"):
                docs.append((i, "outer", text[3:]))
            elif text.startswith("//!"):
                docs.append((i, "inner", text[3:]))
            blank(i, j)
            i = j
        elif src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            blank(i, j)
            i = j
        elif (m := re.compile(r'b?r(#*)"').match(src, i)) and not (
            i and (src[i - 1].isalnum() or src[i - 1] == "_")
        ):
            j = src.find('"' + m.group(1), m.end())
            j = j + 1 + len(m.group(1))
            blank(m.end(), j - 1 - len(m.group(1)))
            i = j
        elif c == '"':
            j = i + 1
            while src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            blank(i + 1, j)
            i = j + 1
        elif c == "'":
            m = re.compile(r"'(\\u\{[^}]*\}|\\x..|\\.|[^\\'])'").match(src, i)
            if m:
                blank(i + 1, m.end() - 1)
                i = m.end()
            else:
                i += 1
        else:
            i += 1
    return "".join(out), docs


def match_bracket(code: str, i: int) -> int:
    """Index just past the bracket that closes the one at `i`."""
    depth = 0
    for j in range(i, len(code)):
        if code[j] in OPEN:
            depth += 1
        elif code[j] in CLOSE:
            depth -= 1
            if depth == 0:
                return j + 1
    raise ParseError(f"unbalanced bracket at offset {i}")


def split_top(text: str, sep: str = ",") -> list[str]:
    """Split on `sep` outside every bracket, including generics."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c in "([{<":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == ">" and text[i - 1 : i] not in ("-", "="):
            depth -= 1
        elif c == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def squash(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"([(\[<]) ", r"\1", text)
    text = re.sub(r",? ([)\]])", r"\1", text)
    return re.sub(r",>", ">", text)


def join_docs(lines: list[str]) -> str:
    lines = [x[1:] if x.startswith(" ") else x for x in lines]
    return "\n".join(x.rstrip() for x in lines).strip()


class SourceFile:
    def __init__(self, path: Path, rel: str) -> None:
        self.src = path.read_text(encoding="utf-8")
        self.rel = rel
        self.code, self.docs = mask(self.src)
        self.starts = [0] + [m.end() for m in re.finditer("\n", self.src)]

    def line(self, pos: int) -> int:
        import bisect

        return bisect.bisect_right(self.starts, pos)

    def docs_between(self, a: int, b: int, style: str = "outer") -> str:
        return join_docs([t for p, s, t in self.docs if a <= p < b and s == style])

    def strip_comments(self, a: int, b: int) -> str:
        """Original text with comments removed but literals kept."""
        chunk = self.src[a:b]
        return re.sub(r"(?m)^\s*//.*$|\s//.*$", "", chunk)

    def items(self, start: int, end: int, module: tuple[str, ...]) -> list[Item]:
        code, pos, out = self.code, start, []
        while True:
            item_from = pos
            attrs: list[str] = []
            while True:
                m = re.compile(r"\s*").match(code, pos, end)
                pos = m.end()
                if code.startswith("#", pos):
                    b = code.index("[", pos)
                    close = match_bracket(code, b)
                    attrs.append(squash(self.src[b + 1 : close - 1]))
                    if code[pos + 1] == "!":
                        attrs.pop()
                    pos = close
                else:
                    break
            if pos >= end:
                return out
            m = KEYWORD.match(code, pos, end)
            if not m:
                mac = re.compile(rf"({IDENT}(?:::{IDENT})*)!\s*").match(code, pos, end)
                if mac:
                    stop = match_bracket(code, mac.end())
                    out.append(
                        self._make("macro_call", mac.group(1), "", pos, stop, item_from, attrs, module)
                    )
                    out[-1].body = self.src[mac.end() + 1 : stop - 1]
                    out[-1].line = self.line(mac.end())
                    pos = stop
                    if code.startswith(";", pos):
                        pos += 1
                    continue
                if code[pos] == ";":
                    pos += 1
                    continue
                raise ParseError(f"{self.rel}:{self.line(pos)}: {self.src[pos:pos + 60]!r}")
            vis = (m.group("vis") or "").strip()
            kw, after = m.group("kw"), m.end()
            stop, body = self._extent(kw, after, end)
            header_end = body if body is not None else stop - 1
            header = squash(self.strip_comments(pos, header_end))
            if kw == "macro_rules":
                name = re.compile(rf"\s*!\s*({IDENT})").match(code, after).group(1)
            elif kw in ("impl", "use"):
                name = ""
            else:
                name = re.compile(rf"\s*(?:mut\s+)?({IDENT})").match(code, after).group(1)
            item = self._make(kw, name, vis, pos, stop, item_from, attrs, module)
            item.header = header
            if body is not None:
                item.body = self.src[body + 1 : stop - 1]
                if kw in ("impl", "trait", "mod"):
                    inner = (*module, name) if kw == "mod" else module
                    if not is_test(attrs):
                        item.items = self.items(body + 1, stop - 1, inner)
                elif kw in ("struct", "enum", "union"):
                    item.fields = self._members(kw, body, stop, header)
            elif kw == "struct" and "(" in header:
                item.fields = self._members("tuple", code.index("(", after), stop, header)
            out.append(item)
            pos = stop

    def _make(self, kind, name, vis, pos, stop, item_from, attrs, module) -> Item:
        return Item(
            kind=kind,
            name=name,
            vis=vis,
            header="",
            docs=self.docs_between(item_from, pos),
            attrs=attrs,
            file=self.rel,
            line=self.line(pos),
            end_line=self.line(stop - 1),
            module=module,
        )

    def _extent(self, kw: str, i: int, end: int) -> tuple[int, int | None]:
        """Return (end offset, body `{` offset or None)."""
        code = self.code
        while i < end:
            c = code[i]
            if c == ";":
                return i + 1, None
            if c == "{" and kw not in ("use", "const", "static", "type"):
                stop = match_bracket(code, i)
                return stop, i
            if c in OPEN:
                i = match_bracket(code, i)
            else:
                i += 1
        raise ParseError(f"{self.rel}: unterminated {kw}")

    def _members(self, kw: str, body: int, stop: int, header: str) -> list[dict]:
        code = self.code
        close = match_bracket(code, body) - 1
        out, pos = [], body + 1
        while pos < close:
            # Find the end of this member.
            j, depth = pos, 0
            while j < close:
                c = code[j]
                if c in "([{<":
                    depth += 1
                elif c in ")]}" or (c == ">" and code[j - 1] not in "-="):
                    depth -= 1
                elif c == "," and depth == 0:
                    break
                j += 1
            text = code[pos:j]
            if text.strip():
                k, member_attrs = pos, []
                while True:
                    k = re.compile(r"\s*").match(code, k).end()
                    if code[k] != "#":
                        break
                    e = match_bracket(code, k + 1)
                    member_attrs.append(squash(self.src[k + 2 : e - 1]))
                    k = e
                raw = squash(self.strip_comments(k, j))
                rec = {"docs": self.docs_between(pos, k), "line": self.line(k)}
                if kw in ("struct", "union"):
                    m = re.match(rf"(pub(?:\([^)]*\))? )?({IDENT}): (.*)", raw)
                    rec |= {"public": m[1] == "pub ", "name": m[2], "type": m[3]}
                elif kw == "tuple":
                    m = re.match(r"(pub(?:\([^)]*\))? )?(.*)", raw)
                    rec |= {"public": m[1] == "pub ", "name": str(len(out)), "type": m[2]}
                else:
                    name = re.match(IDENT, raw)[0]
                    rec |= {
                        "public": True,
                        "name": name,
                        "type": raw[len(name) :].strip(),
                        "default": "default" in member_attrs,
                    }
                    if "{" in text:
                        b = code.index("{", k)
                        rec["fields"] = [
                            {x: f[x] for x in ("name", "type", "docs")}
                            for f in self._members("struct", b, j, "")
                        ]
                out.append(rec)
            pos = j + 1
        return out


def is_test(attrs: list[str]) -> bool:
    return any(re.fullmatch(r"cfg\(test\)|test", a) for a in attrs)


def feature_of(attrs: list[str]) -> str:
    for a in attrs:
        if m := re.fullmatch(r'cfg\(feature = "([^"]+)"\)', a):
            return m[1]
    return ""


def cfg_off(attrs: list[str]) -> bool:
    """Items compiled only when a feature is absent duplicate the enabled form."""
    return any(a.startswith("cfg(not(") for a in attrs)


def expand_methods_macros(items: list[Item]) -> list[Item]:
    """Expand `name! { fn m(args) -> T; ... }` when `name!` declares a trait."""
    macros = {i.name: i for i in items if i.kind == "macro_rules"}
    out: list[Item] = []
    for it in items:
        rules = macros.get(it.name) if it.kind == "macro_call" else None
        decl = rules and re.search(rf"pub trait ({IDENT})", rules.body)
        if not decl:
            out.append(it)
            continue
        before = rules.body[: decl.start()].splitlines()
        docs = [ln.strip()[3:] for ln in before if ln.strip().startswith("///")]
        trait = Item("trait", decl[1], "pub", f"pub trait {decl[1]}", join_docs(docs), [],
                     it.file, rules.line + rules.body[: decl.start()].count("\n"),
                     rules.end_line, module=it.module, macro=it.name)
        for t in re.finditer(rf"^\s*type ({IDENT});", rules.body, re.M):
            trait.items.append(Item("type", t[1], "pub", f"type {t[1]}", "", [], it.file,
                                    rules.line + rules.body[: t.start(1)].count("\n"),
                                    rules.line, module=it.module))
        for m in re.finditer(rf"fn ({IDENT})\((.*?)\) -> ((?:[^;\[]|\[[^\]]*\])+);", it.body, re.S):
            args = squash(m[2]).rstrip(",").strip()
            head = f"fn {m[1]}(&self{', ' + args if args else ''}) -> {squash(m[3])}"
            line = it.line + it.body[: m.start()].count("\n")
            trait.items.append(Item("fn", m[1], "pub", head, "", [], it.file, line,
                                    line + m[0].count("\n"), module=it.module, macro=it.name))
        out.append(trait)
    return out


class Crate:
    def __init__(self, directory: Path, root: Path) -> None:
        manifest = tomllib.loads((directory / "Cargo.toml").read_text())
        self.name = manifest["package"]["name"]
        self.lib = manifest.get("lib", {}).get("name", self.name.replace("-", "_"))
        self.description = manifest["package"].get("description", "")
        self.directory, self.root = directory, root
        self.modules: dict[tuple[str, ...], list[Item]] = {}
        self.module_docs: dict[tuple[str, ...], str] = {}
        self._load(directory / "src" / "lib.rs", ())
        self.reachable = self._reach()

    def _load(self, path: Path, module: tuple[str, ...]) -> None:
        rel = f"{self.directory.parent.name}/{self.directory.name}/{path.relative_to(self.directory).as_posix()}"
        sf = SourceFile(path, rel)
        items = expand_methods_macros(sf.items(0, len(sf.code), module))
        self.module_docs[module] = join_docs([t for _, s, t in sf.docs if s == "inner"])
        self._register(items, module, path)

    def _register(self, items: list[Item], module: tuple[str, ...], path: Path) -> None:
        kept = [i for i in items if not is_test(i.attrs) and not cfg_off(i.attrs)]
        self.modules[module] = kept
        base = path.parent if path.name in ("lib.rs", "mod.rs") else path.parent / path.stem
        for it in kept:
            if it.kind != "mod":
                continue
            child = (*module, it.name)
            if it.items or it.body:
                self._register(it.items, child, path)
                continue
            for cand in (base / f"{it.name}.rs", base / it.name / "mod.rs"):
                if cand.exists():
                    self._load(cand, child)
                    break
            else:
                raise ParseError(f"module {'::'.join(child)} has no source file")

    def _uses(self, header: str) -> list[tuple[tuple[str, ...], str]]:
        """Flatten a use tree into (path, exported name) pairs."""
        body = re.sub(r"^(pub(\([^)]*\))? )?use ", "", header).strip()

        def walk(prefix: tuple[str, ...], text: str):
            text = text.strip()
            if "{" in text:
                head, rest = text.split("{", 1)
                pre = prefix + tuple(p for p in head.strip().split("::") if p)
                for part in split_top(rest.rsplit("}", 1)[0]):
                    yield from walk(pre, part)
                return
            path, _, alias = text.partition(" as ")
            segs = prefix + tuple(path.strip().split("::"))
            if segs[-1] == "self":
                segs = segs[:-1]
            yield segs, alias.strip() or segs[-1]

        return list(walk((), body))

    def resolve_module(self, module: tuple[str, ...], segs: tuple[str, ...]):
        base = module
        segs = list(segs)
        if segs and segs[0] == "crate":
            base, segs = (), segs[1:]
        while segs and segs[0] in ("self", "super"):
            base = base[:-1] if segs[0] == "super" else base
            segs = segs[1:]
        return (*base, *segs)

    def exports(self, module: tuple[str, ...], seen=frozenset()) -> dict[str, tuple[Item, str]]:
        """Public names visible in a module, mapped to (item, alias docs)."""
        if module in seen:
            return {}
        seen = seen | {module}
        out: dict[str, tuple[Item, str]] = {}
        globs = []
        for it in self.modules[module]:
            if not it.public:
                continue
            if it.kind != "use":
                if it.kind not in ("impl", "macro_rules", "macro_call"):
                    out[it.name] = (it, "")
                continue
            for segs, alias in self._uses(it.header):
                target = self.resolve_module(module, segs[:-1])
                if target not in self.modules:
                    continue
                if segs[-1] == "*":
                    globs.append(self.exports(target, seen))
                    continue
                hit = self._lookup(target, segs[-1], seen)
                if hit:
                    alias_doc = ""
                    if alias != segs[-1]:
                        alias_doc = it.docs or f"Alias of `{segs[-1]}`."
                        hit = Item(**{**hit.__dict__, "name": alias, "macro": f"alias:{segs[-1]}",
                                      "docs": alias_doc, "file": it.file, "line": it.line,
                                      "end_line": it.end_line})
                    out[alias] = (hit, alias_doc)
        for g in globs:
            for k, v in g.items():
                out.setdefault(k, v)
        return out

    def _lookup(self, module, name, seen):
        for it in self.modules[module]:
            if it.name == name and it.kind not in ("impl", "use", "macro_call"):
                return it
        return self.exports(module, seen).get(name, (None,))[0]

    def _reach(self) -> dict[int, tuple[Item, list[str]]]:
        found: dict[int, tuple[Item, list[str]]] = {}
        aliases: dict[tuple, Item] = {}
        queue: list[tuple[tuple[str, ...], str]] = [((), self.lib)]
        done = set()
        while queue:
            module, path = queue.pop(0)
            if module in done:
                continue
            done.add(module)
            for name, (it, alias) in sorted(self.exports(module).items()):
                if it.kind == "mod":
                    queue.append(((*it.module, it.name), f"{path}::{name}"))
                    continue
                if alias:
                    it = aliases.setdefault((it.file, it.line, it.name), it)
                found.setdefault(id(it), (it, []))[1].append(f"{path}::{name}")
        return self._fold_renames(found)

    def _fold_renames(self, found):
        """Name an item by its root alias when the original is nested deeper.

        `networky::CentralityError` renames `networky::centrality::Error`; that
        is one symbol. An alias beside its original stays a separate entry.
        """
        root = {i.name for i, paths in found.values() if any(p.count("::") == 1 for p in paths)}
        for key, (alias, paths) in list(found.items()):
            target = alias.macro.removeprefix("alias:")
            if not alias.macro.startswith("alias:") or (alias.kind == "fn" and target in root):
                continue
            for k, (orig, orig_paths) in found.items():
                if orig.name == target and not orig.macro.startswith("alias:"):
                    orig.rename = alias.name
                    orig_paths.extend(paths)
                    del found[key]
                    break
        return found

    def impls(self) -> list[Item]:
        return [i for items in self.modules.values() for i in items if i.kind == "impl"]


def impl_target(header: str) -> tuple[str, str]:
    """Return (trait or '', self type) for an impl header."""
    text = re.sub(r"^(unsafe )?impl\s*", "", header)
    if text.startswith("<"):
        depth = 0
        for i, c in enumerate(text):
            depth += (c == "<") - (c == ">" and text[i - 1] not in "-=")
            if depth == 0:
                text = text[i + 1 :].strip()
                break
    text = text.split(" where ")[0].strip()
    parts = re.split(r" for (?![<])", text, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return "", text


def fn_parts(header: str) -> dict:
    """Split a fn header into generics, params, return type and where clause."""
    m = re.search(rf"\bfn ({IDENT})", header)
    i = m.end()
    generics = ""
    if header[i : i + 1] == "<":
        depth = 0
        for j in range(i, len(header)):
            depth += (header[j] == "<") - (header[j] == ">" and header[j - 1] not in "-=")
            if depth == 0:
                break
        generics, i = header[i : j + 1], j + 1
    i = header.index("(", i)
    close = match_bracket(header, i)
    rest = header[close:].strip()
    rest, _, where = rest.partition(" where ") if " where " in rest else (rest, "", "")
    if rest.startswith("where "):
        rest, where = "", rest[6:]
    params, receiver = [], ""
    for p in split_top(header[i + 1 : close - 1]):
        if re.fullmatch(r"(&('\w+ )?)?(mut )?self(: .*)?", p):
            receiver = p
            continue
        name, _, ty = p.partition(":")
        params.append({"name": name.replace("mut ", "").strip(), "type": ty.strip()})
    return {
        "generics": generics,
        "receiver": receiver,
        "params": params,
        "returns": rest.removeprefix("->").strip(),
        "where": where.strip().rstrip(","),
    }
