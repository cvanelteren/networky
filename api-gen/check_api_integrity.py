#!/usr/bin/env python3
"""Check the API catalog, the Astro files and, if given, the built site.

    python check_api_integrity.py                     # catalog and drop-ins
    python check_api_integrity.py --dist ../website/dist  # also every built page

Exits with status 1 when any check fails.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import jsonschema

import examples
from extract_api import CRATES, DEFAULT_ROOT, DOMAINS

HERE = Path(__file__).resolve().parent
DOTS = re.compile("[\u00b7\u2022\u25cf\u2219\u22c5\u30fb]|&(?:mid" "dot|bu" "ll|#183|#8226|#xb7|#x2022);", re.I)
HARDWARE = re.compile(
    r"\b(?:Ryzen|Threadripper|Xeon|EPYC|Core i[3579]|i[3579]-\d{4,}\w*|GeForce|Radeon|RTX ?\d+|GTX ?\d+|Apple M\d|"
    r"\d+[- ]cores?\b(?= (?:cpu|machine|laptop|workstation))|\d+ ?Gi?B (?:of )?(?:RAM|memory))|/home/\w+|/Users/\w+", re.I)
BARS = re.compile(r"border-(?:left|inline-start|right|inline-end)\s*:\s*(?!0|none)|inset\s+-?\d+px\s+0")
CIRCLES = re.compile(r"border-radius\s*:\s*50%|<circle\b|list-style(?:-type)?\s*:\s*(?:disc|circle)")
ANCHOR = re.compile(r'href="(/[^"]*)"')


class Report:
    def __init__(self) -> None:
        self.failed = 0

    def __call__(self, title: str, problems: list, checked: str) -> None:
        self.failed += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '}  {title} ({checked})")
        for p in problems[:12]:
            print(f"        {p}")
        if len(problems) > 12:
            print(f"        and {len(problems) - 12} more")


def strip(text: str) -> str:
    return re.sub(r"<[^>]*>", "", text).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crates", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--catalog", type=Path, default=HERE / "api_catalog.json")
    ap.add_argument("--dist", type=Path, help="built site to check as well")
    args = ap.parse_args()
    report = Report()
    raw = args.catalog.read_text(encoding="utf-8")
    data = json.loads(raw)
    symbols = data["symbols"]
    n = f"{len(symbols)} symbols"
    root = args.crates.resolve().parent

    # Schema
    validator = jsonschema.Draft202012Validator(json.loads((HERE / "api_catalog.schema.json").read_text()))
    report("valid JSON schema", [f"{'/'.join(map(str, e.path))}: {e.message[:160]}" for e in validator.iter_errors(data)], n)

    # Text
    bad = []
    for e in symbols:
        texts = {"desc": e["desc"], "body": e["body_html"], "formula": e["insight"]["formula"], "note": e["insight"]["note"]}
        texts |= {f"param {p['name']}": p["desc_html"] for p in e["params"]} | {f"field {f['name']}": f["desc_html"] for f in e["fields"]}
        if e["returns"]["type"]:
            texts["returns"] = e["returns"]["desc_html"]
        bad += [f"{e['slug']}: {k}" for k, t in texts.items() if not re.search(r"[A-Za-z]{2}|\w", strip(t))]
        if e["desc"].strip(".").lower() == e["name"].lower() or re.search(r"\b(TODO|FIXME|undocumented)\b", e["desc"]):
            bad.append(f"{e['slug']}: placeholder description")
    report("non-empty descriptions", bad, f"{n}, their parameters, fields and return values")

    # Slugs
    slugs = Counter(e["slug"] for e in symbols)
    listed = Counter(s for d in data["domains"] for g in d["groups"] for s in g["slugs"])
    bad = [f"duplicate {s}" for s, c in slugs.items() if c > 1]
    bad += [f"invalid {s}" for s in slugs if not re.fullmatch(r"(rust|python)-[a-z0-9_]+(?:-[a-z0-9_]+)*", s)]
    bad += [f"listed {listed[s]} times: {s}" for s in slugs | listed if listed[s] != 1 or s not in slugs]
    report("unique slugs, each in exactly one group", bad, n)

    # Links
    bad, links = [], 0
    website = root / "website" / "src" / "pages"
    guides = {g["href"] for e in symbols for g in e["guides"]}

    def page_exists(href: str) -> bool:
        path = href.strip("/")
        return any((website / f).exists() for f in (f"{path}.astro", f"{path}/index.astro", f"{path}.md", f"{path}.mdx"))

    for e in symbols:
        targets = [*e["see_also"], *e["counterparts"], *e["members"], *e["type_links"].values(), *filter(None, [e["returns"]["error_slug"]])]
        body = " ".join([e["body_html"], e["returns"]["desc_html"], *(p["desc_html"] for p in e["params"] + e["fields"])])
        for href in ANCHOR.findall(body):
            targets.append(href.removeprefix("/api/").strip("/"))
        links += len(targets)
        bad += [f"{e['slug']} -> {t}" for t in targets if t not in slugs]
        if e["slug"] in e["see_also"]:
            bad.append(f"{e['slug']} links to itself")
        if any(t.split("-")[0] == e["lang"] for t in e["counterparts"]):
            bad.append(f"{e['slug']} has a counterpart in its own language")
    if website.exists():
        bad += [f"guide {g} has no page" for g in sorted(guides) if not page_exists(g)]
    report("no broken links", bad, f"{links} symbol links, {len(guides)} guide pages")

    # Sources
    bad, cache = [], {}
    for e in symbols:
        for place in filter(None, (e["source"], e["binding"])):
            path = root / place["file"]
            if path not in cache:
                cache[path] = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            lines = cache[path][place["line"] - 1 : max(place.get("end_line", 0), place["line"] + 6)]
            name = "Error" if e["name"] == "CentralityError" else e["name"]
            if not re.search(rf"\b{re.escape(name)}\b", "\n".join(lines)):
                alias = re.search(rf"\b\w+ as {re.escape(name)}\b", "\n".join(cache.get(path, [])) + "".join(
                    p.read_text() for p in path.parent.glob("mod.rs")))
                if not alias:
                    bad.append(f"{e['slug']}: {place['file']}:{place['line']} does not define {name}")
    report("source references", bad, f"{len(cache)} files")

    # Counts
    c = data["counts"]
    by = lambda f: dict(sorted(Counter(f(e) for e in symbols).items()))
    bad = []
    if c["total"] != len(symbols) or c["by_language"] != by(lambda e: e["lang"]):
        bad.append("totals differ from the symbol list")
    if c["by_domain"] != {d["id"]: sum(e["domain"] == d["id"] for e in symbols) for d in data["domains"]}:
        bad.append("domain counts differ")
    if [d["id"] for d in data["domains"]] != [d[0] for d in DOMAINS]:
        bad.append("domains differ")
    bad += [f"no symbols from {k}" for k in CRATES if not c["by_crate"].get(k)]
    report("counts match", bad, "language, crate and domain")

    # Examples
    outputs = examples.load_cache()
    makers: dict[tuple[str, str], set[str]] = {}
    for e in symbols:
        for word in re.findall(r"[A-Z]\w+", e["returns"]["type"]):
            makers.setdefault((e["lang"], word), set()).add(e["name"])
    bad = []
    for e in symbols:
        x = e["example"]
        if outputs.get(examples.digest(x["code"])) != x["output"] or not x["verified"]:
            bad.append(f"{e['slug']}: the output was not recorded for this code")
        # A result type counts as used when a function that returns it is called.
        names = {e["name"], e["owner"]} - {""} if e["kind"] in ("constructor", "property") else {e["name"]}
        if e["kind"] in ("struct", "enum", "class"):
            names |= makers.get((e["lang"], e["name"]), set())
        if not any(re.search(rf"\b{re.escape(w)}\b", x["code"]) for w in names):
            bad.append(f"{e['slug']}: the example does not use the symbol")
    report("examples have recorded output and use the symbol", bad, n)

    # House style
    llms = HERE / "astro" / "public" / "llms.txt"
    shipped = [args.catalog, llms, *sorted((HERE / "astro" / "pages").rglob("*.astro")), HERE / "INTEGRATION.md"]
    texts = {p.relative_to(HERE).as_posix() if p.is_relative_to(HERE) else str(p): p.read_text(encoding="utf-8") for p in shipped}
    texts |= {p.name: p.read_text(encoding="utf-8") for p in HERE.glob("*.py")}
    find = lambda rx, names: [f"{k}:{t.count(chr(10), 0, m.start()) + 1}: {m[0]!r}" for k, t in texts.items() if names(k) for m in rx.finditer(t)]
    report("no Unicode dots", find(DOTS, lambda k: True), f"{len(texts)} files")
    report("no hardware or home paths", find(HARDWARE, lambda k: not k.endswith((".py", ".md"))), "shipped files")
    report("no accent bars or circular markers", find(BARS, lambda k: k.endswith(".astro")) + find(CIRCLES, lambda k: k.endswith(".astro")), "Astro files")

    # llms.txt
    seen = set(re.findall(r"\(/api/([^/)]+)/\)", texts["astro/public/llms.txt"]))
    want = {e["slug"] for e in symbols if e["lang"] == "python" or not e["owner"]}
    report("llms.txt is complete", sorted(seen ^ want), f"{len(seen)} linked symbols")

    # Freshness: a second run on the same source must give the same bytes.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "catalog.json"
        run = subprocess.run([sys.executable, "-B", str(HERE / "extract_api.py"), str(args.crates), "--out", str(out), "--llms", str(Path(tmp) / "llms.txt")],
                             capture_output=True, text=True)
        bad = [run.stderr[-600:]] if run.returncode else []
        if not bad and out.read_text(encoding="utf-8") != raw:
            bad = ["the catalog differs from the source, run extract_api.py again"]
        if not bad and (Path(tmp) / "llms.txt").read_text() != texts["astro/public/llms.txt"]:
            bad = ["llms.txt differs from the source, run extract_api.py again"]
    report("regeneration is byte-identical", bad, str(args.crates.name))

    if args.dist:
        check_dist(args.dist, slugs, report)

    print(f"\n{len(symbols)} symbols: " + ", ".join(f"{v} {k}" for k, v in c["by_language"].items()))
    print("by crate:  " + ", ".join(f"{k} {v}" for k, v in c["by_crate"].items()))
    print("by domain: " + ", ".join(f"{k} {v}" for k, v in c["by_domain"].items()))
    print("PASS" if not report.failed else f"FAIL: {report.failed} checks")
    return bool(report.failed)


def check_dist(dist: Path, slugs, report: Report) -> None:
    pages = {p: p.read_text(encoding="utf-8") for p in sorted((dist / "api").rglob("*.html"))}
    names = {p.parent.name for p in pages} - {"api"}
    report("one built page per symbol", sorted(names ^ set(slugs)), f"{len(names)} pages")
    ids = {}

    def anchors(path: Path) -> set[str]:
        if path not in ids:
            ids[path] = {html.unescape(x) for x in re.findall(r'\bid="([^"]+)"', pages.get(path) or path.read_text(encoding="utf-8"))}
        return ids[path]

    bad, count = set(), 0
    for page, text in pages.items():
        for href in re.findall(r'<a\b[^>]*?href="([^"]+)"', text):
            href = html.unescape(href)
            if re.match(r"[a-z]+:", href):
                continue
            count += 1
            path, _, frag = href.partition("#")
            path = path.partition("?")[0]
            target = page if not path else dist / path.strip("/") / "index.html"
            if not target.exists() and not (dist / path.strip("/")).is_file():
                bad.add(f"{page.parent.name}: {href}")
            elif frag and frag not in anchors(target):
                bad.add(f"{page.parent.name}: missing anchor {href}")
    report("built links and anchors resolve", sorted(bad), f"{count} links")
    bad = [f"{p.parent.name}: {m[0]!r}" for p, t in pages.items() for rx in (DOTS, HARDWARE) for m in rx.finditer(t)]
    bad += [f"{p.parent.name}: rendered value missing" for p, t in pages.items() if re.search(r">\s*(undefined|null|\[object Object\])\s*<", t)]
    report("built pages follow the house style", bad, f"{len(pages)} pages")


if __name__ == "__main__":
    sys.exit(main())
