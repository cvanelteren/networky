"""Turn example specs into complete programs, run them, and store the output."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import example_specs as S

HERE = Path(__file__).resolve().parent
CACHE = HERE / "example_outputs.json"


def digest(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()[:16]


def load_cache() -> dict[str, str]:
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


# --------------------------------------------------------------------------
# Rust


def _ok_type(returns: str) -> tuple[str, bool]:
    """Unwrap `Result<T, E>` and drop lifetimes."""
    from rust_source import split_top

    m = re.fullmatch(r"Result<(.*)>", returns)
    ok = split_top(m[1])[0] if m else returns
    return re.sub(r"<'_[^>]*>", "", ok), bool(m)


def auto_rust(entry: dict) -> str:
    """Build an example body from the signature."""
    name, owner, params = entry["name"], entry["owner"], entry["params"]
    base = entry.get("impl_of") or name
    names = {p["name"] for p in params}
    directed = owner in ("DiCentrality", "DiNetwork") or any("&DiNetwork" in p["type"] for p in params)
    hyper = owner == "Hypergraph" or any("&Hypergraph" in p["type"] for p in params)
    weighted = names & {"strength", "weight", "weight_fn", "cap_fn"}
    if base in S.FIXTURES:
        setup = S.FIXTURES[base]
    elif hyper:
        setup = S.H
    elif directed:
        setup = S.D_STRENGTH if weighted else S.D_COST if "cost" in names else S.D
    else:
        setup = S.G_STRENGTH if weighted else S.G_COST if "cost" in names else S.G
    small = "6," not in setup and "; 6]" not in setup
    args = []
    for p in params:
        if re.match(r"&(Di)?Network<|&Hypergraph<", p["type"]):
            args.append("&hg" if hyper else "&g")
            continue
        key = p["name"]
        text = S.ARGS.get(f"{base}.{key}")
        if text is None:
            text = S.ARGS.get(f"{key}_small") if small else None
        if text is None:
            text = S.ARGS.get(key)
        if text is None:
            raise KeyError(f"no example argument for {entry['symbol']}.{key}")
        args.append(text)
    ok, fallible = _ok_type(entry["returns"]["type"])
    recv = "hg" if hyper else "g"
    call = f"{recv}.{name}({', '.join(args)})" if owner else f"{name}({', '.join(args)})"
    call += "?" if fallible else ""
    if ok in S.PRINT:
        return f"{setup}\nlet out = {call};\n{S.PRINT[ok]}"
    spec = ":.3?" if "f64" in ok else ":?"
    return f'{setup}\nlet out = {call};\nprintln!("{{out{spec}}}");'


def rust_body(entry: dict) -> str:
    key = entry["symbol"]
    if key in S.RUST:
        return S.RUST[key]
    if entry.get("impl_of") and entry["impl_of"] in S.RUST and entry["owner"]:
        # Reuse the free-function program, called as a method.
        args = r"(\((?:[^()]|\([^()]*\))*\))"
        text = S.RUST[entry["impl_of"]]
        pat = re.compile(rf"\b{entry['impl_of']}\(&g(?:, )?((?:[^()]|\((?:[^()]|\([^()]*\))*\))*)\)")
        new, n = pat.subn(lambda m: f"g.{entry['name']}({m[1]})", text)
        if n:
            return new
    return auto_rust(entry)


def rust_program(body: str, exports: dict[str, str], trait: str = "") -> str:
    """Add `use` lines for every exported name the body mentions."""
    stripped = re.sub(r'r#".*?"#|"(?:\\.|[^"\\])*"|//[^\n]*', '""', body, flags=re.S)
    if any(re.search(r"\{[A-Z_]{4,}\}", x) for x in re.findall(r'"(?:\\.|[^"\\])*"', body)):
        stripped += " ".join(re.findall(r"\{([A-Z_]{4,})\}", body))
    used: dict[str, set[str]] = {}
    for m in re.finditer(r"(?<![.\w])([A-Za-z_]\w*)", stripped):
        name = m[1]
        if name not in exports or stripped[: m.start()].endswith("::"):
            continue
        after = stripped[m.end() :].lstrip()
        if name[0].islower() and not after.startswith("::" if name == "datasets" else "("):
            continue
        used.setdefault(exports[name], set()).add(name)
    if trait:
        used.setdefault("networky", set()).add(trait)
    lines = []
    for crate in sorted(used):
        names = sorted(used[crate], key=lambda n: (n[0].islower(), n))
        joined = ", ".join(names)
        if len(names) == 1:
            lines.append(f"use {crate}::{joined};")
        elif len(joined) < 84:
            lines.append(f"use {crate}::{{{joined}}};")
        else:
            rows, row = [], "    "
            for n in names:
                if len(row) + len(n) > 92:
                    rows.append(row.rstrip())
                    row = "    "
                row += f"{n}, "
            lines.append(f"use {crate}::{{\n" + "\n".join([*rows, row.rstrip()]) + "\n};")
    if "BTreeMap" in stripped:
        lines.append("use std::collections::BTreeMap;")
    needs_result = "?" in re.sub(r":[.\d]*\?", "", stripped)
    indented = "\n".join(f"    {ln}" if ln else ln for ln in body.splitlines())
    head = "\n".join(lines) + "\n\n" if lines else ""
    if needs_result:
        return f"{head}fn main() -> Result<(), Box<dyn std::error::Error>> {{\n{indented}\n    Ok(())\n}}"
    return f"{head}fn main() {{\n{indented}\n}}"


def rustfmt(programs: list[str]) -> list[str]:
    """Format every program in one rustfmt run."""
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, code in enumerate(programs):
            f = Path(tmp) / f"e{i}.rs"
            f.write_text(code + "\n")
            files.append(str(f))
        for start in range(0, len(files), 200):
            proc = subprocess.run(
                ["rustfmt", "--edition", "2024", "--config", "max_width=88", *files[start : start + 200]],
                capture_output=True, text=True)
            if proc.returncode:
                raise SystemExit(proc.stderr[:4000])
        return [Path(f).read_text().rstrip() for f in files]


def run_rust(programs: dict[str, str], crates: dict[str, Path], target: Path) -> dict[str, str]:
    """Compile all programs into one binary and capture each output."""
    work = target / "networky-api-examples"
    (work / "src").mkdir(parents=True, exist_ok=True)
    deps = []
    for lib, path in crates.items():
        text = (path / "Cargo.toml").read_text()
        pkg = re.search(r'(?m)^name = "([^"]+)"', text)[1]
        feat = ', features = ["parallel"]' if re.search(r"(?m)^parallel", text) else ""
        deps.append(f'{lib} = {{ package = "{pkg}", path = "{path}"{feat} }}')
    (work / "Cargo.toml").write_text(
        '[package]\nname = "networky-api-examples"\nversion = "0.0.0"\nedition = "2024"\n\n'
        "[workspace]\n\n[dependencies]\n" + "\n".join(deps) + "\n")
    mods, arms = [], []
    for key, code in programs.items():
        mods.append(f"mod e_{key} {{\n{code.replace('fn main()', 'pub fn main()', 1)}\n}}")
        call = f"e_{key}::main()"
        arms.append(f'        "{key}" => {call + ".unwrap()" if "fn main() -> Result" in code else call},')
    main = (
        "#![allow(unused)]\n" + "\n".join(mods) +
        "\nfn main() {\n    for key in std::env::args().skip(1) {\n"
        '        println!("\\u{1}{key}");\n        match key.as_str() {\n'
        + "\n".join(arms) + "\n            _ => unreachable!(),\n        }\n    }\n}\n")
    (work / "src" / "main.rs").write_text(main)
    env = {**os.environ, "CARGO_TARGET_DIR": str(target / "build")}
    proc = subprocess.run(["cargo", "run", "-q", "--manifest-path", str(work / "Cargo.toml"), "--", *programs],
                          capture_output=True, text=True, env=env)
    if proc.returncode:
        sys.stderr.write(proc.stderr[:12000])
        raise SystemExit("Rust examples failed")
    out = {}
    for chunk in proc.stdout.split("\x01")[1:]:
        key, _, text = chunk.partition("\n")
        out[key] = text.rstrip()
    return out


# --------------------------------------------------------------------------
# Python


RUNNER = r"""
import contextlib, io, json, sys
sys.path.insert(0, sys.argv[1])
out, failed = {}, {}
for key, code in json.load(sys.stdin).items():
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, key, "exec"), {"__name__": "__main__"})
        out[key] = buf.getvalue().rstrip()
    except Exception as err:
        failed[key] = f"{type(err).__name__}: {err}\n{code}"
print("\x01" + json.dumps({"out": out, "failed": failed}))
"""


def build_python(package: Path, binding_dir: Path, target: Path) -> Path:
    """Build the extension from source beside a copy of the package.

    The copy keeps the source tree untouched and rules out a stale extension.
    """
    env = {**os.environ, "CARGO_TARGET_DIR": str(target / "build"), "PYO3_PYTHON": sys.executable}
    proc = subprocess.run(["cargo", "build", "-q", "--release", "--locked", "--manifest-path", str(binding_dir / "Cargo.toml")],
                          capture_output=True, text=True, env=env)
    if proc.returncode:
        raise SystemExit(proc.stderr[-4000:])
    lib = re.search(r'(?ms)^\[lib\].*?^name = "([^"]+)"', (binding_dir / "Cargo.toml").read_text())[1]
    site = target / "site"
    shutil.rmtree(site, ignore_errors=True)
    shutil.copytree(package, site / package.name, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    shutil.copy(target / "build" / "release" / f"lib{lib}.so", site / package.name / f"{lib}.so")
    return site


def run_python(programs: dict[str, str], site: Path) -> dict[str, str]:
    proc = subprocess.run([sys.executable, "-B", "-c", RUNNER, str(site)], input=json.dumps(programs), capture_output=True, text=True)
    if "\x01" not in proc.stdout:
        raise SystemExit(proc.stderr[-4000:])
    res = json.loads(proc.stdout.split("\x01")[1])
    if res["failed"]:
        for text in res["failed"].values():
            sys.stderr.write(text + "\n\n")
        raise SystemExit(f"{len(res['failed'])} Python examples failed")
    return res["out"]
