"""Regenerate the networky vector brand kit (logo-light/dark.svg are hand-written).

Run: micromamba run -n ultraplot-dev python brand/generate_brand.py
Needs fontTools, IBM Plex Sans (subtitle is outlined to paths) and rsvg-convert.
"""

import subprocess
from pathlib import Path

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
SLATE, TEAL, AMBER, TERRA = "#1B2A38", "#1D8A7E", "#E59520", "#C85A32"
PAPER, NIGHT, MIST = "#FAFBF9", "#0F1A24", "#E2E8F0"
TEAL_D, AMBER_D = "#2DD4BF", "#F59E0B"
SUBTITLE = "Reproducible network science and higher-order graphs in Rust and Python"

LIGHT = dict(ink=SLATE, teal=TEAL, amber=AMBER, bg=PAPER)
DARK = dict(ink=MIST, teal=TEAL_D, amber=AMBER_D, bg=NIGHT)

EDGES = [(12, 14, 12, 50), (12, 14, 40, 50), (40, 50, 40, 30), (40, 30, 28, 14), (40, 30, 52, 14)]
ENDS = [(12, 14), (12, 50), (40, 50), (28, 14), (52, 14)]


def mark(ink, teal, amber):
    lines = "".join(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}"/>' for a, b, c, d in EDGES)
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="4.8" fill="{ink}"/>' for x, y in ENDS)
    return (
        f'<g fill="none" stroke="{ink}" stroke-width="4.2" stroke-linecap="round" '
        f'stroke-linejoin="round">{lines}</g>{dots}'
        f'<circle cx="26" cy="32" r="4.9" fill="{teal}"/>'
        f'<circle cx="40" cy="30" r="5.1" fill="{amber}"/>'
    )


# Lowercase wordmark: monoline centerlines, baseline 0, x-height 32. (path, advance width)
GLYPHS = {
    "n": ("M0 0V-32M0-20A12 12 0 0 1 24-20V0", 24),
    "e": ("M0-16H32A16 16 0 1 0 27.3-4.7", 32),
    "t": ("M7-43V-9A9 9 0 0 0 16 0H18M0-32H18", 18),
    "w": ("M0-32L10 0L21-27L32 0L42-32", 42),
    "o": ("M0-16A16 16 0 1 0 32-16A16 16 0 1 0 0-16Z", 32),
    "r": ("M0 0V-32M0-18A14 14 0 0 1 15-32", 15),
    "k": ("M0 0V-46M21-32L0-13M7.6-19.9L23 0", 23),
    "y": ("M0-32L13 0M26-32L7.3 14", 26),
}
GAP = 12


def wordmark(ink):
    x, out = 0, []
    for ch in "networky":
        path, width = GLYPHS[ch]
        out.append(f'<path transform="translate({x} 0)" d="{path}"/>')
        x += width + GAP
    group = (
        f'<g fill="none" stroke="{ink}" stroke-width="5.6" stroke-linecap="round" '
        f'stroke-linejoin="round">{"".join(out)}</g>'
    )
    return group, x - GAP


def outlined(text, size, fill, x, y, anchor="start"):
    """Outline text with IBM Plex Sans so the SVG needs no installed font."""
    file = subprocess.check_output(
        ["fc-match", "-f", "%{file}", "IBM Plex Sans:style=Regular"], text=True
    )
    if "Plex" not in file:
        raise RuntimeError(f"IBM Plex Sans not found (got {file})")
    font = TTFont(file)
    glyphs, cmap = font.getGlyphSet(), font.getBestCmap()
    scale = size / font["head"].unitsPerEm
    pos, parts = 0, []
    for ch in text:
        name = cmap[ord(ch)]
        pen = SVGPathPen(glyphs)
        glyphs[name].draw(pen)
        if pen.getCommands():
            parts.append(f'<path transform="translate({pos} 0)" d="{pen.getCommands()}"/>')
        pos += glyphs[name].width
    x -= {"start": 0, "middle": pos * scale / 2}[anchor]
    return (
        f'<g fill="{fill}" transform="translate({x:.2f} {y}) scale({scale:.6f} {-scale:.6f})">'
        f'{"".join(parts)}</g>'
    )


def svg(name, width, height, body, label="networky", viewbox=None):
    viewbox = viewbox or f"0 0 {width} {height}"
    (HERE / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="{viewbox}" role="img" aria-label="{label}">{body}</svg>\n'
    )


def horizontal(theme):
    word, width = wordmark(theme["ink"])
    # icon spans ascender to baseline of the wordmark
    icon = mark(theme["ink"], theme["teal"], theme["amber"])
    body = f'<g transform="translate(-4 -12.2) scale(1.15)">{icon}</g><g transform="translate(82 48)">{word}</g>'
    return body, 82 + width + 6


def stacked(theme):
    word, width = wordmark(theme["ink"])
    total = width + 48
    body = (
        f'<g transform="translate({total / 2 - 70.4} 0) scale(2.2)">'
        f'{mark(theme["ink"], theme["teal"], theme["amber"])}</g>'
        f'<g transform="translate(24 180)">{word}</g>'
    )
    return body, total


def motif(theme, box, n=34, seed=7, opacity=0.55):
    """Quiet geometric proximity network filling box = (x0, y0, x1, y1)."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    pts = []
    while len(pts) < n:
        p = rng.uniform((x0, y0), (x1, y1))
        if all(np.hypot(*(p - q)) > 52 for q in pts):
            pts.append(p)
    edges = set()
    for i, p in enumerate(pts):
        for j in np.argsort([np.hypot(*(p - q)) for q in pts])[1:4]:
            edges.add(tuple(sorted((i, int(j)))))
    out = [f'<g opacity="{opacity}"><g stroke="{theme["ink"]}" stroke-width="1.4" opacity="0.45">']
    for i, j in sorted(edges):
        out.append(
            f'<line x1="{pts[i][0]:.1f}" y1="{pts[i][1]:.1f}" x2="{pts[j][0]:.1f}" y2="{pts[j][1]:.1f}"/>'
        )
    out.append("</g>")
    for i, (x, y) in enumerate(pts):
        color = theme["teal"] if i % 7 == 0 else theme["amber"] if i % 11 == 3 else theme["ink"]
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{color}"/>')
    return "".join(out) + "</g>"


def build():
    for name, ink in (("logo-mono-dark.svg", SLATE), ("logo-mono-light.svg", PAPER)):
        svg(name, 64, 64, mark(ink, ink, ink), "networky NY monogram, one ink")

    # Favicon: heavier geometry spread over more of the canvas; follows the tab theme.
    fav_lines = "M9 11V53M9 11L42 53V31L28 11M42 31L55 11"
    nodes = "".join(
        f'<circle class="ink" cx="{x}" cy="{y}" r="6.5"/>'
        for x, y in [(9, 11), (9, 53), (42, 53), (28, 11), (55, 11)]
    )
    style = (
        f"<style>.edge{{stroke:{SLATE}}}.ink{{fill:{SLATE}}}"
        f"@media (prefers-color-scheme:dark){{.edge{{stroke:{MIST}}}.ink{{fill:{MIST}}}}}</style>"
    )
    svg(
        "favicon.svg", 64, 64,
        f'{style}<path class="edge" d="{fav_lines}" fill="none" stroke-width="6.5" '
        f'stroke-linecap="round" stroke-linejoin="round"/>{nodes}'
        f'<circle cx="25.5" cy="32" r="6.5" fill="{TEAL}"/>'
        f'<circle cx="42" cy="31" r="7" fill="{AMBER}"/>',
    )

    for suffix, theme in (("light", LIGHT), ("dark", DARK)):
        body, width = horizontal(theme)
        svg(f"lockup-horizontal-{suffix}.svg", width, 72, body, viewbox=f"0 -4 {width} 72")

        body, width = stacked(theme)
        svg(f"lockup-stacked-{suffix}.svg", width, 212, body)

        lock, width = horizontal(theme)
        scale = 1.9
        banner = (
            f'<rect width="1280" height="320" fill="{theme["bg"]}"/>'
            f'<g transform="translate({640 - width * scale / 2:.1f} 62) scale({scale})">{lock}</g>'
            + outlined(SUBTITLE, 28, theme["ink"], 640, 258, "middle")
        )
        svg(f"readme-banner-{suffix}.svg", 1280, 320, banner, f"networky - {SUBTITLE}")

    lock, width = horizontal(LIGHT)
    card = (
        f'<rect width="1200" height="630" fill="{PAPER}"/>'
        + motif(LIGHT, (60, 40, 1140, 170), n=30, seed=3, opacity=0.4)
        + motif(LIGHT, (60, 480, 1140, 590), n=30, seed=11, opacity=0.4)
        + f'<g transform="translate({600 - width * 2.1 / 2:.1f} 222) scale(2.1)">{lock}</g>'
        + outlined(SUBTITLE, 28, SLATE, 600, 418, "middle")
    )
    tmp = HERE / ".og-card.svg"
    svg(tmp.name, 1200, 630, card)
    subprocess.run(["rsvg-convert", str(tmp), "-o", str(HERE / "og-card.png")], check=True)
    tmp.unlink()


if __name__ == "__main__":
    build()
