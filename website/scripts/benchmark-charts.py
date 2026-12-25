"""Regenerate the inline charts from the recorded benchmark samples."""

import json
import re
import sys
from io import StringIO
from pathlib import Path

import matplotlib as mpl
import ultraplot as uplt

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "public/benchmarks/results.json").read_text())
# Initialize the plotting backend before applying per-chart theme settings.
uplt.close(uplt.subplots()[0])
plots = {}
for task in dict.fromkeys(r["task"] for r in data["rows"]):
    rows = [r for r in data["rows"] if r["task"] == task]
    times = [r[lib] for r in rows for lib in ["networky", "networkx"]]
    ticks = [
        10.0**p for p in range(-4, 6) if min(times) * 0.58 < 10.0**p < max(times) * 1.8
    ]
    slug = task.lower().replace(" ", "-")
    with mpl.rc_context(
        {
            "svg.hashsalt": slug,
            "svg.fonttype": "none",
            "axes.edgecolor": "#415058",
            "axes.labelcolor": "#d4d7d4",
            "xtick.color": "#a4b2b9",
            "ytick.color": "#a4b2b9",
            "grid.color": "#2c3b44",
            "figure.facecolor": "#101b24",
            "axes.facecolor": "#101b24",
        }
    ):
        fig, ax = uplt.subplots(refwidth=3.45, refaspect=1.38)
        for lib, color, marker in [
            ("networky", "#5cdbc0", "s"),
            ("networkx", "#f4b65b", "D"),
        ]:
            ax.plot(
                range(len(rows)),
                [r[lib] for r in rows],
                color=color,
                marker=marker,
                markersize=5.5,
                linewidth=1.85,
            )
        ax.format(
            xlim=(-0.2, 4.2),
            yscale="log",
            ylim=(min(times) * 0.56, max(times) * 1.86),
            xticks=list(range(len(rows))),
            xticklabels=[str(r["nodes"]) for r in rows],
            yticks=ticks,
            yticklabels=[f"{v:g}" for v in ticks],
            xlabel="Nodes",
            ylabel="Median time (ms)",
            grid=True,
            gridalpha=1.0,
            xminorlocator="null",
            yminorlocator="null",
            ticklen=0,
            labelsize=11,
            ticklabelsize=10,
            gridcolor="#2c3b44",
        )
        output = StringIO()
        fig.save(output, format="svg", transparent=True)
        if len(sys.argv) > 1:
            fig.save(Path(sys.argv[1]) / (slug + ".png"), dpi=150)
        uplt.close(fig)
        svg = output.getvalue().split("<svg ", 1)[1]
        svg = re.sub(
            r"<metadata>.*?</metadata>|<style.*?</style>|<!--.*?-->",
            "",
            svg,
            flags=re.DOTALL,
        )
        svg = re.sub(
            r'\b(id="|href="#|url\(#)', lambda m, slug=slug: m[1] + slug + "-", svg
        )
        svg = re.sub(r"\s+", " ", svg)
        svg = re.sub(r'font-family:[^;"]+', "font-family:Inter,Arial,sans-serif", svg)
        # UltraPlot resets its foreground on SVG export. Inherit the page contrast.
        svg = svg.replace("#22252a", "var(--mist)").replace("#ffffff", "var(--plate)")
        plots[task] = '<svg aria-hidden="true" ' + svg.strip()

(root / "src/data/benchmark-charts.json").write_text(json.dumps(plots, indent=2) + "\n")
