"""Render the chosen Swiss study's coordinates with Plotato and refresh Rust scores."""
import json
from pathlib import Path
import subprocess

import numpy as np
import plotato as plt

root = Path(__file__).resolve().parents[2]
out = root / "src/data"
study = root.parent / "design-mockups/04-friendly-swiss.html"
if study.is_file():
    scene, _ = json.JSONDecoder().raw_decode(study.read_text().split("z=2, D=", 1)[1])
    graph = dict(edges=scene["e"], groups=scene["g"], layouts=scene["L"])
else:
    graph = json.loads((out / "hero.json").read_text())

assert len(graph["groups"]) == 400 and len(graph["edges"]) == 1178
result = json.loads(subprocess.check_output([
    "cargo", "run", "--release", "--manifest-path", str(root / "scripts/fixtures/Cargo.toml"), "--bin", "hero"
], input=json.dumps(graph["edges"]).encode()))
(out / "club-scores.json").write_text(json.dumps(result["club"], separators=(",", ":")) + "\n")
graph["scores"] = [[float(f"{v:.11g}") for v in scores] for scores in result["scores"]]
palette = ["#1D8A7E", "#E59520", "#D4653E", "#477CA3", "#879747", "#B2687D", "#4299A4", "#866DA2"]
nodes = list(range(len(graph["groups"])))
sizes = 10 + 3 * np.array(graph["scores"][0])
for i, coords in enumerate(graph["layouts"]):
    # The study uses normalized viewport coordinates with y increasing downwards.
    points = np.array(coords) * [1, -1]
    fig, ax = plt.subplots(figsize=(8, 8))
    markers, lines, _ = ax.graph(
        graph["edges"], nodes=nodes, pos=points, node_size=sizes,
        node_color=[palette[j] for j in graph["groups"]], edge_width=0.65,
        edge_alpha=0.42, with_labels=False, rescale=False,
    )
    assert len(lines.get_offsets()) == len(graph["edges"])
    graph["layouts"][i] = (markers.get_offsets() * [1, -1]).round(5).tolist()
    if i == 3:
        (root / "public/plotato-network.svg").write_text(fig.to_svg())
(out / "hero.json").write_text(json.dumps(graph, separators=(",", ":")) + "\n")
