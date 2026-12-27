"""Generate a standalone SVG for the same abrupt change across all three seeds."""
import argparse

import numpy as np

from .fourth import locations, SEEDS, VARIANTS
from .fifth import VARIANTS as FIFTH


def timeline(variant):
    root, traces = locations(variant)
    left, right = 3800, 4600
    colors = ["#6439a6", "#c04b32", "#007570", "#2054b6"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 760" width="1100" height="760">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Helvetica,Arial,sans-serif" fill="#192d43">']

    def label(x, y, text, size=15, weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{text}</text>')

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def pos(t):
        return 180 + (t-left)*1.1

    label(30, 40, f"PPO   /   {variant}   /   C_abrupt   /   stream 0", 25, 700)
    label(30, 72, "The facility changes at request 4,000. Each tick marks one test. Model IDs start at zero.", 16)
    label(180, 111, "Bridgeport CC", 16, 700)
    label(412, 111, "Manson YI", 16, 700)
    for i, color in enumerate(colors):
        rect(660+i*102, 98, 15, 15, color)
        label(680+i*102, 111, f"Model {i}")
    for j, seed in enumerate(SEEDS):
        y = 135+j*186
        with np.load(traces / f"{variant}_{seed}.npz") as archive:
            trace = archive["stochastic_2"]
            assert np.array_equal(np.flatnonzero(np.diff(archive["facility_2"])), [3999])
        label(30, y+15, f"Seed {seed}", 18, 700)
        label(30, y+44, "Deployed")
        rect(180, y+26, 880, 116, "#f2f5fa")
        for t in range(left, right, 100):
            rect(pos(t), y+26, 1, 116, "#c8d3df")
        deployed = trace["active"][left:right]
        edges = np.r_[0, np.flatnonzero(np.diff(deployed))+1, len(deployed)]
        for a,b in zip(edges, edges[1:]):
            rect(pos(left+a), y+26, (b-a)*1.1, 22, colors[deployed[a]])
        for i, color in enumerate(colors):
            label(30, y+72+21*i, f"Test model {i}", 14)
            for t in np.flatnonzero(trace["action"][left:right] == i+1)+left:
                rect(pos(t), y+59+21*i, 1.1, 15, color)
        svg.append(f'<path d="M400 {y+18}v129" stroke="#111827" stroke-width="2" stroke-dasharray="4 3"/>')
    for t in range(left, right+1, 100):
        label(pos(t)-17, 696, str(t))
    label(180, 731, "Request index in the evaluation stream", 16)
    svg.append("</g></svg>")
    (root / f"{variant}.svg").write_text("\n".join(svg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS + FIFTH)
    timeline(parser.parse_args().variant)
