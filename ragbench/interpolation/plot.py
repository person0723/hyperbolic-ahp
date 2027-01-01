"""Validation curves. Small points mark the exact sweep selections, not the plotting grid."""

import csv
from pathlib import Path
import html

folder = Path(__file__).resolve().parent / "results"


def read(name):
    with (folder / name).open() as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["mode"] == "OEM" and r["k"] == "16" and r["domain"] == "pooled"
        ]


ink = "#172f45"
muted = "#546c7a"
green = "#01746c"
amber = "#b34d1e"
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="460" viewBox="0 0 1080 460" role="img" aria-label="Validation metrics by compensation, comparing Potion and MiniLM"><rect width="1080" height="460" fill="#fafcfc"/>'
]


def text(x, y, s, color=ink, size=16, anchor="start", wt=400):
    svg.append(
        f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{wt}" text-anchor="{anchor}" fill="{color}">{html.escape(s)}</text>'
    )


def line(x, y, X, Y, color, width=1, dash="none"):
    svg.append(
        f'<line x1="{x}" x2="{X}" y1="{y}" y2="{Y}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
    )


text(41, 38, "Validation   /   target dimension 16", size=23, wt=700)
for x, col, title in [
    (605, green, "Top-10 overlap"),
    (816, amber, "Labeled recall@10"),
]:
    line(x, 32, x + 30, 32, col, 3)
    text(x + 40, 38, title, col, 17, wt=600)
for enc, header, x0, lo, hi in [
    ("potion", "Potion  ·  11 calibration domains", 75, 30, 55),
    ("minilm", "MiniLM  ·  4 calibration domains", 595, 50, 80),
]:
    seq = read(enc + "_validation_curve.csv")
    pars = {r["policy"]: r for r in read(enc + "_parameters.csv")}
    text(x0, 86, header, size=18, wt=700)
    X = lambda t: x0 + 430 * float(t)
    Y = lambda v: 337 - 225 * (float(v) * 100 - lo) / (hi - lo)
    for v in range(lo, hi + 1, 5):
        y = Y(v / 100)
        line(x0, y, x0 + 430, y, "#d6e1e6")
        text(x0 - 12, y + 5, f"{v}%", muted, 14, "end")
    for t in [0, 0.25, 0.5, 0.75, 1]:
        text(X(t), 365, str(t), muted, 15, "middle")
    for metric, tag, col in [
        ("overlap10", "neighbors", green),
        ("recall10", "relevance", amber),
    ]:
        pts = " ".join(f"{X(r['alpha']):.2f},{Y(r[metric]):.2f}" for r in seq)
        svg.append(
            f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3" stroke-linejoin="round"/>'
        )
        a = float(pars[tag]["alpha"])
        x = X(a)
        y = Y(pars[tag]["val_" + metric])
        line(x, y, x, 337, col, 1.5, "4 5")
        svg.append(
            f'<circle cx="{x}" cy="{y}" r="5.5" fill="{col}" stroke="white" stroke-width="2"/>'
        )
        text(x + 7, y - 10, f"{a:.3f}", col, 16, "start", 700)
    text(x0, 388, "AHP", ink, 14, "middle", 600)
    text(x0 + 430, 388, "Norm", ink, 14, "middle", 600)
    text(x0 + 215, 392, "Compensation α", ink, 16, "middle")
text(
    540,
    438,
    "Curves sampled every 0.01. Markers show validation optima from the full event sweep. Vertical scales differ.",
    muted,
    15,
    "middle",
)
(folder / "validation.svg").write_text("\n".join(svg + ["</svg>"]) + "\n")
