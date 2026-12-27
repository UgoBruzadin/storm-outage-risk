"""The link-preview card (1200x630) for the live site: the lower-48 county map in the live map's colors, filled with
one replayed hour of 2025 so the card shows the map doing its job rather than a quiet day.

No outage outlines by default: a county already out gets no chance (the model forecasts new outages), so on a
thumbnail every outline sits on gray and reads as a miss. --rings adds them anyway.

Reads only what the site already serves (site/usa/data/map.json and replays.json), so it needs no warehouse.
Writes site/assets/social.jpg.

Usage: pixi run python scripts/make_usa_social.py [--storm 3] [--frame busiest] [--rings]
"""
import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "site" / "usa" / "data", ROOT / "site" / "assets"
URL = "ugobruzadin.github.io/storm-outage-risk"

# site/usa/usa.css, light theme
BG, INK, INK_2, MUTED, LINE = "#f9f9f7", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
IDLE, C1, C2, C3, C4, C5, OUTLINE = "#e4e3dc", "#fde0d2", "#f8b998", "#f2925f", "#c84f1f", "#6e2a0f", "#0b0b0b"
ELEVATED, HIGH = 0.10, 0.20                                    # the live alert levels (config.json)

plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})


def fill(p):
    """Chance -> color, as USA.fill in site/usa/usa.js."""
    if p >= HIGH * 1.75:
        return C5
    if p >= HIGH:
        return C4
    if p >= ELEVATED:
        return C3
    if p >= 0.05:
        return C2
    if p >= 0.02:
        return C1
    return IDLE


def albers(lon, lat, p1=29.5, p2=45.5, lon0=-96.0):
    """The site's projection (d3.geoConicEqualArea, parallels 29.5/45.5, rotated to 96°W); y points up."""
    p1, p2, lam, phi = np.radians(p1), np.radians(p2), np.radians(np.asarray(lon) - lon0), np.radians(np.asarray(lat))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho = np.sqrt(c - 2 * n * np.sin(phi)) / n
    return rho * np.sin(n * lam), -rho * np.cos(n * lam)


def rings(geometry):
    """Every outer ring of a Polygon or MultiPolygon, projected."""
    polys = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    out = []
    for poly in polys:
        ring = np.asarray(poly[0])
        x, y = albers(ring[:, 0], ring[:, 1])
        out.append(np.column_stack([x, y]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--storm", type=int, default=3, help="index into replays.json storms (3 = May 16-17)")
    ap.add_argument("--frame", default="busiest", help="frame index, or 'busiest' (most counties at Elevated+)")
    ap.add_argument("--rings", action="store_true", help="outline counties with 5%%+ of customers out")
    args = ap.parse_args()

    shapes = json.loads((DATA / "map.json").read_text())
    storm = json.loads((DATA / "replays.json").read_text())["storms"][args.storm]
    frames = storm["frames"]
    busy = lambda k: sum(v >= ELEVATED * 100 for _, v in frames[k]["p"])      # noqa: E731
    i = max(range(len(frames)), key=busy) if args.frame == "busiest" else int(args.frame)
    frame = frames[i]
    chance = dict((j, v / 100) for j, v in frame["p"])
    out = set(frame["out"]) if args.rings else set()

    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=BG)
    ax = fig.add_axes((0.0, 0.095, 1.0, 0.735))
    ax.set_axis_off()
    ax.set_aspect("equal")

    polys, colors, out_polys = [], [], []
    for j, c in enumerate(shapes["counties"]):
        for r in rings(c["g"]):
            polys.append(r)
            colors.append(fill(chance.get(j, 0)))
            if j in out:
                out_polys.append(r)
    ax.add_collection(PolyCollection(polys, facecolors=colors, edgecolors=BG, linewidths=0.15))
    ax.add_collection(PolyCollection(out_polys, facecolors="none", edgecolors=OUTLINE, linewidths=0.9))
    state_polys = [r for s in shapes["states"] for r in rings(s["g"])]
    ax.add_collection(PolyCollection(state_polys, facecolors="none", edgecolors="#ffffff", linewidths=0.8))
    ax.autoscale_view()

    fig.text(0.035, 0.915, "Will the power go out?", fontsize=34, fontweight="bold", color=INK, va="baseline")
    fig.text(0.035, 0.855, "An hourly forecast of storm power outages for every county in the lower 48 states.",
             fontsize=16, color=INK_2, va="baseline")

    # legend: the same steps as the live map
    x, y = 0.035, 0.045
    for col, label in [(C1, "2–5%"), (C2, "5–10%"), (C3, "Elevated (10%+)"), (C4, "High (20%+)")]:
        fig.patches.append(Rectangle((x, y - 0.004), 0.016, 0.03, transform=fig.transFigure, facecolor=col,
                                     edgecolor="none"))
        t = fig.text(x + 0.021, y, label, fontsize=12, color=INK_2, va="baseline")
        fig.canvas.draw()
        x = fig.transFigure.inverted().transform(t.get_window_extent().get_points())[1][0] + 0.02
    if args.rings:
        fig.patches.append(Rectangle((x, y - 0.004), 0.016, 0.03, transform=fig.transFigure, facecolor="none",
                                     edgecolor=OUTLINE, linewidth=1.2))
        fig.text(x + 0.021, y, "5%+ of customers out", fontsize=12, color=INK_2, va="baseline")

    when = datetime.strptime(frame["h"], "%Y-%m-%dT%HZ").replace(tzinfo=UTC) - timedelta(hours=5)  # CDT
    hour = when.strftime("%-I %p").replace("AM", "a.m.").replace("PM", "p.m.")
    fig.text(0.965, 0.083, f"The forecast at {hour} CDT, {when:%B} {when.day}, {when.year} (replayed)", fontsize=12,
             color=MUTED, ha="right", va="baseline")
    fig.text(0.965, 0.045, URL, fontsize=12, color=INK_2, ha="right", va="baseline", fontweight="bold")

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "social.jpg", facecolor=BG, pil_kwargs={"quality": 90})
    print(f"wrote {OUT / 'social.jpg'}: {storm['title']}, {frame['h']} ({busy(i)} counties at Elevated+)")


if __name__ == "__main__":
    main()
