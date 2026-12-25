"""Every path difference that the parts of the optical setup can make, from the layout file.

Needs the environment of tool-Olayout:
    ../../../tool-Olayout/.venv/Scripts/python layout_paths.py     writes results/layout_paths.csv

Both 2923 nm beams are followed from their fibers to the objective. A stray beam can differ from the
signal by going back and forth between two parts, by skipping what lies between two parts of an arm,
or by going from one arm to the other without reaching the chip. Lengths are in mm.
"""

import csv
import itertools
import math
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
TOOL = STUDY.parents[2] / "tool-Olayout"
sys.path.insert(0, str(TOOL))

from olayout.core import layout as layout_module  # noqa: E402
from olayout.engine.analysis import Analyzer  # noqa: E402

LAYOUT = TOOL / "breadboard-v4.olayout.json"
OBJECTIVE_TO_CHIP = 54.60  # optical path from the back face to the focus, see objective.py
INCH = 25.4


def arm(trace, labels: dict, source: str) -> list[tuple[str, tuple, float]]:
    """(part, position, path from the fiber) along one beam up to the objective."""
    segments = [s for s in trace.segments if labels[s.source] == source]
    last = next(s for s in segments if labels.get(s.end_owner) == "OBJ2")
    points = [(f"fiber of {source}", segments[0].start, 0.0)]
    return points + [(labels[s.end_owner], s.end, (s.path_start + s.length) * INCH) for s in trace.path_to(last)]


def main() -> None:
    load = getattr(layout_module, "load", None) or layout_module.Layout.load
    layout = load(LAYOUT)
    trace = Analyzer(incremental=False).run(layout).trace
    labels = {component.id: component.label for component in layout.components}
    arms = [arm(trace, labels, source) for source in ("FC3", "FC5")]

    def chord(a: tuple, b: tuple) -> float:
        return INCH * math.dist(a[1], b[1])

    rows = []
    for points in arms:
        for a, b in itertools.combinations(points, 2):
            rows.append(("back and forth", a[0], b[0], 2 * (b[2] - a[2])))
            rows.append(("skipping a part", a[0], b[0], b[2] - a[2] - chord(a, b)))
    for a, b in itertools.product(*arms):
        to_chip = [points[-1][2] + OBJECTIVE_TO_CHIP - point[2] for points, point in zip(arms, (a, b))]
        rows.append(("missing the chip", a[0], b[0], sum(to_chip) - chord(a, b)))
    with open(STUDY / "results" / "layout_paths.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["kind", "from", "to", "path_difference_mm"])
        writer.writerows((*row[:3], f"{row[3]:.1f}") for row in rows if row[3] < 200)
    for kind in dict.fromkeys(row[0] for row in rows):
        near = sorted((row for row in rows if row[0] == kind), key=lambda row: abs(row[3] - 62.5))[:3]
        print(kind + ":", ", ".join(f"{a} - {b} {length:.1f} mm" for _, a, b, length in near))


if __name__ == "__main__":
    main()
