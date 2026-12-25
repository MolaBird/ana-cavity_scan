"""Clean the clip of the layout: Fab-2_waveguide-clip.gds -> waveguide.gds.

The clip is right but raw: 75 abutting pieces with 1 nm cracks, far from the origin, cut at different
distances from the two couplers. Here every layer is merged, the cracks are closed, the device is
centred at the origin along x, and the support arms are made equally long.
Layer 0 is the tantala, layer 1 the edges of the undercut window (only partly in the clip).
"""

from pathlib import Path

import gdstk

STUDY = Path(__file__).resolve().parent
CENTER = (-1900.0, 75.0)  # of the waveguide in the clip
CRACK = 0.002  # µm, closed by growing and shrinking
ARM_END = 34.0  # µm from the center: the longer arms in the clip, on the right
GRID = 1e-3  # µm


def main() -> None:
    clip = gdstk.read_gds(STUDY / "Fab-2_waveguide-clip.gds").top_level()[0]
    library = gdstk.Library("waveguide", unit=1e-6, precision=1e-9)
    cell = library.new_cell("WAVEGUIDE")
    for layer in (0, 1):
        pieces = [p.copy().translate(-CENTER[0], -CENTER[1]) for p in clip.polygons if p.layer == layer]
        if layer == 0:  # the arms on the left are cut 1 µm shorter
            pieces += [gdstk.rectangle((-ARM_END, y), (-32, y + 0.5)) for y in (-1.5, 1.0)]
        grown = gdstk.offset(pieces, CRACK, use_union=True, precision=GRID / 10)
        merged = gdstk.offset(grown, -CRACK, use_union=True, precision=GRID / 10)
        for polygon in merged:
            polygon.layer = layer
        cell.add(*merged)
    library.write_gds(STUDY / "waveguide.gds", max_points=8190)

    result = gdstk.read_gds(STUDY / "waveguide.gds").cells[0]
    tantala = [p for p in result.polygons if p.layer == 0]
    old = gdstk.boolean([p for p in clip.polygons if p.layer == 0], [], "or", precision=GRID / 10)
    moved = [p.copy().translate(-CENTER[0], -CENTER[1]) for p in old]
    changed = gdstk.boolean(moved, tantala, "xor", precision=GRID / 10)
    print(f"{len(clip.polygons)} polygons -> {len(result.polygons)}, box {result.bounding_box()}")
    print(f"tantala changed by {sum(p.area() for p in changed):.4f} um2, of which the arms are 1.0")


if __name__ == "__main__":
    main()
