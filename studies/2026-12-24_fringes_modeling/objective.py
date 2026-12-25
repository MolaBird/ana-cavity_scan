"""The stray beam of the objective against the signal through the device, both from first principles.

    python objective.py            the stray beam, and the cost of the simulation
    python objective.py --run      the signal as well: tidy3d, writes results/objective.npz

Signal: the input beam is focused on the left coupler, and what leaves the right one goes back through
the objective into the output beam. Stray beam: the middle of the secondary mirror, which sends light
of the input beam straight back into the output beam. Both are amplitudes for an input power of 1.
Lengths are in mm, in the simulation in µm; z of the objective counts from its back face.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import tidy3d as td
import tidy3d.web as web

from simulate import COUPLER_X, STEPS, STUDY, SYMMETRY, TANTALA, THICKNESS

# LMM40X-P01, from Thorlabs' Zemax file: the values of sim-reflective_objective/lmm40x.py
SECONDARY_Z, SECONDARY_R, SECONDARY_RIM = 23.37122, 6.175, 2.6
FOCUS_PATH = 54.6023  # back face to focus along any open ray
CROSSING_Z = 27.07  # entrance pupil, where the two beams cross
FOCAL_LENGTH, PUPIL_IN, PUPIL_OUT = 5.027, 1.22, 2.55  # the pupil is open between these radii

BEAM = 2.2  # 1/e² radius of both beams at the objective, from breadboard-v4.olayout.json
FIELD_ANGLE = 5.669e-3  # rad, of each beam: 28.5 µm on the chip
AIR = 1.00027
WAVELENGTHS = np.linspace(2.9203, 2.9247, 9)  # µm, the range of the scan
SHIFTS = np.array([(d, 0.0) for d in range(-4, 5)] + [(0.0, d) for d in range(-4, 5)])  # µm, of the output spot
SURFACE, SOURCE_Z, OUT_Z = THICKNESS / 2, 1.6, 2.2  # µm


def stray_amplitude(wavelength_um: float, radius: float = BEAM, offset: float = 0.0, tilt: float = 0.0) -> complex:
    """Input beam -> secondary mirror -> output beam: the overlap of both beams on the mirror surface.

    `offset` shifts both beams sideways, `tilt` turns the output beam. The phase counts from the back face.
    """
    k = 2 * np.pi * AIR / (wavelength_um * 1e-3)
    rings, angles = 12000, 48
    r = (np.arange(rings)[:, None] + 0.5) * SECONDARY_RIM / rings
    angle = (np.arange(angles) + 0.5) * 2 * np.pi / angles
    x, y = r * np.cos(angle), r * np.sin(angle)
    z = SECONDARY_Z + SECONDARY_R - np.sqrt(SECONDARY_R**2 - r**2)
    amplitude, phase = 1.0, 0.0
    for theta in (FIELD_ANGLE, -FIELD_ANGLE + tilt):
        across = x - offset - theta * (z - CROSSING_Z)
        amplitude = amplitude * np.sqrt(2 / np.pi) / radius * np.exp(-(across**2 + y**2) / radius**2)
        phase = phase + theta * x + (1 - theta**2 / 2) * z
    area = r * (SECONDARY_RIM / rings) * (2 * np.pi / angles)
    return complex(np.sum(amplitude * np.exp(1j * k * phase) * area))


def group_path(wavelength_um: np.ndarray, amplitude: np.ndarray, near: float) -> float:
    """Optical path in mm from the slope of the phase; `near` keeps the phase from slipping."""
    wavenumber = 1e3 / wavelength_um
    phase = np.unwrap(np.angle(amplitude * np.exp(-2j * np.pi * near * wavenumber)))
    return near + np.polyfit(wavenumber - wavenumber.mean(), phase, 1)[0] / (2 * np.pi)


def spot(x: np.ndarray, y: np.ndarray, height: float, polarization: str, wavelength_um: float) -> tuple:
    """E and H [3, x, y] of the focused beam going down, `height` µm above its focus. Input power 1 W.

    Sum of plane waves over the open pupil: the sine condition holds to 1e-4 in this objective, so a ray
    at radius h arrives at sin(theta) = h / f. The three vanes (5% of the area) are left out.
    """
    k = 2 * np.pi / wavelength_um
    step = 0.05  # mm in the pupil
    grid = np.arange(-PUPIL_OUT, PUPIL_OUT + step, step)
    px, py = (axis.ravel() for axis in np.meshgrid(grid, grid, indexing="ij"))
    h = np.hypot(px, py)
    inside = (h >= PUPIL_IN) & (h <= PUPIL_OUT)
    px, py, h = px[inside], py[inside], h[inside]
    sine, zero = h / FOCAL_LENGTH, np.zeros_like(h)
    cosine = np.sqrt(1 - sine**2)
    outward = np.stack([px / h, py / h, zero])
    down = np.stack([zero, zero, zero - 1])
    around = np.stack([-py / h, px / h, zero])
    travel = cosine * down - sine * outward
    axis = "xy".index(polarization)
    field = around[axis] * around + outward[axis] * (cosine * outward + sine * down)
    # V/µm for 1 W in a Gaussian beam, times the change of density of the rays
    peak = np.sqrt(2 * td.ETA_0 * 2 / np.pi) / (BEAM * 1e3)
    weight = peak * np.exp(-(h**2) / BEAM**2) / np.sqrt(cosine) / (FOCAL_LENGTH * 1e3)
    weight = -1j / wavelength_um * weight * (step * 1e3) ** 2 * np.exp(1j * k * travel[2] * height)
    along_x, along_y = np.exp(1j * k * np.outer(x, travel[0])), np.exp(1j * k * np.outer(y, travel[1]))
    electric = np.stack([(along_x * (weight * part)) @ along_y.T for part in field])
    magnetic = np.stack([(along_x * (weight * part)) @ along_y.T for part in np.cross(travel.T, field.T).T])
    return electric, magnetic / td.ETA_0


def coupled(e: np.ndarray, h: np.ndarray, mode_e: np.ndarray, mode_h: np.ndarray, area: float) -> complex:
    """Amplitude of the rising field (e, h) in the beam whose falling version is (mode_e, mode_h)."""
    flux = (mode_e[0] * h[1] - mode_e[1] * h[0]) - (e[0] * mode_h[1] - e[1] * mode_h[0])
    return complex(flux.sum() * area / 4)


def build(polarization: str, mirror: bool = False) -> td.Simulation:
    x, y = np.arange(-6.5, 6.51, 0.1), np.arange(-5.5, 5.51, 0.1)
    frequency = td.C_0 / WAVELENGTHS.mean()
    electric, magnetic = spot(x, y, SOURCE_Z - SURFACE, polarization, WAVELENGTHS.mean())
    coords = {"x": x, "y": y, "z": [0.0], "f": [frequency]}
    fields = {
        f"{letter}{axis}": td.ScalarFieldDataArray(field[i][:, :, None, None], coords=coords)
        for letter, field in (("E", electric), ("H", magnetic))
        for i, axis in enumerate("xy")
    }
    source = td.CustomFieldSource(
        center=(-COUPLER_X, 0, SOURCE_Z), size=(13, 11, 0), field_dataset=td.FieldDataset(**fields),
        source_time=td.GaussianPulse(freq0=frequency, fwidth=frequency / 20),
    )  # fmt: skip
    if mirror:
        geometry, medium = td.Box(center=(0, 0, 0), size=(td.inf, td.inf, THICKNESS)), td.PEC
    else:
        import gdstk

        cell = gdstk.read_gds(STUDY / "waveguide.gds").cells[0]
        geometry = td.Geometry.from_gds(cell, axis=2, slab_bounds=(-SURFACE, SURFACE), gds_layer=0)
        medium = TANTALA
    size, center = ((14, 12, 3.4), (-COUPLER_X, 0, 1.4)) if mirror else ((71, 12, 5.8), (0, 0, 0.3))
    return td.Simulation(
        size=size, center=center, symmetry=SYMMETRY[polarization], run_time=1e-12 if mirror else 10e-12, shutoff=1e-5,
        grid_spec=td.GridSpec.auto(wavelength=WAVELENGTHS.mean(), min_steps_per_wvl=STEPS),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        structures=[td.Structure(geometry=geometry, medium=medium)], sources=[source],
        monitors=[td.FieldMonitor(name="up", center=(0, 0, OUT_Z), size=(td.inf, td.inf, 0),
                                  freqs=td.C_0 / WAVELENGTHS)],
    )  # fmt: skip


def signal_amplitudes(data: td.SimulationData, polarization: str, at_x: float) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude in the output beam focused at x = at_x: for every wavelength, and at the middle one for
    every one of SHIFTS."""
    step = 0.1
    x, y = np.arange(at_x - 6.4, at_x + 6.41, step), np.arange(-5.4, 5.41, step)
    up = data["up"]
    at = {"x": x, "y": y}
    e, h = (np.stack([up.field_components[f"{letter}{axis}"].squeeze("z").interp(**at).transpose("f", "x", "y").values
                      for axis in "xy"]) for letter in "EH")  # fmt: skip
    order = np.argsort(td.C_0 / up.Ex.f.values)

    def amplitude(i: int, dx: float = 0.0, dy: float = 0.0) -> complex:
        mode = spot(x - at_x - dx, y - dy, OUT_Z - SURFACE, polarization, WAVELENGTHS[i])
        return coupled(e[:, order[i]], h[:, order[i]], *mode, step**2)

    spectrum = np.array([amplitude(i) for i in range(len(WAVELENGTHS))])
    return spectrum, np.array([amplitude(len(WAVELENGTHS) // 2, *shift) for shift in SHIFTS])


def main(run: bool) -> None:
    stray = np.array([stray_amplitude(w) for w in WAVELENGTHS])
    path = group_path(WAVELENGTHS, stray, 2 * SECONDARY_Z)
    print(f"stray beam: {np.mean(abs(stray) ** 2):.2e} of the input power, path {path:.2f} mm")
    simulations = {"objective_y": build("y"), "objective_x": build("x"), "objective_mirror": build("y", mirror=True)}
    batch = web.Batch(simulations=simulations, folder_name="fringes_modeling", verbose=False)
    print(f"cost at most: {batch.estimate_cost(verbose=False):.2f} FlexCredits")
    if not run:
        return
    arrays = {"wavelengths": WAVELENGTHS, "stray": stray, "shifts": SHIFTS}
    with tempfile.TemporaryDirectory() as folder:
        results = batch.run(path_dir=folder)
        for name in simulations:
            data, axis = results[name], name.split("_")[1]
            at_x = -COUPLER_X if axis == "mirror" else COUPLER_X
            spectrum, shifted = signal_amplitudes(data, "y" if axis == "mirror" else axis, at_x)
            arrays |= {axis: spectrum, f"{axis}_shifted": shifted}
        del data, results
    print(f"billed: {batch.real_cost(verbose=False)} FlexCredits")
    np.savez_compressed(STUDY / "results" / "objective.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="run the simulation on the cloud")
    main(parser.parse_args().run)
