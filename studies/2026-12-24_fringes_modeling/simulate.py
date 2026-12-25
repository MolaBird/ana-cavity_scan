"""The waveguide with both grating couplers in tidy3d: can the device itself make the fringes?

    python simulate.py             estimate the cost
    python simulate.py --run       run it, write results/simulation.npz

A Gaussian beam comes down on the left coupler, y- or x-polarized. Recorded are the light that leaves
the right coupler into the same beam (the signal), the light that returns into the incoming beam, and
the modes inside the waveguide. The key of tidy3d is read from the environment: SIMCLOUD_APIKEY.
Lengths are in µm.
"""

import argparse
import tempfile
from pathlib import Path

import gdstk
import numpy as np
import tidy3d as td
import tidy3d.web as web

STUDY = Path(__file__).resolve().parent
THICKNESS = 0.8  # of the tantala, as in the design simulations
# Tantala as in sim-pcc_optimization-tidy3d (Tantala_tidy3d_Medium.pkl): n = 2.0235 at 2.923 µm
TANTALA = td.PoleResidue(
    eps_inf=1.000087351448462,
    poles=[
        (-0.6983590293578839 - 124342828321506.39j, -0.08061335833633554 + 242576768569168.53j),
        (-239.3094798938406 - 1.0443493865348474e16j, 775.5720629007392 + 1.6881011983322856e16j),
    ],
)
COUPLER_X = 28.5  # center of the couplers, left and right
WAIST = 2.3  # radius of the spot of the LMM40X objective, from sim-reflective_objective
WAVELENGTHS = np.linspace(2.75, 3.10, 281)
FREQUENCIES = td.C_0 / WAVELENGTHS
LASER = 2.922  # middle of the scan
SIZE, CENTER = (67, 10, 5.6), (0, 0, 0.3)  # suspended in air, the arms run out of the box
RUN_TIME = 10e-12  # s; a round trip in the waveguide takes 0.8 ps
SOURCE_Z, OUT_Z = 1.6, 2.2
SYMMETRY = {"y": (0, -1, 0), "x": (0, 1, 0)}  # the device and the beam are symmetric about y = 0
STEPS = 18  # grid cells per wavelength


def build(polarization: str, steps: int = STEPS) -> td.Simulation:
    cell = gdstk.read_gds(STUDY / "waveguide.gds").cells[0]
    slab = (-THICKNESS / 2, THICKNESS / 2)
    device = td.Geometry.from_gds(cell, axis=2, slab_bounds=slab, gds_layer=0)
    pulse = td.GaussianPulse.from_frequency_range(FREQUENCIES.min(), FREQUENCIES.max())
    angle = {"x": 0, "y": np.pi / 2}[polarization]
    beam = {"pol_angle": angle, "waist_radius": WAIST}
    surface = THICKNESS / 2  # the focus is on the tantala

    def beam_monitor(name: str, x: float) -> td.GaussianOverlapMonitor:
        return td.GaussianOverlapMonitor(
            name=name, center=(x, 0, OUT_Z), size=(9.5, td.inf, 0), freqs=FREQUENCIES,
            waist_distance=OUT_Z - surface, **beam,
        )

    modes = td.ModeSpec(num_modes=4, group_index_step=True)
    return td.Simulation(
        size=SIZE, center=CENTER, symmetry=SYMMETRY[polarization], run_time=RUN_TIME, shutoff=1e-5,
        grid_spec=td.GridSpec.auto(wavelength=LASER, min_steps_per_wvl=steps),
        boundary_spec=td.BoundarySpec.all_sides(td.PML()),
        structures=[td.Structure(geometry=device, medium=TANTALA)],
        sources=[
            td.GaussianBeam(
                center=(-COUPLER_X, 0, SOURCE_Z), size=(9.5, td.inf, 0), source_time=pulse,
                direction="-", waist_distance=surface - SOURCE_Z, **beam,
            )
        ],
        monitors=[
            beam_monitor("signal", COUPLER_X),
            beam_monitor("returned", -COUPLER_X),
            td.ModeMonitor(name="modes", center=(0, 0, 0), size=(0, 8, 4), freqs=FREQUENCIES, mode_spec=modes),
            td.FluxMonitor(name="guided", center=(0, 0, 0), size=(0, 8, 4), freqs=FREQUENCIES),
            td.FluxMonitor(name="up_right", center=(COUPLER_X, 0, OUT_Z), size=(9.5, td.inf, 0), freqs=FREQUENCIES),
        ],
    )  # fmt: skip


def extract(data: td.SimulationData) -> dict[str, np.ndarray]:
    """Amplitudes are relative to the incoming beam, whose power is 1."""
    modes = data["modes"]
    return {
        "signal": data["signal"].amps.sel(direction="+").values.squeeze(),
        "returned": data["returned"].amps.sel(direction="+").values.squeeze(),
        "forward": modes.amps.sel(direction="+").values, "backward": modes.amps.sel(direction="-").values,
        "n_eff": modes.n_eff.values, "n_group": modes.n_group.values,
        "guided": data["guided"].flux.values, "up_right": data["up_right"].flux.values,
    }  # fmt: skip


def main(run: bool) -> None:
    simulations = {f"fringes_{axis}": build(axis) for axis in "yx"}
    print("cells:", {name: f"{sim.num_cells / 1e6:.1f}M" for name, sim in simulations.items()})
    batch = web.Batch(simulations=simulations, folder_name="fringes_modeling", verbose=False)
    print(f"cost at most: {batch.estimate_cost(verbose=False):.2f} FlexCredits")
    if not run:
        return
    arrays = {"wavelengths": WAVELENGTHS}
    with tempfile.TemporaryDirectory() as folder:  # the full data are large; what matters is kept below
        results = batch.run(path_dir=folder)
        for name in simulations:
            data = results[name]
            print(f"{name}: field energy left at the end {float(data.field_decay[-1]):.0e} of the peak")
            arrays |= {f"{name[-1]}/{key}": value for key, value in extract(data).items()}
        del data, results
    print(f"billed: {batch.real_cost(verbose=False)} FlexCredits")
    np.savez_compressed(STUDY / "results" / "simulation.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="run it on the cloud")
    main(parser.parse_args().run)
