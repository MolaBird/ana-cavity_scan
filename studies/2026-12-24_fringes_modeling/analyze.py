"""Where do the fringes come from? Draws the two figures from results/ and prints the numbers.

    python analyze.py     after fit_scans.py and simulate.py --run

fringes_fit.png     the scan of this study with its fit, over current and wavelength
fringes_source.png  the path of the fringes against what the device and the objective can make
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from fit_scans import PATHS_CM, REFERENCE_MA, SCANS, fringes, laser_wavenumber, smooth_signal, spline_basis

STUDY = Path(__file__).resolve().parent
MAIN, *_, NO_POLARIZER = SCANS
WAVEGUIDE_CM = 52e-4  # between the couplers

# The LMM40X-P01 objective, mm from its back face: Thorlabs' Zemax file, as in sim-reflective_objective
SECONDARY_Z, SECONDARY_R = 23.37122, 1 / 0.16194251043
PRIMARY_Z, PRIMARY_R = 13.4, 1 / 0.061803551232
FOCUS_Z = 34.65967
AIR_INDEX = 1.00027

# Look of the figures: the same as in exp-cavity_scan/plotting.py
INK, GRID = "#000000", "#e6e6e6"
NICE_STEPS = (1, 2, 2.5, 5, 10)
FONTS = ["Consolas", "Aptos Mono", "DejaVu Sans Mono"]  # the first one installed
INSTALLED = {font.name for font in font_manager.fontManager.ttflist}
COLORS = ["navy", "cornflowerblue", "darkgreen", "tomato"]  # of the scans
plt.rcParams.update(
    {
        "font.family": next(font for font in FONTS if font in INSTALLED),
        "figure.facecolor": "white", "axes.edgecolor": INK, "axes.labelcolor": INK,
        "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK, "lines.linewidth": 2,
    }
)  # fmt: skip


def objective_path_cm() -> float:
    """Path difference between light that goes to the focus and back, and light that the middle of the
    secondary mirror sends straight back. Traced along the axis plane; the same for every open ray."""
    p, d, length = np.array([2.0, 0.0]), np.array([0.0, 1.0]), 0.0  # (r, z) of a ray 2 mm off the axis
    for center, radius, side in (
        (SECONDARY_Z + SECONDARY_R, SECONDARY_R, -1),
        (PRIMARY_Z + PRIMARY_R, PRIMARY_R, 1),
    ):
        q = p - [0, center]
        step = -q @ d + side * np.sqrt((q @ d) ** 2 - q @ q + radius**2)
        p, length = p + step * d, length + step
        normal = (p - [0, center]) / radius
        d = d - 2 * (d @ normal) * normal
    length += (FOCUS_Z - p[1]) / d[1]
    return AIR_INDEX * 2 * (length - SECONDARY_Z) / 10


def style(axes: Axes, x_ticks: int = 20) -> None:
    axes.xaxis.set_major_locator(MaxNLocator(x_ticks, steps=NICE_STEPS))
    if axes.get_yscale() == "linear":
        axes.yaxis.set_major_locator(MaxNLocator(8, steps=NICE_STEPS))
    axes.minorticks_on()
    axes.grid(which="major", linestyle="-", linewidth=0.8, color=GRID)
    axes.grid(which="minor", linestyle=":", linewidth=0.5, color=GRID, alpha=0.7)


def plot_measured(axes: Axes, x: np.ndarray, y: np.ndarray) -> None:
    axes.plot(x, y, color="cornflowerblue", linewidth=1, marker=".", markersize=6,
              markerfacecolor="none", markeredgecolor="navy", label="Measured")  # fmt: skip


def note(axes: Axes, text: str) -> None:
    box = {"boxstyle": "round", "facecolor": "white", "edgecolor": "lightgray", "alpha": 0.8}
    axes.text(0.015, 0.94, text, transform=axes.transAxes, verticalalignment="top", bbox=box)


def draw_fit(current_ma: np.ndarray, signal_uv: np.ndarray, p: np.ndarray, row: pd.Series) -> None:
    basis = spline_basis(current_ma)
    smooth = smooth_signal(current_ma, p, basis)
    fine = np.linspace(current_ma.min(), current_ma.max(), 4000)
    profile = spline_basis(fine) @ p[4:11]
    fine_smooth = smooth_signal(fine, p, spline_basis(fine))
    figure, (top, middle, bottom) = plt.subplots(
        3, 1, figsize=(10, 8.5), sharex=True, height_ratios=[2, 1.4, 1], layout="constrained"
    )
    plot_measured(top, current_ma, signal_uv)
    top.plot(fine, fine_smooth * (1 + fringes(fine, p)), color="tomato", linewidth=1, label="Fit")
    top.plot(fine, profile, color="black", linewidth=1, label="Fit, without water and fringes")
    top.set(ylabel="Lock-in signal R [µV]")
    top.set_title("2923-D0-U0-wg, water-vapour and fringe fit", pad=12)
    top.legend(loc="upper left")

    def to_nm(current: np.ndarray) -> np.ndarray:
        return 1e7 / laser_wavenumber(np.asarray(current, dtype=float), p)

    grid_ma = np.linspace(55, 105, 2001)
    wavelength = top.secondary_xaxis(
        "top", functions=(lambda i: np.interp(i, grid_ma, to_nm(grid_ma)), lambda w: np.interp(w, to_nm(grid_ma), grid_ma))
    )
    wavelength.set_xlabel("Vacuum wavelength [nm]")
    wavelength.xaxis.set_major_locator(MaxNLocator(10, steps=NICE_STEPS))
    wavelength.xaxis.get_major_formatter().set_useOffset(False)

    plot_measured(middle, current_ma, 100 * (signal_uv / smooth - 1))
    middle.plot(fine, 100 * fringes(fine, p), color="tomato", linewidth=1)
    middle.set(ylabel="Fringes\n[% of signal]", ylim=(-5, 8))
    note(
        middle,
        f"Fitted amplitude: {100 * row.fringe_amplitude:.1f}% of the signal\n"
        f"Fitted path:      {row.fringe_path_cm:.2f} ± {row.fringe_path_error_cm:.2f} cm, "
        f"a period of {1e7 / row.wavenumber**2 / row.fringe_path_cm:.3f} nm",
    )
    residual = signal_uv - smooth * (1 + fringes(current_ma, p))
    bottom.axhspan(-residual.std(), residual.std(), color="tomato", alpha=0.2, linewidth=0)
    bottom.plot(current_ma, residual, color="gray", linewidth=1)
    bottom.set(xlabel="Laser current [mA]", ylabel="Residual [µV]")
    note(bottom, f"Band: ± std = {residual.std():.1f} µV")
    for axes in (top, middle, bottom):
        style(axes)
    figure.savefig(STUDY / "fringes_fit.png", dpi=150)


def stray_beam_fringes(simulation: dict, wavenumber: np.ndarray, path_cm: float, power: float) -> np.ndarray:
    """The simulated device plus a second beam: `power` relative to the signal, shorter by `path_cm`."""
    order = np.argsort(1e4 / simulation["wavelengths"])
    grid, amplitude = 1e4 / simulation["wavelengths"][order], simulation["y/signal"][order]
    device = np.interp(wavenumber, grid, np.abs(amplitude)) * np.exp(
        1j * np.interp(wavenumber, grid, np.unwrap(np.angle(amplitude)))
    )
    offset = 2 * np.pi * path_cm * (wavenumber - wavenumber.mean())
    return np.abs(device * np.exp(1j * offset) + np.sqrt(power * np.mean(np.abs(device) ** 2))) ** 2


def flatten(signal: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Relative deviation in % from the best smooth baseline: the same freedom as in the fit."""
    return 100 * (signal / (basis @ np.linalg.lstsq(basis, signal)[0]) - 1)


def draw_source(scans: dict, table: pd.DataFrame, simulation: dict, objective_cm: float) -> None:
    figure, (top, middle, bottom) = plt.subplots(
        3, 1, figsize=(10, 11), height_ratios=[1.3, 1, 1.2], layout="constrained"
    )
    group_index = simulation["y/n_group"][np.argmin(abs(simulation["wavelengths"] - 2.922)), 0]
    waveguide_cm = 2 * group_index * WAVEGUIDE_CM
    device_cm = device_path_cm(simulation)

    for color, (entry, label) in zip(COLORS, SCANS.items()):
        spectrum = scans[entry]["spectrum"]
        path = table.loc[entry, "fringe_path_cm"]
        top.plot(PATHS_CM, spectrum / spectrum.max(), color=color, linewidth=1, label=f"{label}: {path:.2f} cm")
    top.axvline(waveguide_cm, color="black", linewidth=1)
    top.annotate(f"round trip in the\nwaveguide: {waveguide_cm:.3f} cm", (waveguide_cm, 0.62), (6, 0),
                 textcoords="offset points")  # fmt: skip
    top.axvline(objective_cm + device_cm, color="black", linewidth=1, linestyle="--")
    top.annotate(f"secondary mirror to chip\nand back: {objective_cm + device_cm:.2f} cm", (objective_cm, 0.62),
                 (-16, 0), textcoords="offset points", ha="right")  # fmt: skip
    top.set(xlabel="Optical path difference [cm]", ylabel="Fringe strength\n[of the maximum]", xlim=(-0.1, 14.5),
            title="Path length of the fringes in four scans")  # fmt: skip
    top.legend(loc="upper right", fontsize=9)

    wavelength_nm = 1e3 * simulation["wavelengths"]
    for axis, color in (("y", "navy"), ("x", "tomato")):
        power = 100 * np.abs(simulation[f"{axis}/signal"]) ** 2
        middle.semilogy(wavelength_nm, power, color=color, linewidth=1.5, label=f"{axis}-polarized")
    scanned = 1e7 / laser_wavenumber(np.array([62.0, 99.5]), scans[MAIN]["parameters"])
    middle.axvspan(*scanned, color="gray", alpha=0.3, linewidth=0, label="range of the fitted scan")
    middle.set(xlabel="Wavelength [nm]", ylabel="Transmission\n[%]", xlim=(2750, 3100), ylim=(1e-3, 60),
               title="Simulated device: coupler to coupler")  # fmt: skip
    middle.legend(loc="upper right", ncols=3, fontsize=9)

    p, current_ma, signal_uv = (scans[MAIN][key] for key in ("parameters", "current_ma", "signal_uv"))
    basis, wavenumber = spline_basis(current_ma), laser_wavenumber(current_ma, p)
    fine_ma = np.linspace(current_ma.min(), current_ma.max(), 4000)
    fine, fine_basis = laser_wavenumber(fine_ma, p), spline_basis(fine_ma)
    measured = 100 * (signal_uv / smooth_signal(current_ma, p, basis) - 1)
    device = flatten(stray_beam_fringes(simulation, fine, 0, 0), fine_basis)
    power = (p[12] ** 2 + p[13] ** 2) / 4
    # The path is that of the objective, not fitted; only the phase is shifted to the data
    shifts = np.linspace(0, 1 / fine.mean(), 60, endpoint=False)
    curves = [
        flatten(stray_beam_fringes(simulation, fine, objective_cm + shift, power), fine_basis) for shift in shifts
    ]
    misfits = [np.sum((np.interp(current_ma, fine_ma, curve) - measured) ** 2) for curve in curves]
    plot_measured(bottom, 1e7 / wavenumber, measured)
    bottom.plot(1e7 / fine, device, color="black", linewidth=1.5, label="Simulated device alone")
    bottom.plot(1e7 / fine, curves[int(np.argmin(misfits))], color="tomato", linewidth=1,
                label=f"... with a stray beam of {power:.0e} of the signal from the secondary mirror")  # fmt: skip
    bottom.set(xlabel="Vacuum wavelength [nm]", ylabel="Fringes\n[% of signal]", ylim=(-5, 7.5),
               title="2923-D0-U0-wg against the simulation")  # fmt: skip
    bottom.xaxis.get_major_formatter().set_useOffset(False)
    bottom.legend(loc="upper left", ncols=3, fontsize=9)
    for axes in (top, middle, bottom):
        style(axes, 15)
    figure.savefig(STUDY / "fringes_source.png", dpi=150)
    correlation = np.corrcoef(np.interp(current_ma, fine_ma, curves[int(np.argmin(misfits))]), measured)[0, 1]
    print(f"device alone over the scan: ± {np.abs(device).max():.4f} %")
    print(f"stray beam, path from the objective: correlation with the measured fringes {correlation:.2f}")


def device_path_cm(simulation: dict) -> float:
    """Group path of the light through the device: the slope of the simulated phase."""
    near = abs(simulation["wavelengths"] - 2.922) < 0.02
    wavenumber = 1e4 / simulation["wavelengths"][near]
    phase = np.unwrap(np.angle(simulation["y/signal"][near]))
    return float(np.polyfit(wavenumber - wavenumber.mean(), phase, 1)[0] / (2 * np.pi))


def main() -> None:
    table = pd.read_csv(STUDY / "results" / "fits.csv").set_index("entry")
    with np.load(STUDY / "results" / "fits.npz") as stored:
        names = ("parameters", "current_ma", "signal_uv", "spectrum")
        scans = {entry: {name: stored[f"{entry}/{name}"] for name in names} for entry in SCANS}
    with np.load(STUDY / "results" / "simulation.npz") as stored:
        simulation = dict(stored)
    objective_cm, device_cm = objective_path_cm(), device_path_cm(simulation)
    at = np.argmin(abs(simulation["wavelengths"] - 2.922))
    transmission = {axis: abs(simulation[f"{axis}/signal"][at]) ** 2 for axis in "yx"}
    weights = table.fringe_path_error_cm**-2
    print(f"measured path, weighted mean:  {(table.fringe_path_cm * weights).sum() / weights.sum():.3f} cm")
    print(f"objective, secondary to chip:  {objective_cm:.3f} cm, and {device_cm:.3f} cm in the device")
    print(f"waveguide needed for the path: {table.fringe_path_cm[MAIN] / 2 / simulation['y/n_group'][at, 0]:.2f} cm long")
    print(f"transmission at 2922 nm: y {transmission['y']:.4f}, x {transmission['x']:.6f}, "
          f"ratio {transmission['y'] / transmission['x']:.0f}, amplitudes {np.sqrt(transmission['y'] / transmission['x']):.1f}")  # fmt: skip
    print("stray power, of the signal:   ", (table.fringe_amplitude**2 / 4).map("{:.1e}".format).to_dict())
    draw_fit(scans[MAIN]["current_ma"], scans[MAIN]["signal_uv"], scans[MAIN]["parameters"], table.loc[MAIN])
    draw_source(scans, table, simulation, objective_cm)


if __name__ == "__main__":
    main()
