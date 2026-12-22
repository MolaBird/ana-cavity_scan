"""Are the dips in the S1-D1-waveguide current scan absorption by water vapour in the air?

    python fit_water_lines.py           fit, print the tables, draw water_lines_fit.png
    python fit_water_lines.py --save    the same, then save it all as a datman entry

The model is a smooth laser power curve, times the absorption of the water in the beam path, times
interference fringes, which are a sinusoid in the wavenumber:

    signal(I) = baseline(I) * exp(-water_column * cross_section(wavenumber(I))) * fringes(I)
    fringes(I) = 1 + amplitude * cos(2 pi * path * wavenumber(I) + phase)

Read `main` first: it lists the steps in order. A run takes about a minute.
ANALYSIS.md discusses the results.
Units are in the names: ma = mA, uv = µV rms, nm = vacuum wavelength; wavenumbers are in cm^-1.
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import datman as dm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import voigt_profile

RAW_ENTRY = "20261218-153332-0dn6"  # exp-cavity_scan: S1-D1-waveguide, full range, y-polarizer
RESULT_NAME = "S1-D1-waveguide dips, water-vapour and fringe fit"  # of the entry and the figure

STUDY = Path(__file__).resolve().parent
REFERENCE = STUDY / "reference"  # HITRAN lines and photos of the laser's spec sheet
FIGURE_FILE = STUDY / "water_lines_fit.png"
# One array each for the center, strength, pressure broadening and pressure shift of the lines
WATER_LINES = np.loadtxt(
    REFERENCE / "hitran_h2o_lines.csv", delimiter=",", skiprows=1, usecols=range(4), unpack=True
)

# Air in the beam path: ASSUMED, none of it was measured
AIR_TEMPERATURE_C = 22.0
AIR_TEMPERATURE_K = AIR_TEMPERATURE_C + 273.15
AIR_PRESSURE_ATM = 0.83  # typical for the altitude of Colorado; see pressure_table
AIR_HUMIDITY_PERCENT = 30.0  # not used by the fit, only to turn its water column into a path

SATURATED_VAPOUR_PA = 2645.0  # of water at AIR_TEMPERATURE_C
WATER_MASS_G_PER_MOL = 18.01
BOLTZMANN_J_PER_K = 1.380649e-23
SPEED_OF_LIGHT_CM_PER_S = 2.99792458e10

# Fit
FIT_FROM_MA = 62.0  # the dips are above this current
BASELINE_KNOTS_MA = np.linspace(62, 97.5, 7)
BASELINE_KIND = "cubic-spline"  # what `baseline` computes, for the legend and the metadata
TUNING_REFERENCE_MA = 80.0  # the tuning curve is expanded around this current
NOISE_UV = 12.0  # residuals well above this count less (soft L1 loss)
START_WAVENUMBERS = np.arange(3419.5, 3424.5, 0.1)  # tried one by one for the laser at 80 mA
FRINGE_PATHS_CM = np.arange(1, 15, 0.02)  # searched; the points are too sparse to see beyond 18
BOOTSTRAP_SCANS = 100  # random scans that give the error of the pressure

# Look of the figure: the same as in exp-cavity_scan/plotting.py
INK, GRID = "#000000", "#e6e6e6"
NICE_STEPS = (1, 2, 2.5, 5, 10)  # tick spacings, times a power of ten
plt.rcParams.update(
    {
        "font.family": ["Consolas", "Aptos Mono", "DejaVu Sans Mono"],  # the first one installed
        "figure.facecolor": "white",
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.titlesize": 15,
        "axes.labelsize": 15,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.axisbelow": True,
        "xtick.color": INK,
        "ytick.color": INK,
        "lines.linewidth": 2,
    }
)


# --- model ---------------------------------------------------------------------------------------


class Scan(NamedTuple):
    """The measurement, in the order of the current."""

    current_ma: np.ndarray
    signal_uv: np.ndarray


class Fringes(NamedTuple):
    """Interference of two beams: a sinusoid in the wavenumber, relative to the signal."""

    path_cm: float  # optical path difference of the two beams; the period is 1 / path_cm in cm^-1
    cosine: float  # the amplitude, split into its cosine and sine part: this fits better than an
    sine: float  # amplitude and a phase. The phase is zero at TUNING_REFERENCE_MA


class Parameters(NamedTuple):
    """What the fit adjusts."""

    wavenumber: float  # of the laser at TUNING_REFERENCE_MA, cm^-1
    slope: float  # decrease of the wavenumber with current, cm^-1/mA
    curvature: float  # cm^-1/mA^2
    water_column_1e20: float  # water molecules in the beam path, 1e20/cm^2
    baseline_uv: np.ndarray  # signal without water at BASELINE_KNOTS_MA
    fringes: Fringes | None = None  # None: only in the first step, before add_fringes


def to_vector(parameters: Parameters) -> np.ndarray:
    """The flat array that least_squares works on. It is shorter when there are no fringes."""
    *others, fringes = parameters
    return np.hstack([*others, fringes or ()])


def from_vector(vector: np.ndarray) -> Parameters:
    """The inverse of to_vector."""
    scalars, baseline_uv, fringes = np.split(vector, [4, 4 + len(BASELINE_KNOTS_MA)])
    return Parameters(*scalars, baseline_uv, Fringes(*fringes) if len(fringes) else None)


def cross_section(wavenumber: np.ndarray, pressure_atm: float = AIR_PRESSURE_ATM) -> np.ndarray:
    """Absorption cross-section of water in air, cm^2 per molecule: a sum of Voigt profiles."""
    center, strength, broadening, shift = WATER_LINES
    doppler_hwhm = center * 3.581e-7 * np.sqrt(AIR_TEMPERATURE_K / WATER_MASS_G_PER_MOL)
    doppler_sigma = doppler_hwhm / np.sqrt(2 * np.log(2))
    detuning = wavenumber[:, np.newaxis] - (center + shift * pressure_atm)  # one column per line
    profiles = voigt_profile(detuning, doppler_sigma, broadening * pressure_atm)
    return (strength * profiles).sum(axis=1)


def laser_wavenumber(current_ma: np.ndarray, parameters: Parameters) -> np.ndarray:
    offset_ma = current_ma - TUNING_REFERENCE_MA
    decrease = parameters.slope * offset_ma + parameters.curvature * offset_ma**2
    return parameters.wavenumber - decrease


def baseline(current_ma: np.ndarray, baseline_uv: np.ndarray) -> np.ndarray:
    """The signal without water: a smooth curve through the values at the knots."""
    return CubicSpline(BASELINE_KNOTS_MA, baseline_uv)(current_ma)


def fringe_waves(wavenumber_offset: np.ndarray, path_cm: float) -> np.ndarray:
    """Two columns, the cosine and the sine of the fringes, over the offset from a wavenumber."""
    phase = 2 * np.pi * path_cm * wavenumber_offset
    return np.column_stack([np.cos(phase), np.sin(phase)])


def fringe_factor(wavenumber: np.ndarray, parameters: Parameters) -> np.ndarray | float:
    """What the fringes multiply the signal with: a sinusoid around 1."""
    if parameters.fringes is None:
        return 1.0
    path_cm, *amplitudes = parameters.fringes
    return 1 + fringe_waves(wavenumber - parameters.wavenumber, path_cm) @ amplitudes


def fringe_period_ma(current_ma: float, parameters: Parameters) -> float:
    """The fringe period in mA. It changes over the scan, since the laser does not tune linearly."""
    offset_ma = current_ma - TUNING_REFERENCE_MA
    wavenumber_per_ma = parameters.slope + 2 * parameters.curvature * offset_ma
    return float(1 / (parameters.fringes.path_cm * wavenumber_per_ma))


def model_signal(
    current_ma: np.ndarray, parameters: Parameters, pressure_atm: float = AIR_PRESSURE_ATM
) -> np.ndarray:
    wavenumber = laser_wavenumber(current_ma, parameters)
    absorption = cross_section(wavenumber, pressure_atm)
    transmission = np.exp(-parameters.water_column_1e20 * 1e20 * absorption)
    profile = baseline(current_ma, parameters.baseline_uv)
    return profile * transmission * fringe_factor(wavenumber, parameters)


# --- fit -----------------------------------------------------------------------------------------


def load_scan(raw: dm.Entry) -> Scan:
    """The points of the raw entry in the fitted range."""
    table = raw.read("scan.csv").sort_values("current_ma")
    fitted = table[table["current_ma"] > FIT_FROM_MA]
    return Scan(fitted["current_ma"].to_numpy(), fitted["r"].to_numpy() * 1e6)


def rms(residual: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(residual))))


def bounds_around(start: Parameters, wavenumber_range: float) -> tuple[np.ndarray, np.ndarray]:
    """Limits of the fit: the wavenumber (and the fringe path) near the start, the rest wide."""
    knots = np.ones_like(BASELINE_KNOTS_MA)
    lower = Parameters(start.wavenumber - wavenumber_range, 0.105, -0.002, 0, 0 * knots)
    upper = Parameters(start.wavenumber + wavenumber_range, 0.150, 0.002, 5, 900 * knots)
    if start.fringes:
        path_cm = start.fringes.path_cm
        lower = lower._replace(fringes=Fringes(path_cm - 0.3, -0.3, -0.3))
        upper = upper._replace(fringes=Fringes(path_cm + 0.3, 0.3, 0.3))
    return to_vector(lower), to_vector(upper)


def fit_signal(
    scan: Scan,
    start: Parameters,
    wavenumber_range: float,
    pressure_atm: float = AIR_PRESSURE_ATM,
) -> tuple[Parameters, float]:
    """The best parameters near `start`, and the rms of what they leave unexplained in µV.

    Fringes are fitted if `start` has them.
    """

    def residual_uv(vector: np.ndarray) -> np.ndarray:
        return model_signal(scan.current_ma, from_vector(vector), pressure_atm) - scan.signal_uv

    result = least_squares(
        lambda vector: residual_uv(vector) / NOISE_UV,
        to_vector(start),
        bounds=bounds_around(start, wavenumber_range),
        loss="soft_l1",
    )
    return from_vector(result.x), rms(residual_uv(result.x))


def scan_start_wavenumbers(scan: Scan) -> list[tuple[Parameters, float]]:
    """One fit from every start wavenumber, so that the line assignment is found, not put in."""
    smoothed_uv = np.interp(BASELINE_KNOTS_MA, scan.current_ma, scan.signal_uv)

    def fit_from(wavenumber: float) -> tuple[Parameters, float]:
        start = Parameters(wavenumber, 0.128, 0.0, 0.3, smoothed_uv * 1.02)
        return fit_signal(scan, start, wavenumber_range=0.1)

    return [fit_from(wavenumber) for wavenumber in START_WAVENUMBERS]


def strongest_fringes(scan: Scan, best: Parameters) -> Fringes:
    """The fringes that explain most of the residual of a fit without them."""
    relative_residual = scan.signal_uv / model_signal(scan.current_ma, best) - 1
    wavenumber_offset = laser_wavenumber(scan.current_ma, best) - best.wavenumber

    def fit_amplitudes(path_cm: float) -> tuple[Fringes, float]:
        waves = fringe_waves(wavenumber_offset, path_cm)
        amplitudes = np.linalg.lstsq(waves, relative_residual)[0]
        return Fringes(path_cm, *amplitudes), rms(relative_residual - waves @ amplitudes)

    return min(map(fit_amplitudes, FRINGE_PATHS_CM), key=lambda fit: fit[1])[0]


def add_fringes(scan: Scan, best: Parameters) -> tuple[Parameters, float]:
    """The fit repeated with fringes. Everything is adjusted again, not only the fringes."""
    start = best._replace(fringes=strongest_fringes(scan, best))
    return fit_signal(scan, start, wavenumber_range=0.5)


def fit_with_free_pressure(scan: Scan, best: Parameters) -> float:
    """The air pressure in atm that the line widths ask for, instead of the assumed one."""

    def residual(vector: np.ndarray) -> np.ndarray:
        *parameters, pressure_atm = vector
        model_uv = model_signal(scan.current_ma, from_vector(np.array(parameters)), pressure_atm)
        return (model_uv - scan.signal_uv) / NOISE_UV

    lower, upper = bounds_around(best, 0.5)
    result = least_squares(
        residual,
        np.r_[to_vector(best), AIR_PRESSURE_ATM],
        bounds=(np.r_[lower, 0.02], np.r_[upper, 3.0]),
        loss="soft_l1",
    )
    return float(result.x[-1])


def bootstrap_error(estimate: Callable[[Scan], float], scan: Scan) -> float:
    """Statistical error of an estimate: its spread over scans drawn at random from the points."""
    random = np.random.default_rng(seed=0)
    points = len(scan.current_ma)

    def draw_scan() -> Scan:
        drawn = np.sort(random.integers(points, size=points))  # some twice, others not at all
        return Scan(scan.current_ma[drawn], scan.signal_uv[drawn])

    return float(np.std([estimate(draw_scan()) for _ in range(BOOTSTRAP_SCANS)]))


# --- spec sheet of the laser ---------------------------------------------------------------------


def spec_sheet_tuning() -> tuple[np.poly1d, np.poly1d]:
    """Wavelength in nm as a function of current in mA, at 20 and at 25 C.

    Marker positions read by eye from reference/spec_sheet_wavelength_vs_current.png, enlarged 3x.
    """
    current_ma = np.array([30, 50, 60, 70, 80, 90, 100])
    x_px = np.array([425, 586, 666, 745, 824, 902, 981])
    y_px_at_20c = np.array([372, 328, 307, 282, 253, 224, 193])
    y_px_at_25c = np.array([337, 293, 271, 243, 217, 189, 158])

    # The photo is slightly tilted, so the height of a grid line depends on x
    y_px_of_2930nm = 85 - 4.0 * (x_px - 250) / 888
    y_px_of_2915nm = 436 - 7.3 * (x_px - 250) / 888

    def tuning_curve(y_px: np.ndarray) -> np.poly1d:
        wavelength_nm = 2930 - 15 * (y_px - y_px_of_2930nm) / (y_px_of_2915nm - y_px_of_2930nm)
        return np.poly1d(np.polyfit(current_ma, wavelength_nm, 2))

    return tuning_curve(y_px_at_20c), tuning_curve(y_px_at_25c)


# --- results -------------------------------------------------------------------------------------


def water_path_m(parameters: Parameters) -> float:
    """Length of the path through air of the assumed humidity that holds the fitted water."""
    vapour_pa = AIR_HUMIDITY_PERCENT / 100 * SATURATED_VAPOUR_PA
    molecules_per_cm3 = vapour_pa / (BOLTZMANN_J_PER_K * AIR_TEMPERATURE_K) / 1e6
    return float(parameters.water_column_1e20 * 1e20 / molecules_per_cm3 / 100)


def line_table(scan: Scan, best: Parameters) -> pd.DataFrame:
    """Every water peak the laser passes: fitted current and depth, and where the sheet puts it."""
    current_ma = np.linspace(FIT_FROM_MA, scan.current_ma.max(), 36001)
    passed = laser_wavenumber(current_ma, best)
    wavenumbers = np.arange(passed.min(), passed.max(), 0.001)
    peaks = wavenumbers[find_peaks(cross_section(wavenumbers))[0]][::-1]
    sheet_20c, sheet_25c = spec_sheet_tuning()
    sheet_current_ma = np.linspace(40, 100, 6001)

    def describe(peak: float) -> dict[str, float]:
        wavelength_nm = 1e7 / peak
        fitted_ma = current_ma[np.argmin(abs(passed - peak))]
        optical_depth = best.water_column_1e20 * 1e20 * cross_section(np.array([peak]))[0]

        def sheet_ma(curve: np.poly1d) -> float:
            return sheet_current_ma[np.argmin(abs(curve(sheet_current_ma) - wavelength_nm))]

        cold_nm, warm_nm = sheet_20c(fitted_ma), sheet_25c(fitted_ma)
        return {
            "wavenumber_cm-1": peak,
            "wavelength_nm": wavelength_nm,
            "fitted_current_ma": fitted_ma,
            "dip_percent": 100 * (1 - np.exp(-optical_depth)),
            "sheet_current_20c_ma": sheet_ma(sheet_20c),
            "sheet_current_25c_ma": sheet_ma(sheet_25c),
            # the temperature at which the sheet agrees with the fitted current
            "implied_temperature_c": 20 + 5 * (wavelength_nm - cold_nm) / (warm_nm - cold_nm),
        }

    return pd.DataFrame([describe(peak) for peak in peaks])


def fit_row(parameters: Parameters, rms_uv: float) -> dict[str, float]:
    """A fit as one row of a table, without its baseline and fringes."""
    names = ("wavenumber", "slope", "curvature", "water_column_1e20")
    return {"rms_uv": rms_uv} | {name: getattr(parameters, name) for name in names}


def start_table(fits: list[tuple[Parameters, float]]) -> pd.DataFrame:
    """How well the fit from each start did, without fringes: the lowest rms_uv is used."""
    rows = [{"start_wavenumber": s} | fit_row(*fit) for s, fit in zip(START_WAVENUMBERS, fits)]
    return pd.DataFrame(rows)


def pressure_table(scan: Scan, best: Parameters) -> pd.DataFrame:
    """The fit repeated at other air pressures, since the pressure is an assumption."""

    def row(pressure_atm: float) -> dict[str, float]:
        refit, rms_uv = fit_signal(scan, best, 0.5, pressure_atm)
        path = {"inferred_path_m": water_path_m(refit)}
        return {"assumed_pressure_atm": pressure_atm} | fit_row(refit, rms_uv) | path

    return pd.DataFrame([row(pressure) for pressure in (0.5, 0.7, AIR_PRESSURE_ATM, 1.0, 1.2)])


def summarize(scan: Scan, best: Parameters, rms_uv: float) -> dict[str, float]:
    """The headline numbers. They become the metadata of the datman entry."""

    def tuning_nm_per_ma(current_ma: float) -> float:
        before, after = 1e7 / laser_wavenumber(current_ma + np.array([-0.5, 0.5]), best)
        return float(after - before)

    def pressure_atm(any_scan: Scan) -> float:
        return fit_with_free_pressure(any_scan, best)

    fringe_period_per_cm = 1 / best.fringes.path_cm
    return {
        "points": len(scan.current_ma),
        "rms_uv": rms_uv,
        "wavenumber_at_80ma": float(best.wavenumber),
        "slope_per_ma": float(best.slope),
        "curvature_per_ma2": float(best.curvature),
        "tuning_at_70ma_nm_per_ma": tuning_nm_per_ma(70),
        "tuning_at_90ma_nm_per_ma": tuning_nm_per_ma(90),
        "water_column_per_cm2": float(best.water_column_1e20 * 1e20),
        "assumed_temperature_c": AIR_TEMPERATURE_C,
        "assumed_pressure_atm": AIR_PRESSURE_ATM,
        "assumed_humidity_percent": AIR_HUMIDITY_PERCENT,
        "inferred_path_m": water_path_m(best),
        "inferred_pressure_atm": pressure_atm(scan),
        "inferred_pressure_error_atm": bootstrap_error(pressure_atm, scan),
        "fringe_amplitude_percent": float(100 * np.hypot(best.fringes.cosine, best.fringes.sine)),
        "fringe_path_cm": float(best.fringes.path_cm),
        "fringe_period_per_cm": float(fringe_period_per_cm),
        "fringe_period_ghz": float(fringe_period_per_cm * SPEED_OF_LIGHT_CM_PER_S / 1e9),
        "fringe_period_at_70ma_ma": fringe_period_ma(70, best),
        "fringe_period_at_90ma_ma": fringe_period_ma(90, best),
    }


def set_ticks_and_grid(axes: Axes) -> None:
    axes.xaxis.set_major_locator(MaxNLocator(20, steps=NICE_STEPS))
    axes.yaxis.set_major_locator(MaxNLocator(8, steps=NICE_STEPS))
    axes.minorticks_on()
    axes.grid(which="major", linestyle="-", linewidth=0.8, color=GRID)
    axes.grid(which="minor", linestyle=":", linewidth=0.5, color=GRID, alpha=0.7)


def plot_measured(axes: Axes, current_ma: np.ndarray, values: np.ndarray) -> None:
    """Hollow markers joined by a thin line."""
    axes.plot(
        current_ma,
        values,
        color="cornflowerblue",
        linewidth=1,
        marker=".",
        markersize=6,
        markerfacecolor="none",
        markeredgecolor="navy",
        label="Measured",
    )


def write_note(axes: Axes, text: str) -> None:
    """Text in a box in the upper left corner."""
    box = {"boxstyle": "round", "facecolor": "white", "edgecolor": "lightgray", "alpha": 0.8}
    axes.text(0.015, 0.94, text, transform=axes.transAxes, verticalalignment="top", bbox=box)


def draw_fit(
    scan: Scan, best: Parameters, lines: pd.DataFrame, summary: dict[str, float]
) -> Figure:
    """Four panels over the laser current, with a dotted line at every water line:

    1. the scan, the fit, and the smooth profile in the fit
    2. the water cross-section at the laser's wavenumber
    3. the fringes: the scan divided by the profile and the absorption of the fit, minus 1
    4. the residual of the fit, measured - fit
    """
    current_ma = np.linspace(FIT_FROM_MA, scan.current_ma.max(), 4000)  # for smooth curves
    wavenumber = laser_wavenumber(current_ma, best)
    profile_uv = baseline(current_ma, best.baseline_uv)
    water = cross_section(wavenumber) * 1e20

    figure, panels = plt.subplots(
        4, 1, figsize=(10, 10), sharex=True, height_ratios=[2, 1.4, 1.4, 1], layout="constrained"
    )
    fit_axes, water_axes, fringe_axes, residual_axes = panels

    plot_measured(fit_axes, scan.current_ma, scan.signal_uv)
    fit_axes.plot(
        current_ma, model_signal(current_ma, best), color="tomato", linewidth=1, label="Fit"
    )
    profile_label = f"Fit, {BASELINE_KIND} profile only"
    fit_axes.plot(current_ma, profile_uv, color="black", linewidth=1, label=profile_label)
    fit_axes.set(title=RESULT_NAME, ylabel="Lock-in signal R [µV]")
    fit_axes.legend(loc="lower left", ncols=3)  # one row, clear of the points

    water_axes.plot(current_ma, water, color="tomato", linewidth=1)
    water_axes.set(
        ylabel="H2O cross-section\n[1e-20 cm²]",
        ylim=(0, 1.25 * water.max()),  # room for the wavelengths
    )
    for line in lines.itertuples():
        peak = (line.fitted_current_ma, np.interp(line.fitted_current_ma, current_ma, water))
        wavelength = f"{line.wavelength_nm:.2f} nm"
        water_axes.annotate(wavelength, peak, (0, 5), textcoords="offset points", ha="center")
    write_note(
        water_axes,
        f"Assumed:  air at {AIR_TEMPERATURE_C:.0f} °C, {AIR_PRESSURE_ATM} atm, "
        f"{AIR_HUMIDITY_PERCENT:.0f}% humidity\n"
        f"Fitted:   water column {summary['water_column_per_cm2'] / 1e19:.2f}e19 /cm²\n"
        f"Inferred: path {summary['inferred_path_m']:.2f} m, from column and humidity\n"
        f"Inferred: pressure {summary['inferred_pressure_atm']:.2f} "
        f"± {summary['inferred_pressure_error_atm']:.2f} atm, from line widths",
    )

    without_fringes_uv = model_signal(scan.current_ma, best._replace(fringes=None))
    measured_percent = 100 * (scan.signal_uv / without_fringes_uv - 1)
    fitted_percent = 100 * (fringe_factor(wavenumber, best) - 1)
    plot_measured(fringe_axes, scan.current_ma, measured_percent)
    fringe_axes.plot(current_ma, fitted_percent, color="tomato", linewidth=1)
    fringe_axes.set(
        ylabel="Fringes\n[% of signal]",
        ylim=(None, 1.9 * measured_percent.max()),  # room for the note
    )
    amplitude = summary["fringe_amplitude_percent"]
    write_note(
        fringe_axes,
        f"Fitted amplitude: {amplitude:.1f}% of the signal, "
        f"{amplitude / 100 * profile_uv.min():.0f} to {amplitude / 100 * profile_uv.max():.0f} µV\n"
        f"Fitted period:    {summary['fringe_period_ghz']:.2f} GHz, which is "
        f"{summary['fringe_period_at_70ma_ma']:.2f} mA at 70 mA "
        f"and {summary['fringe_period_at_90ma_ma']:.2f} mA at 90 mA",
    )

    residual_uv = scan.signal_uv - model_signal(scan.current_ma, best)
    std_uv = residual_uv.std()
    residual_axes.axhspan(-std_uv, std_uv, color="tomato", alpha=0.2, linewidth=0)
    residual_axes.plot(scan.current_ma, residual_uv, color="gray", linewidth=1)
    residual_axes.set(xlabel="Laser current [mA]", ylabel="Residual [µV]")
    write_note(residual_axes, f"Band: ± std = {std_uv:.1f} µV")

    for axes in panels:
        set_ticks_and_grid(axes)
        for current in lines.fitted_current_ma:
            axes.axvline(current, color="gray", linewidth=1, linestyle=":", zorder=1)
    return figure


# --- run -----------------------------------------------------------------------------------------


def save_to_datman(
    raw: dm.Entry,
    summary: dict[str, float],
    best: Parameters,
    tables: dict[str, pd.DataFrame],
    figure: Figure,
) -> dm.Entry:
    """Seal the results as an entry of this project, and leave a pointer to it on the raw entry."""
    knots = {"baseline_knots_ma": BASELINE_KNOTS_MA, "baseline_uv": best.baseline_uv}
    method = f"{BASELINE_KIND} baseline x HITRAN water lines x sinusoidal fringes"
    result = dm.save(
        RESULT_NAME,
        {"fit.json": summary | knots} | tables,
        files={"code/fit_water_lines.py": Path(__file__), "reference": REFERENCE},
        meta={"source": [raw.id], "method": method} | summary,
        tags="water-vapour, dips, fringes",
        preview=figure,
    )
    raw.note(f"{RESULT_NAME}: entry {result.id} of {result.project}")
    return result


def main(save: bool) -> None:
    raw = dm.get(RAW_ENTRY)
    scan = load_scan(raw)

    fits = scan_start_wavenumbers(scan)
    without_fringes, _ = min(fits, key=lambda fit: fit[1])
    best, rms_uv = add_fringes(scan, without_fringes)

    summary = summarize(scan, best, rms_uv)
    tables = {
        "lines.csv": line_table(scan, best),
        "pressures.csv": pressure_table(scan, best),
        "start_wavenumbers.csv": start_table(fits),
    }
    figure = draw_fit(scan, best, tables["lines.csv"], summary)

    print(f"{raw}\n")
    for quantity, value in summary.items():
        print(f"{quantity:32}{value:.7g}")
    for file_name, table in tables.items():
        print(f"\n{file_name}\n{table.round(4).to_string(index=False)}")

    figure.savefig(FIGURE_FILE, dpi=150)
    print(f"\nDrawn: {FIGURE_FILE}")
    if save:
        print(f"Saved: {save_to_datman(raw, summary, best, tables, figure)}")
    else:
        print("Not saved to datman. Once it is checked: python fit_water_lines.py --save")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true", help="save the results as a datman entry")
    main(parser.parse_args().save)
