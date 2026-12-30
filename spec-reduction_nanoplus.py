"""Spectrum of a device from a full current scan of the nanoplus laser: water and laser power taken out.

    python spec-reduction_nanoplus.py 20261228-184806-1kd3
    python spec-reduction_nanoplus.py ENTRY --reference ENTRY --temperature 21 --humidity 15 --save

1. Reference (a plain waveguide): signal = power(current) x water(wavelength), fitted together. Gives
   - current -> wavelength. The water lines set the position and the curvature, and the slope of the
     spec sheet, 0.106 nm/mA, holds as the mean from 30 to 100 mA (the slope itself grows with current)
   - the relative output power against current, as a smooth curve
2. Device: transmission = signal / (power x water). Its amount of water and a small shift of the
   current are fitted again, because both change between scans.
3. The figure shows both scans as measured with their fitted curves, and below them the transmission
   relative to the reference. Two things there help to judge a feature:
   - gray line: the reference scan divided by its own fit. Its bumps are errors of this method
   - gray band: how far a lock-in offset of 1 µV would move the points; wide where the signal is weak
   Water lines are dashed. On their steep sides a small error of the current looks like a feature.

Ideas for better scans are at the bottom of this file.

Units: current mA, wavelength nm (vacuum), signal µV, water column 1e20 molecules/cm^2.
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import datman as dm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.special import voigt_profile

REFERENCE = "20261228-182311-a3e2"  # 2918-D0-U0-wg, with dither
SHEET_SLOPE, SHEET_SLOPE_ERROR = 0.106, 0.001  # nm/mA, mean over the 30 to 100 mA of the spec sheet
PRESSURE_ATM = 0.83  # assumed, typical for Colorado; the line widths agree
PATH_M = 3.12  # through air, fiber to fiber in tool-Olayout/breadboard-v4. Only turns water into humidity
CURRENT_ERROR = 0.04  # mA, of one point
WATER_CHANGE = 0.1  # column, expected between two scans: 0.19 to 0.33 has been seen
SHIFT_ERROR = 0.1  # mA, expected between two scans
OFFSET_UV = 1.0  # pickup of the lock-in that the band in the figure shows
SMOOTH_NM = 0.2  # full width of the smoothing in the figure
# HITRAN lines of H2O: wavenumber cm^-1, strength at 296 K cm/molecule, broadening and shift in air
# cm^-1/atm, temperature exponent of the broadening, energy of the lower level cm^-1
LINES = np.array([
    [3418.455407, 2.648e-22, 0.0895, -0.001328, 0.75, 446.5107],
    [3419.462213, 2.894e-22, 0.0901, -0.006415, 0.75, 931.2371],
    [3419.950470, 5.364e-22, 0.0836, -0.007415, 0.66, 1006.1159],
    [3420.497713, 3.383e-21, 0.0767, -0.003562, 0.63, 610.3412],
    [3421.739139, 1.176e-21, 0.0806, -0.002894, 0.68, 610.1144],
    [3422.332762, 2.471e-22, 0.0441, -0.013780, 0.35, 1293.6341],
    [3422.368713, 4.657e-22, 0.0860, 0.001828, 0.66, 300.3623],
    [3423.244555, 9.936e-23, 0.0240, -0.011174, 0.07, 1327.1176],
    [3423.277728, 2.977e-22, 0.0237, -0.011020, 0.06, 1327.1100],
    [3424.086330, 7.979e-23, 0.0395, -0.007057, 0.21, 1293.0181],
    [3427.917159, 5.872e-22, 0.0893, -0.009694, 0.66, 648.9787],
])  # fmt: skip


class Scan(NamedTuple):
    entry: dm.Entry
    sample: str
    current: np.ndarray
    signal: np.ndarray


class Reference(NamedTuple):
    """What the reference scan says about the laser and the air."""

    tuning: np.ndarray  # wavelength at 80 mA, mean slope, curvature
    errors: np.ndarray  # of the tuning and the temperature
    temperature: float  # °C
    water: float  # column
    knots: np.ndarray  # of the power curve
    log_power: CubicSpline
    noise: float  # rms of what the fit leaves, relative

    def wavelength(self, current: np.ndarray) -> np.ndarray:
        return wavelength(current, self.tuning)

    def power(self, current: np.ndarray) -> np.ndarray:
        return np.exp(self.log_power(current))

    def signal(self, current: np.ndarray, water: float) -> np.ndarray:
        """The signal of the reference in µV, for any amount of water."""
        return self.power(current) * np.exp(-water * cross_section(self.wavelength(current), self.temperature))


def load(entry_id: str) -> Scan:
    entry = dm.get(entry_id)
    table = entry.read("scan.csv").sort_values("current_ma")
    lockin = 1e6 * (table.x + 1j * table.y).to_numpy()
    # The light moves X and Y along one line. What stands across it is pickup, which R would include
    change = lockin - lockin.mean()
    direction = np.sum(change**2)
    if abs(direction) < 0.9 * np.sum(np.abs(change) ** 2):  # a short or weak scan shows no clear line
        direction = lockin.mean() ** 2
    turned = lockin * np.exp(-0.5j * np.angle(direction))
    signal = turned.real * np.sign(turned.real.sum())
    good = signal > 0.04 * signal.max()  # the laser is above its threshold
    return Scan(entry, entry.meta.get("sample") or entry.name, table.current_ma.to_numpy()[good], signal[good])


def wavelength(current: np.ndarray, tuning: np.ndarray) -> np.ndarray:
    at_80, slope, curvature = tuning
    offset = current - 80
    return at_80 + (slope + 30 * curvature) * offset + curvature * offset**2


def cross_section(nm: np.ndarray, celsius: float) -> np.ndarray:
    """Absorption of water vapour in air, 1e-20 cm^2 per molecule."""
    kelvin, c2 = celsius + 273.15, 1.4387769
    center, strength, width, shift, exponent, energy = LINES.T
    level = np.exp(-c2 * energy * (1 / kelvin - 1 / 296)) * (296 / kelvin) ** 1.5
    emission = np.expm1(-c2 * center / kelvin) / np.expm1(-c2 * center / 296)
    doppler = center * 3.0413e-7 * np.sqrt(kelvin / 18.01)
    detuning = 1e7 / nm[:, None] - center - shift * PRESSURE_ATM
    profiles = voigt_profile(detuning, doppler, width * PRESSURE_ATM * (296 / kelvin) ** exponent)
    return 1e20 * profiles @ (strength * level * emission)


def column_at_100_percent(celsius: float) -> float:
    """Water column of the path at 100% relative humidity (Magnus formula)."""
    pascal = 611.2 * np.exp(17.62 * celsius / (243.12 + celsius))
    return pascal / (1.380649e-23 * (celsius + 273.15)) * PATH_M * 1e-24


def separate(scan: Scan, error: np.ndarray, knots: np.ndarray, sigma: np.ndarray, known: tuple | None) -> tuple:
    """Water column and its error, logarithm of the smooth curve at the knots, residual in errors.

    They enter the logarithm of the signal linearly: solved directly, not searched for. `known` is the
    water column expected beforehand and its error.
    """
    matrix = np.c_[CubicSpline(knots, np.eye(len(knots)))(scan.current), -sigma] / error[:, None]
    target = np.log(scan.signal) / error
    if known:
        matrix = np.vstack([matrix, np.r_[np.zeros(len(knots)), 1 / known[1]]])
        target = np.r_[target, known[0] / known[1]]
    solution = np.linalg.lstsq(matrix, target)[0]
    column_error = np.sqrt(np.linalg.pinv(matrix.T @ matrix)[-1, -1])
    return solution[-1], column_error, solution[:-1], target - matrix @ solution


def point_errors(scan: Scan, model_log: CubicSpline, nm: np.ndarray, column: float, celsius: float) -> np.ndarray:
    """Relative error of every point: noise, and the error of the current times the slope of the signal."""
    sigma = cross_section(nm, celsius)
    step = cross_section(nm + 1e-3, celsius)
    slope = model_log(scan.current, 1) - column * (step - sigma) / 1e-3 * 0.11
    return np.sqrt(0.004**2 + (0.4 / scan.signal) ** 2 + (CURRENT_ERROR * slope) ** 2)


def fit_reference(scan: Scan, celsius: float | None, humidity: float | None) -> Reference:
    first, last = scan.current[[0, -1]]
    # Knots every 8 mA leave features narrower than about 1 nm alone; more at the threshold
    knots = np.r_[first + np.array([0, 1, 2.5, 5, 9.5]), np.linspace(first + 16, last, round((last - first - 16) / 8) + 1)]
    error = np.hypot(0.004, 0.4 / scan.signal)

    def parts(p: np.ndarray) -> tuple:
        degrees = p[3] if celsius is None else celsius
        water = None if humidity is None else (humidity / 100 * column_at_100_percent(degrees), 1e-5)
        return separate(scan, error, knots, cross_section(wavelength(scan.current, p[:3]), degrees), water)

    def residual(p: np.ndarray) -> np.ndarray:
        return np.r_[parts(p)[3], (p[1] - SHEET_SLOPE) / SHEET_SLOPE_ERROR]

    # The lines are found, not assumed: every wavelength from 2920.5 to 2924 nm is tried first
    starts = [np.r_[nm, SHEET_SLOPE, 3.3e-4, 22.0] for nm in np.arange(2920.5, 2924, 0.05)]
    p = min(starts, key=lambda start: np.sum(np.minimum(np.abs(residual(start)), 10)))
    for _ in range(2):  # again with the errors that follow from the first fit
        bounds = [[2919, 0.09, -2e-3, -10], [2926, 0.12, 2e-3, 60]]
        found = least_squares(residual, p, x_scale=[0.01, 1e-3, 2e-5, 3], bounds=bounds, loss="soft_l1", f_scale=2)
        p = found.x
        degrees = float(p[3]) if celsius is None else celsius
        column, _, values, left = parts(p)
        noise = float(np.std(left[: len(error)] * error))
        curve = CubicSpline(knots, values)
        error = point_errors(scan, curve, wavelength(scan.current, p[:3]), column, degrees)
    jacobian = found.jac if celsius is None else found.jac[:, :3]
    scatter = np.mean(left**2)
    errors = np.sqrt(np.diag(np.linalg.inv(jacobian.T @ jacobian)) * max(scatter, 1))
    return Reference(p[:3], errors, degrees, column, knots, curve, noise)


def reduce(scan: Scan, reference: Reference, water_change: float) -> dict:
    """The transmission of a device relative to the reference, and what was fitted for it.

    The water and the shift of the current stay near the reference unless the scan says otherwise, so
    that a short scan without a water line works too.
    """
    inside = (scan.current > reference.knots[0]) & (scan.current < reference.knots[-1])
    scan = scan._replace(current=scan.current[inside], signal=scan.signal[inside])
    first, last = scan.current[[0, -1]]
    knots = np.r_[first, [k for k in reference.knots if first + 1 < k < last - 1], last]

    def absorption(shift: float) -> np.ndarray:
        return cross_section(reference.wavelength(scan.current + shift), reference.temperature)

    error = np.hypot(0.004, 0.4 / scan.signal)
    known = (reference.water, water_change)
    shift = 0.0
    for _ in range(2):
        found = least_squares(
            lambda p: np.r_[separate(scan, error, knots, absorption(p[0]), known)[3], p[0] / SHIFT_ERROR],
            [shift], x_scale=0.05, bounds=(-1.5, 1.5), loss="soft_l1", f_scale=2,
        )  # fmt: skip
        shift = float(found.x[0])
        column, column_error, values, _ = separate(scan, error, knots, absorption(shift), known)
        nm = reference.wavelength(scan.current + shift)
        error = point_errors(scan, CubicSpline(knots, values), nm, column, reference.temperature)
    transmission = scan.signal / reference.signal(scan.current + shift, column)
    return {"current": scan.current + shift, "nm": nm, "signal": scan.signal, "transmission": transmission,
            "error": error * transmission, "shift": shift, "water": column, "water_error": column_error}  # fmt: skip


def smooth(nm: np.ndarray, result: dict) -> np.ndarray:
    """Average of the transmission around every `nm`.

    The weight of a point is a Gaussian in its distance, SMOOTH_NM wide at half height, times
    1 / (relative error)^2: weak signals and the steep sides of water lines count less.
    """
    weights = np.exp(-4 * np.log(2) * ((nm[:, None] - result["nm"]) / SMOOTH_NM) ** 2)
    weights = weights * (result["transmission"] / result["error"]) ** 2
    return weights @ result["transmission"] / weights.sum(1)


def parameter_table(reference: Reference, result: dict, free: tuple[bool, bool]) -> list[tuple[str, str, str]]:
    """Name, value and remark of every parameter."""
    errors = reference.errors
    full = column_at_100_percent(reference.temperature)
    seen = "fitted" if result["water_error"] < WATER_CHANGE / 2 else "taken from the reference: no water line here"
    local = [np.diff(reference.wavelength(np.array([i - 0.5, i + 0.5])))[0] for i in (30, 60, 90)]
    return [
        ("Wavelength at 80 mA", f"{reference.tuning[0]:.3f} ± {errors[0]:.3f} nm", "from the water lines"),
        ("Mean slope, 30-100 mA", f"{reference.tuning[1]:.4f} ± {errors[1]:.4f} nm/mA", "spec sheet 0.106"),
        ("Slope at 30, 60, 90 mA", " ".join(f"{s:.3f}" for s in local) + " nm/mA", ""),
        ("Air temperature", f"{reference.temperature:.1f}" + (f" ± {errors[3]:.1f}" if free[0] else "") + " °C",
         "fitted" if free[0] else "given"),
        ("Humidity, reference", f"{100 * reference.water / full:.1f} %",
         f"{'fitted' if free[1] else 'given'}, for {PATH_M} m of air"),
        ("Humidity, device", f"{100 * result['water'] / full:.1f} %", seen if free[1] else "given"),
        ("Water column, ref., device", f"{reference.water:.3f}, {result['water']:.3f} e20/cm²", ""),
        ("Current shift of device", f"{result['shift']:+.3f} mA", "against the reference"),
        ("Median transmission", f"{100 * np.median(result['transmission']):.2f} %", "of the reference"),
        ("Residual of reference fit", f"{100 * reference.noise:.2f} %", "rms"),
    ]  # fmt: skip


def draw(scan: Scan, base: Scan, reference: Reference, result: dict, control: dict, rows: list) -> plt.Figure:
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": next(f for f in ("Consolas", "DejaVu Sans Mono") if f in fonts),
                         "axes.titlesize": 15, "axes.labelsize": 13, "axes.axisbelow": True})  # fmt: skip
    figure, panels = plt.subplots(3, figsize=(12, 10.5), sharex=True, height_ratios=[1, 1, 1.5], layout="constrained")
    level = np.median(result["transmission"])
    points = {"linestyle": "none", "marker": "o", "markersize": 4, "markerfacecolor": "none"}
    # The curves, over the range of the device
    current = np.linspace(result["current"].min(), result["current"].max(), 2000)
    nm = reference.wavelength(current)
    absorption = cross_section(nm, reference.temperature)
    lines = nm[1:-1][(absorption[1:-1] > absorption[:-2]) & (absorption[1:-1] > absorption[2:])]

    # As measured. The curve of the device is the reference, only scaled and with its own water
    for axes, data, scale, name, dark, light in (
        (panels[0], control, 1, f"reference {base.sample}", "maroon", "tomato"),
        (panels[1], result, level, f"device {scan.sample}", "navy", "cornflowerblue"),
    ):
        shown = (data["nm"] >= nm[0]) & (data["nm"] <= nm[-1])
        axes.plot(data["nm"][shown], data["signal"][shown], **points, color=light, label=name)
        fit = "fit: laser power x water" if scale == 1 else f"fit of the reference x {level:.3g}, own water"
        axes.plot(nm, scale * reference.signal(current, data["water"]), color=dark, linewidth=1.5, label=fit)
        axes.plot(nm, scale * reference.power(current), color="darkgreen", linewidth=1, label="laser power, no water")
        axes.set_ylim(bottom=0)
        axes.set_ylabel("Signal [µV]")

    axes = panels[2]
    percent = 100 * result["transmission"]
    offset = 100 * OFFSET_UV / reference.signal(current, result["water"])
    axes.fill_between(nm, 100 * level - offset, 100 * level + offset, color="#ececec", linewidth=0,
                      label=f"effect of a ±{OFFSET_UV:g} µV lock-in offset")  # fmt: skip
    axes.plot(nm, 100 * level * smooth(nm, control), color="darkgray", linewidth=1.5,
              label="reference / its own fit (error of the method)")  # fmt: skip
    axes.plot(result["nm"], percent, **points, color="cornflowerblue", label="device")
    axes.plot(nm, 100 * smooth(nm, result), color="navy", linewidth=2, label=f"device, smoothed over {SMOOTH_NM} nm")
    room = 0.05 * np.ptp(percent) + 0.5 * level
    axes.set_ylim(percent.min() - room, percent.max() + 4 * room)
    axes.set_ylabel("Transmission [% of reference]")
    axes.set_xlabel("Vacuum wavelength [nm]")
    axes.ticklabel_format(useOffset=False)
    axes.set_xlim(nm[0] - 0.1, nm[-1] + 0.1)
    axes.xaxis.set_major_locator(MaxNLocator(18, steps=[1, 2, 2.5, 5, 10]))

    for axes in panels:
        for i, line in enumerate(lines):
            label = "" if i else "water lines"
            axes.axvline(line, color="gray", linestyle="--", linewidth=0.8, zorder=0.9, label=label)
        axes.minorticks_on()
        axes.grid(which="major", linewidth=0.8, color="#e6e6e6")
        axes.grid(which="minor", linestyle=":", linewidth=0.5, color="#e6e6e6", alpha=0.7)
    for axes in panels[:2]:
        axes.legend(loc="lower right", fontsize=9)
    panels[2].legend(loc="upper center", fontsize=9, ncols=3)

    panels[0].set_title(f"{scan.sample} relative to {base.sample}\n{scan.entry.id} / {base.entry.id}")
    currents = np.linspace(0, 130, 1301)
    wavelengths = reference.wavelength(currents)
    upper = panels[0].secondary_xaxis("top", functions=(
        lambda x: np.interp(x, wavelengths, currents), lambda i: np.interp(i, currents, wavelengths)))  # fmt: skip
    upper.set_xlabel("Laser current [mA]")
    upper.xaxis.set_major_locator(MaxNLocator(18, steps=[1, 2, 5, 10]))
    chosen = [rows[i] for i in (0, 1, 3, 4, 5, 7, 8)]
    panels[0].text(0.43, 0.05, "\n".join(f"{name:<24}{value}" for name, value, _ in chosen), fontsize=9,
                   transform=panels[0].transAxes,
                   bbox={"facecolor": "white", "edgecolor": "lightgray", "alpha": 0.85})  # fmt: skip
    return figure


def save(scan: Scan, base: Scan, reference: Reference, result: dict, rows: list, figure: plt.Figure) -> None:
    import pandas as pd

    current = np.arange(np.ceil(reference.knots[0]), reference.knots[-1], 0.5)
    power = reference.power(current)
    entry = dm.save(
        f"{scan.sample} reduced spectrum",
        {
            "spectrum.csv": pd.DataFrame({
                "current_ma": result["current"], "wavelength_nm": result["nm"], "signal_uv": result["signal"],
                "transmission": result["transmission"], "transmission_error": result["error"],
            }),
            "laser.csv": pd.DataFrame({
                "current_ma": current, "wavelength_nm": reference.wavelength(current),
                "relative_power": power / power.max(),
            }),
        },
        files={"code/spec-reduction_nanoplus.py": Path(__file__)},
        meta={"source": [scan.entry.id, base.entry.id], "sample": scan.sample, "method": "signal / (power x water)",
              "wavelength_at_80ma_nm": reference.tuning[0], "mean_slope_nm_per_ma": reference.tuning[1],
              "curvature_nm_per_ma2": reference.tuning[2], "air_temperature_c": reference.temperature,
              "water_column_reference_1e20": reference.water, "water_column_device_1e20": result["water"],
              "current_shift_ma": result["shift"], "median_transmission": float(np.median(result["transmission"]))},
        tags="spec-reduction", notes="\n".join(f"{n}: {v}  {r}".strip() for n, v, r in rows), preview=figure,
    )  # fmt: skip
    scan.entry.note(f"Reduced spectrum: entry {entry.id} of {entry.project}")
    print(f"Saved as {entry.id}: {entry.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Transmission of a device without water lines and laser power.")
    parser.add_argument("entry", help="datman id of the full scan of the device")
    parser.add_argument("--reference", default=REFERENCE, help="id of the waveguide scan (default: %(default)s)")
    parser.add_argument("--temperature", type=float, metavar="C", help="of the air; fitted if left out")
    parser.add_argument("--humidity", type=float, metavar="PERCENT", help="relative; fitted if left out")
    parser.add_argument("--save", action="store_true", help="save the result as a datman entry")
    options = parser.parse_args()

    try:
        scan, base = load(options.entry), load(options.reference)
    except (LookupError, FileNotFoundError) as problem:
        parser.error(str(problem))
    if base.current[0] > 60 or base.current[-1] < 92:
        parser.error("the reference must cover 60 to 92 mA, where the water lines are")
    reference = fit_reference(base, options.temperature, options.humidity)
    water_change = WATER_CHANGE if options.humidity is None else 1e-5
    result = reduce(scan, reference, water_change)
    control = reduce(base, reference, water_change)
    rows = parameter_table(reference, result, (options.temperature is None, options.humidity is None))

    print(f"\nDevice     {scan.sample}  ({scan.entry.id}, {len(result['nm'])} points)")
    print(f"Reference  {base.sample}  ({base.entry.id}, {len(base.current)} points)\n")
    for name, value, remark in rows:
        print(f"  {name:<28}{value:<28}{remark}".rstrip())
    print(f"\n  wavelength(I) = {reference.tuning[0]:.3f} + {reference.tuning[1] + 30 * reference.tuning[2]:.5f} (I - 80)"
          f" + {reference.tuning[2]:.3e} (I - 80)^2   nm, I in mA\n")  # fmt: skip

    figure = draw(scan, base, reference, result, control, rows)
    if options.save:
        save(scan, base, reference, result, rows, figure)
    plt.show()


if __name__ == "__main__":
    main()


# Reminder: what would make the analysis better, the most useful first
#
# 1. Record a reading with the beam blocked for every scan. It removes the lock-in offset, which
#    matters most at the short end, where the signal is weak and the 2918 nm resonance should be.
# 2. Scan the waveguide of the same unit before and after each cavity, and give it as --reference.
#    How much the two differ is the real error: 2923-D0-U0-wg (20261223-154227-5t4v) runs from 69% to
#    88% of the default reference, which would hide a weak resonance.
# 3. Compare neighbouring targets (2913, 2918, 2923, ...). A resonance moves 5 nm per step, while
#    artifacts stay where they are.
# 4. Scan the full range, 20 to 100 mA. A scan without a water line works, but takes its humidity
#    from the reference.
# 5. Use scans with the z dither. Fringes are not removed here, and older scans have them.
# 6. Log the temperature and humidity of the room. A few values calibrate PATH_M, which is assumed.
#    Until then, leave --humidity free: a wrong value makes false features at the water lines.
