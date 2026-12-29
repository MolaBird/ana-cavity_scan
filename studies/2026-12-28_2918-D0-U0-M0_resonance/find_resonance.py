"""Is there a cavity resonance in the scan of 2918-D0-U0-M0? Subtracts the scaled waveguide scan.

    python find_resonance.py     prints the numbers, writes resonance.png

1. The water lines in the waveguide scan give the wavelength for every laser current.
2. Background = waveguide scan x scale + constant offset, fitted to X and Y of the lock-in together.
3. The same is done with another plain waveguide in place of the cavity. It has no resonance, so its
   residual shows what differences between devices alone look like.
4. A Lorentzian peak of every width is fitted at every wavelength, and compared to the expected one.
Wavelengths are in nm (vacuum), wavenumbers in cm^-1, currents in mA, signals in µV.
"""

from pathlib import Path

import datman as dm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.special import voigt_profile

STUDY = Path(__file__).resolve().parent
WAVEGUIDE = "20261228-182311-a3e2"  # 2918-D0-U0-wg
CAVITY = "20261228-184806-1kd3"  # 2918-D0-U0-M0
CONTROLS = {"26 Dec": "20261226-163423-xd7n", "23 Dec": "20261223-154227-5t4v"}  # both 2923-D0-U0-wg
FROM_MA = 24  # below, the laser is close to its threshold
Q_BEAM, Q_RADIATION = 6.9e3, 2.15e5  # design-0 without mirror holes, read from the simulated trend
Q_ABSORPTION = 1e3  # assumed
DESIGN_NM = 2918.07  # the target, plus 0.07 nm for having no mirror holes
Q_GRID = np.geomspace(300, 6600, 25)
CENTERS = np.arange(2917.4, 2924.31, 0.1)

lines = np.loadtxt(STUDY / "reference" / "hitran_h2o_lines.csv", delimiter=",", skiprows=1, usecols=range(4)).T
WAVENUMBERS = np.arange(3415, 3432, 0.001)
WATER = 1e20 * sum(  # cross-section in air at 295 K and 0.83 atm, 1e-20 cm^2
    strength * voigt_profile(WAVENUMBERS - center - 0.83 * shift, center * 1.231e-6, 0.83 * width)
    for center, strength, width, shift in lines.T
)


def load(entry: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = dm.get(entry).read("scan.csv").sort_values("current_ma")
    table = table[table.current_ma > FROM_MA]
    return table.current_ma.to_numpy(), 1e6 * (table.x + 1j * table.y).to_numpy(), table.time_s.to_numpy()


def wavenumber(current: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.polyval([-p[3], -p[2], -p[1], p[0]], current - 80)


def tuning(current: np.ndarray, signal: np.ndarray, knots: int = 14) -> np.ndarray:
    """The four numbers of wavenumber(current): water lines on a smooth baseline, on the logarithm."""
    target = np.log(np.abs(signal))
    basis = CubicSpline(np.linspace(current.min(), current.max(), knots), np.eye(knots))(current)

    def residual(p: np.ndarray) -> np.ndarray:
        linear = np.c_[-np.interp(wavenumber(current, p), WAVENUMBERS, WATER), basis]
        return (target - linear @ np.linalg.lstsq(linear, target)[0]) / 0.004

    start = [3421.99, 0.1355, 4.5e-4, 1e-6]
    return least_squares(residual, start, x_scale=[0.01, 5e-4, 2e-5, 5e-7], loss="soft_l1").x


class Comparison:
    """One scan against the waveguide scan: signal = scale x waveguide + offset, all complex."""

    def __init__(self, entry: str, reference: tuple, p: np.ndarray) -> None:
        current, signal, self.time = load(entry)
        inside = (current > reference[0].min() + 0.1) & (current < reference[0].max() - 0.1)
        self.current, self.signal, self.time = current[inside], signal[inside], self.time[inside]
        self.nm = 1e7 / wavenumber(self.current, p)
        water = np.interp(1e7 / self.nm, WAVENUMBERS, WATER)
        self.error = 0.005 * np.median(np.abs(self.signal)) + 0.004 * np.abs(self.signal)

        def waveguide(q: np.ndarray) -> np.ndarray:  # shifted in current, and with more or less water
            real, imag = (np.interp(self.current + q[0], reference[0], part(reference[1])) for part in (np.real, np.imag))
            return (real + 1j * imag) * np.exp(-q[1] * water)

        def residual(q: np.ndarray) -> np.ndarray:
            self.waveguide = waveguide(q)
            left = (self.signal - self.solve()[0]) / self.error
            return np.r_[left.real, left.imag]

        self.shift, self.water = least_squares(residual, [0, 0], loss="soft_l1", x_scale=[0.05, 0.02]).x
        self.waveguide = waveguide([self.shift, self.water])
        model, (a, b, c, d) = self.solve()
        self.offset, self.scale = c + 1j * d, a + 1j * b
        self.background = model - self.offset
        self.residual = ((self.signal - self.offset) / self.background - 1).real  # relative to the background

    def solve(self, peak: np.ndarray | None = None, signal: np.ndarray | None = None) -> tuple:
        """Least squares for scale and offset, and the height of a peak on top of them if given."""
        one = np.ones(len(self.current))
        columns = [self.waveguide, 1j * self.waveguide, one, 1j * one]
        matrix = np.array(columns if peak is None else [*columns, peak * self.background]).T
        signal = self.signal if signal is None else signal
        stack = lambda z: np.r_[z.real, z.imag]  # noqa: E731
        weights = 1 / np.r_[self.error, self.error]
        solution = np.linalg.lstsq(stack(matrix) * weights[:, None], stack(signal) * weights)[0]
        return matrix @ solution, solution

    def peak_heights(self) -> np.ndarray:
        """Height of the best peak, relative to the background, for every Q and center."""
        return np.array([[self.solve(lorentzian(self.nm, c, q))[1][-1] for c in CENTERS] for q in Q_GRID])

    def smooth(self, grid: np.ndarray, width_nm: float = 0.12) -> np.ndarray:
        weights = np.exp(-0.5 * ((grid[:, None] - self.nm) / width_nm) ** 2)
        return weights @ self.residual / weights.sum(1)


def lorentzian(nm: np.ndarray, center: float, q: float) -> np.ndarray:
    return 1 / (1 + (2 * q * (nm / center - 1)) ** 2)


def transmission(q_total: np.ndarray) -> np.ndarray:
    return (q_total / Q_BEAM) ** 2  # peak of a symmetric cavity, relative to the waveguide


def style(axes: plt.Axes, title: str, label: str) -> None:
    axes.set_title(title)
    axes.set_ylabel(label)
    axes.minorticks_on()
    axes.grid(which="major", linewidth=0.8, color="#e6e6e6")
    axes.grid(which="minor", linestyle=":", linewidth=0.5, color="#e6e6e6", alpha=0.7)


def main() -> None:
    reference = load(WAVEGUIDE)
    p = tuning(*reference[:2])
    cavity = Comparison(CAVITY, reference, p)
    controls = {day: Comparison(entry, reference, p) for day, entry in CONTROLS.items()}
    q_total = 1 / (1 / Q_BEAM + 1 / Q_RADIATION + 1 / Q_ABSORPTION)
    expected = transmission(Q_GRID) / abs(cavity.scale)  # relative to the background, for every Q
    height = transmission(q_total) / abs(cavity.scale)
    shape = lorentzian(cavity.nm, DESIGN_NM, q_total)
    found = cavity.solve(shape)[1][-1]
    injected = cavity.solve(shape, cavity.signal + height * shape * cavity.background)[1][-1]
    heights = cavity.peak_heights()
    others = np.abs([control.peak_heights() for control in controls.values()]).max((0, 2))

    print("current -> wavelength:", {ma: round(1e7 / wavenumber(ma, p), 2) for ma in (25, 37, 50, 60, 70, 80, 90, 100)})
    for name, c in {"cavity": cavity, **controls}.items():
        print(f"{name}: scale {abs(c.scale):.4f}, offset {c.offset:.1f} µV, shift {c.shift:+.3f} mA, "
              f"residual {100 * c.smooth(CENTERS).min():+.1f} to {100 * c.smooth(CENTERS).max():+.1f}% (smoothed)")  # fmt: skip
    print(f"expected at {DESIGN_NM} nm: Q = {q_total:.0f}, {DESIGN_NM / q_total:.1f} nm wide, "
          f"{100 * transmission(q_total):.1f}% of the waveguide, {100 * height:.0f}% of the background")  # fmt: skip
    print(f"fitted there: {100 * found:+.1f}%; with the expected peak added to the data: {100 * injected:+.1f}%")
    print("     Q  expected   largest in the cavity scan   largest in the controls, both signs")
    for q, wanted, row, other in list(zip(Q_GRID, expected, heights, others))[::3]:
        print(f"{q:6.0f} {100 * wanted:8.1f}% {100 * row.max():9.1f}% at {CENTERS[row.argmax()]:.1f} nm {100 * other:15.1f}%")

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": next(f for f in ("Consolas", "DejaVu Sans Mono") if f in fonts),
                         "axes.titlesize": 14, "axes.labelsize": 13, "axes.axisbelow": True})  # fmt: skip
    figure, (top, middle, control, bottom) = plt.subplots(4, 1, figsize=(10, 15), layout="constrained")
    points = {"linestyle": "none", "marker": "o", "markersize": 3, "markerfacecolor": "none", "color": "cornflowerblue"}
    grid = np.arange(cavity.nm.min(), cavity.nm.max(), 0.02)
    peak = 100 * height * lorentzian(grid, DESIGN_NM, q_total)

    top.plot(cavity.nm, np.abs(cavity.signal), **points, label="2918-D0-U0-M0")
    top.plot(cavity.nm, np.abs(cavity.background + cavity.offset), color="navy", linewidth=1,
             label=f"waveguide x {abs(cavity.scale):.3f} + offset")  # fmt: skip
    style(top, "The cavity scan follows the scaled waveguide scan", "Lock-in signal R [µV]")
    ticks = np.arange(30, 101, 10)
    upper = top.secondary_xaxis("top")
    upper.set_xticks(1e7 / wavenumber(ticks, p), ticks)
    upper.set_xlabel("Laser current [mA]")

    middle.plot(cavity.nm, 100 * cavity.residual, **points, label="cavity - scaled waveguide")
    middle.plot(grid, 100 * cavity.smooth(grid), color="navy", label="smoothed over 0.3 nm")
    middle.plot(grid, peak, color="tomato", linestyle="--", label=f"expected peak: Q = {q_total:.0f}, if absorption gives 1000")
    middle.annotate("lock-in phase jumps\nhere (2923.9 nm)", (2923.9, 4.5), (2922.6, 9), arrowprops={"arrowstyle": "->"})
    middle.set_ylim(-12, 25)
    style(middle, "What is left: no peak like the expected one", "Difference\n[% of background]")

    control.plot(grid, 100 * cavity.smooth(grid), color="navy", label="2918-D0-U0-M0")
    for (day, c), color in zip(controls.items(), ("darkgreen", "yellowgreen")):
        inside = grid[grid < c.nm.max()]
        control.plot(inside, 100 * c.smooth(inside), color=color, label=f"no cavity: 2923-D0-U0-wg, {day}")
    control.set_ylim(-12, 25)
    style(control, "Two waveguides differ by more than that, without any cavity", "Difference\n[% of background]")
    for axes in (top, middle, control):
        axes.set(xlim=(2916.8, 2924.9), xlabel="Vacuum wavelength [nm]")
        axes.xaxis.set_major_locator(MaxNLocator(10))
        axes.axvline(DESIGN_NM, color="gray", linestyle=":", linewidth=1)

    bottom.loglog(Q_GRID, 100 * expected, color="tomato", linestyle="--", label="expected peak: (Q / 6900)²")
    bottom.loglog(Q_GRID, 100 * others, color="yellowgreen", label="largest in the scans without cavity")
    bottom.loglog(Q_GRID, 100 * heights.max(1), color="navy", label="largest in the cavity scan")
    bottom.plot(q_total, 100 * height, "o", color="tomato")
    bottom.annotate("absorption Q = 1000", (q_total, 100 * height), (q_total * 0.93, 60 * height * 2.6), ha="right")
    bottom.set_xticks([300, 500, 1000, 2000, 5000], ["300", "500", "1000", "2000", "5000"])
    bottom.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    bottom.tick_params(which="minor", labelbottom=False)
    bottom.set(xlabel="Loaded Q of the resonance", ylim=(1, 1500))
    style(bottom, "Peak height at any wavelength in the scan", "Peak\n[% of background]")
    for axes in (top, middle, control, bottom):
        axes.legend(loc={top: "lower right", middle: "upper right"}.get(axes, "upper left"), fontsize=9)
    figure.savefig(STUDY / "resonance.png", dpi=150)


if __name__ == "__main__":
    main()
