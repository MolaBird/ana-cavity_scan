"""Do the fringes come from the objective? All long scans against the layout and the objective model.

    python stray_beam.py     after objective.py --run and layout_paths.py; writes fringes_stray.png

A stray beam that misses the device adds an amplitude of its own, so the contrast grows as the signal
falls: 2 sqrt(stray / signal). An etalon that the signal passes gives the same contrast to all devices.
"""

from concurrent.futures import ProcessPoolExecutor

import datman as dm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from analyze import style
from fit_scans import CROSS_SECTION_GRID, FIT_FROM_MA, REFERENCE_MA, STUDY, WAVENUMBER_GRID
from objective import AIR, FOCUS_PATH, SECONDARY_Z, group_path

SESSIONS = {  # scans taken with the same setup, where only the device differs
    "16 Dec, Connor, no polarizer": {"wg": "20261216-185821-0d2s", "M8": "20261216-195913-0v0w"},
    "18 Dec, Connor, y-polarizer": {
        "wg": "20261218-153332-0dn6", "M0": "20261218-172602-0a8b", "M8": "20261218-162450-08b2",
    },
    "22 Dec, Fab-2, y-polarizer": {"wg": "20261222-203240-shk0"},
    "23 Dec, Fab-2, polarized": {"wg": "20261223-154227-5t4v", "M0": "20261223-163341-4m55"},
}  # fmt: skip
COLORS = dict(zip(SESSIONS, ["tomato", "darkgreen", "cornflowerblue", "navy"]))
KNOTS = 7
# Range of the model for beams of 1.9 to 2.6 mm radius, up to 1 mm off the axis and tilted by 1 mrad
MISALIGNED_MM = (62.61, 62.77)
MOUNT_Z, PRIMARY_Z = 0.0, 13.4  # other surfaces of the objective across the beam


def fit(entry_id: str) -> dict[str, float]:
    """Path and contrast of the fringes: the model of fit_scans.py on the logarithm of the signal, where
    the baseline and the water are linear, so that weak signals and strong fringes fit as well."""
    table = dm.get(entry_id).read("scan.csv").sort_values("current_ma")
    table = table[(table.current_ma > FIT_FROM_MA) & (table.r > 0)]
    current, signal = table.current_ma.to_numpy(), table.r.to_numpy() * 1e6
    offset, target = current - REFERENCE_MA, np.log(signal)
    basis = CubicSpline(np.linspace(current.min(), current.max(), KNOTS), np.eye(KNOTS))(current)

    def residual(p: np.ndarray) -> np.ndarray:
        wavenumber = p[0] - p[1] * offset - p[2] * offset**2
        phase = 2 * np.pi * p[3] * (wavenumber - 3421.99)
        rest = target - np.log1p(np.clip(p[4] * np.cos(phase) + p[5] * np.sin(phase), -0.95, None))
        linear = np.c_[-1e20 * np.interp(wavenumber, WAVENUMBER_GRID, CROSS_SECTION_GRID), basis]
        return rest - linear @ np.linalg.lstsq(linear, rest)[0]

    noise = 0.02
    starts = [(path, *wave) for path in (6.18, 6.23, 6.28) for wave in ((0.05, 0), (-0.05, 0), (0, 0.05), (0, -0.05))]
    fits = [
        least_squares(
            lambda p: residual(p) / noise, [3421.991, 0.1357, 0.00041, *start], loss="soft_l1",
            x_scale=[0.01, 5e-4, 2e-5, 0.02, 0.05, 0.05],
            bounds=([3421.9, 0.130, -1e-3, 5.9, -0.8, -0.8], [3422.1, 0.142, 2e-3, 6.6, 0.8, 0.8]),
        )
        for start in starts
    ]  # fmt: skip
    best = min(fits, key=lambda found: found.cost)
    left = residual(best.x)
    covariance = np.linalg.pinv(best.jac.T @ best.jac) * left.var() / noise**2
    return {
        "path_cm": best.x[3], "path_error_cm": np.sqrt(covariance[3, 3]),
        "contrast": np.hypot(*best.x[4:]), "contrast_error": left.std() * np.sqrt(2 / len(left)),
        "signal_uv": np.median(signal),
    }  # fmt: skip


def main() -> None:
    scans = [(session, device, entry) for session, devices in SESSIONS.items() for device, entry in devices.items()]
    with ProcessPoolExecutor(len(scans)) as pool:
        fits = list(pool.map(fit, [entry for *_, entry in scans]))
    table = pd.DataFrame([{"session": s, "device": d, "entry": e} | row for (s, d, e), row in zip(scans, fits)])
    table["stray_uv"] = table.contrast**2 / 4 * table.signal_uv
    table.to_csv(STUDY / "results" / "stray_beam.csv", index=False, float_format="%.5g")

    weights = table.path_error_cm**-2
    measured = 10 * (table.path_cm * weights).sum() / weights.sum()
    chi2 = (((table.path_cm - measured / 10) / table.path_error_cm) ** 2).sum() / (len(table) - 1)
    error = 10 * np.sqrt(max(chi2, 1) / weights.sum())

    with np.load(STUDY / "results" / "objective.npz") as stored:
        model = dict(stored)
    to_chip = 2 * FOCUS_PATH * AIR + group_path(model["wavelengths"], model["y"], 0.14)
    predicted = to_chip - group_path(model["wavelengths"], model["stray"], 2 * SECONDARY_Z)
    power = {key: float(np.mean(np.abs(model[key]) ** 2)) for key in ("stray", "y", "x")}

    print(table.drop(columns="entry").round(4).to_string(index=False))
    print(f"path: measured {measured:.2f} ± {error:.2f} mm, objective {predicted:.2f} mm")
    print(f"the stray beam turns around at z = {(to_chip - measured) / 2 / AIR:.2f} mm, the mirror is at {SECONDARY_Z:.2f}")
    print("power for an input of 1:", {key: f"{value:.2e}" for key, value in power.items()})
    print("contrast, best alignment:", {a: f"{2 * np.sqrt(power['stray'] / power[a]):.3f}" for a in "yx"})
    for session, rows in table.groupby("session", sort=False):
        if len(rows) > 1:
            slope = np.polyfit(np.log(rows.signal_uv), np.log(rows.contrast), 1)[0]
            print(f"{session}: contrast ~ signal^{slope:.2f}")

    figure, axes = plt.subplots(3, 1, figsize=(10, 11.5), height_ratios=[1, 1.4, 1], layout="constrained")
    layout = pd.read_csv(STUDY / "results" / "layout_paths.csv")
    rows = [
        (f"{kind}\n(setup)", layout[layout.kind == kind].path_difference_mm.to_numpy(), "gray")
        for kind in ("back and forth", "skipping a part", "missing the chip")
    ]
    surfaces = to_chip - 2 * AIR * np.array([MOUNT_Z, PRIMARY_Z])
    rows += [("objective,\nother faces", surfaces, "gray"), ("objective,\nsecondary", np.array([predicted]), "tomato")]
    top, middle, bottom = axes
    for height, (_, paths, color) in enumerate(rows[::-1]):
        top.vlines(paths, height - 0.32, height + 0.32, color=color, linewidth=2)
    top.axvspan(measured - 0.25, measured + 0.25, color="cornflowerblue", alpha=0.6, linewidth=0)
    top.set(xlim=(0, 130), xlabel="Path difference [mm]", title="What could make a path difference of "
            f"{measured:.1f} mm (blue)?")  # fmt: skip
    style(top, 15)
    top.minorticks_off()
    top.set_yticks(range(len(rows)), [name for name, *_ in rows[::-1]])

    grid = np.geomspace(30, 1500, 50)
    for session, group in table.groupby("session", sort=False):
        color = COLORS[session]
        middle.errorbar(group.signal_uv, 100 * group.contrast, 100 * group.contrast_error, color=color, marker="o",
                        markerfacecolor="none", linestyle="none", linewidth=1, label=session)  # fmt: skip
        for row in group.itertuples():
            middle.annotate(row.device, (row.signal_uv, 100 * row.contrast), (7, 5), textcoords="offset points")
        if len(group) > 1:
            stray = np.exp(np.log(group.stray_uv).mean())
            middle.plot(grid, 200 * np.sqrt(stray / grid), color=color, linewidth=1)
            middle.axhline(100 * group.contrast[group.device == "wg"].item(), color=color, linewidth=1, linestyle=":")
    middle.set(xscale="log", yscale="log", xlim=(30, 1500), ylim=(1, 60), xlabel="Signal [µV]",
               ylabel="Fringes\n[% of signal]", title="Weaker signal, stronger fringes")  # fmt: skip
    style(middle)
    middle.set_xticks([30, 100, 300, 1000], ["30", "100", "300", "1000"])
    middle.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    middle.tick_params(which="minor", labelbottom=False, labelleft=False)
    middle.plot([], [], color="gray", linewidth=1, label="a stray beam of fixed power")
    middle.plot([], [], color="gray", linewidth=1, linestyle=":", label="an etalon that the signal passes")
    middle.legend(loc="upper right", fontsize=9)

    order = np.arange(len(table))
    bottom.axhspan(*MISALIGNED_MM, color="tomato", alpha=0.3, linewidth=0, label="Objective, for misaligned beams")
    bottom.axhline(predicted, color="tomato", linewidth=1, label="Objective, aligned")
    bottom.errorbar(order, 10 * table.path_cm, 10 * table.path_error_cm, color="navy", marker="o",
                    markerfacecolor="none", linestyle="none", linewidth=1, label="Measured")  # fmt: skip
    bottom.set(ylabel="Path difference\n[mm]", ylim=(61, 64), title="Path difference in every long scan")
    style(bottom)
    bottom.minorticks_off()
    bottom.set_xticks(order, [f"{s.split(',')[0]}\n{d}" for s, d in zip(table.session, table.device)])
    bottom.legend(loc="upper left", ncols=3, fontsize=9)
    figure.savefig(STUDY / "fringes_stray.png", dpi=150)


if __name__ == "__main__":
    main()
