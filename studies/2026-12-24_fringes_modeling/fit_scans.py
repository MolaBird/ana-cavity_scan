"""Current -> wavelength, and the fringes, for the scan of this study and three to compare.

    python fit_scans.py     fit, print, write results/fits.csv and results/tuning.csv

The model and its constants are those of 2026-12-19_S1-D1-U1-WG_modeling, whose ANALYSIS.md explains
them: signal = smooth baseline x water absorption x (1 + sinusoid in the wavenumber).
Units are in the names: ma = mA, uv = µV rms; wavenumbers are in cm^-1, optical paths in cm.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import datman as dm
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.special import voigt_profile

STUDY = Path(__file__).resolve().parent
RESULTS = STUDY / "results"
SCANS = {  # entry of exp-cavity_scan: what it is. The first one gives the mapping
    "20261223-154227-5t4v": "Fab-2 waveguide, polarized",
    "20261222-203240-shk0": "Fab-2 waveguide, other coupler, y-polarizer",
    "20261218-153332-0dn6": "Connor waveguide, y-polarizer",
    "20261216-185821-0d2s": "Connor waveguide, no polarizer",
}
WATER_LINES = np.loadtxt(
    STUDY / "reference" / "hitran_h2o_lines.csv", delimiter=",", skiprows=1, usecols=range(4), unpack=True
)
AIR_TEMPERATURE_K, AIR_PRESSURE_ATM = 295.15, 0.83  # assumed, as before
FIT_FROM_MA, REFERENCE_MA = 62.0, 80.0
KNOTS = 7
START_WAVENUMBERS = np.arange(3419.5, 3424.5, 0.1)
PATHS_CM = np.arange(0.5, 15, 0.02)
BOOTSTRAPS = 40
SCALARS = ["wavenumber", "slope", "curvature", "water_column_1e20"]
LOWER, UPPER = [0.105, -0.002, 0], [0.150, 0.002, 5]


def cross_section(wavenumber: np.ndarray) -> np.ndarray:
    """Absorption cross-section of water in air, cm^2 per molecule."""
    center, strength, broadening, shift = WATER_LINES
    sigma = center * 3.581e-7 * np.sqrt(AIR_TEMPERATURE_K / 18.01) / np.sqrt(2 * np.log(2))
    detuning = np.asarray(wavenumber)[:, None] - (center + shift * AIR_PRESSURE_ATM)
    return (strength * voigt_profile(detuning, sigma, broadening * AIR_PRESSURE_ATM)).sum(axis=1)


WAVENUMBER_GRID = np.arange(3410, 3435, 0.001)
CROSS_SECTION_GRID = cross_section(WAVENUMBER_GRID)  # interpolated: much faster than the profiles


def spline_basis(current_ma: np.ndarray) -> np.ndarray:
    """The baseline is this matrix times its values at the knots, which span the fitted range."""
    knots_ma = np.linspace(FIT_FROM_MA, current_ma.max(), KNOTS)
    return CubicSpline(knots_ma, np.eye(KNOTS))(current_ma)


def laser_wavenumber(current_ma: np.ndarray, p: np.ndarray) -> np.ndarray:
    offset = current_ma - REFERENCE_MA
    return p[0] - p[1] * offset - p[2] * offset**2


def smooth_signal(current_ma: np.ndarray, p: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Baseline and water, without fringes. p = 4 scalars, 7 baseline knots, [path, cos, sin]."""
    water = np.interp(laser_wavenumber(current_ma, p), WAVENUMBER_GRID, CROSS_SECTION_GRID)
    return basis @ p[4:11] * np.exp(-p[3] * 1e20 * water)


def fringes(current_ma: np.ndarray, p: np.ndarray) -> np.ndarray:
    phase = 2 * np.pi * p[11] * (laser_wavenumber(current_ma, p) - p[0])
    return p[12] * np.cos(phase) + p[13] * np.sin(phase)


def fit(scan: tuple, start: np.ndarray, reach: float) -> tuple[np.ndarray, float]:
    """The best parameters near `start`, and the rms of the residual in µV."""
    current_ma, signal_uv, basis = scan
    level = np.median(signal_uv)
    lower = [start[0] - reach, *LOWER, *[0] * KNOTS]
    upper = [start[0] + reach, *UPPER, *[5 * level] * KNOTS]
    if len(start) > 11:
        lower += [start[11] - 0.3, -0.6, -0.6]
        upper += [start[11] + 0.3, 0.6, 0.6]
    noise = 0.027 * level  # 12 µV for the scan of the earlier study, as there

    def residual(p: np.ndarray) -> np.ndarray:
        factor = 1 + fringes(current_ma, p) if len(p) > 11 else 1
        return smooth_signal(current_ma, p, basis) * factor - signal_uv

    start = np.clip(start, np.array(lower) + 1e-9, np.array(upper) - 1e-9)
    found = least_squares(
        lambda p: residual(p) / noise, start, bounds=(lower, upper), loss="soft_l1", x_scale=np.abs(start) + 1e-3
    )
    return found.x, float(np.sqrt(np.mean(residual(found.x) ** 2)))


def spectrum(scan: tuple, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best sinusoid (cos, sin) in the relative residual for every path of PATHS_CM, and its amplitude."""
    current_ma, signal_uv, basis = scan
    residual = signal_uv / smooth_signal(current_ma, p, basis) - 1
    offset = laser_wavenumber(current_ma, p) - p[0]
    phases = [2 * np.pi * path * offset for path in PATHS_CM]
    waves = np.array([np.linalg.lstsq(np.c_[np.cos(f), np.sin(f)], residual)[0] for f in phases])
    return waves, np.hypot(*waves.T)


def load_scan(entry_id: str) -> tuple:
    table = dm.get(entry_id).read("scan.csv").sort_values("current_ma")
    table = table[table.current_ma > FIT_FROM_MA]
    current_ma = table.current_ma.to_numpy()
    return current_ma, table.r.to_numpy() * 1e6, spline_basis(current_ma)


def fit_scan(entry_id: str, pool: ProcessPoolExecutor) -> dict:
    scan = current_ma, signal_uv, basis = load_scan(entry_id)
    knots = np.interp(np.linspace(FIT_FROM_MA, current_ma.max(), KNOTS), current_ma, signal_uv) * 1.02
    starts = [np.r_[wavenumber, 0.128, 0, 0.3, knots] for wavenumber in START_WAVENUMBERS]
    trials = list(pool.map(fit, repeat(scan), starts, repeat(0.1)))
    # Fringes are added to the three best distinct starts: large ones can upset the ranking without them
    trials.sort(key=lambda trial: trial[1])
    distinct = [t for i, t in enumerate(trials) if all(abs(t[0][0] - u[0][0]) > 0.3 for u in trials[:i])][:3]
    finals = []
    for smooth, _ in distinct:
        waves, amplitude = spectrum(scan, smooth)
        best = amplitude.argmax()
        finals.append(fit(scan, np.r_[smooth, PATHS_CM[best], waves[best]], 0.5))
    finals.sort(key=lambda final: final[1])
    p, rms_uv = finals[0]

    random = np.random.default_rng(0)
    draws = [np.sort(random.integers(len(current_ma), size=len(current_ma))) for _ in range(BOOTSTRAPS)]
    refits = pool.map(fit, [tuple(array[d] for array in scan) for d in draws], repeat(p), repeat(0.5))
    spread = np.std([refit for refit, _ in refits], axis=0)
    signal = float(np.interp(75, current_ma, smooth_signal(current_ma, p, basis)))
    contrast = float(np.hypot(p[12], p[13]))
    return {
        "entry": entry_id, "scan": SCANS[entry_id], "points": len(current_ma), "rms_uv": rms_uv,
        "next_best_wavenumber": finals[1][0][0], "next_best_rms_uv": finals[1][1],
        **dict(zip(SCALARS, p)), "wavenumber_error": spread[0],
        "fringe_path_cm": p[11], "fringe_path_error_cm": spread[11],
        "fringe_amplitude": contrast, "signal_at_75ma_uv": signal, "fringe_at_75ma_uv": contrast * signal,
        "parameters": p, "current_ma": current_ma, "signal_uv": signal_uv, "spectrum": spectrum(scan, p)[1],
    }


def tuning_table(p: np.ndarray) -> pd.DataFrame:
    """The mapping, on whole mA over the fitted range."""
    current_ma = np.arange(62, 101)
    wavenumber = laser_wavenumber(current_ma, p)
    return pd.DataFrame({"current_ma": current_ma, "wavenumber_cm-1": wavenumber, "wavelength_nm": 1e7 / wavenumber})


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as pool:
        fits = [fit_scan(entry_id, pool) for entry_id in SCANS]
    arrays = ("parameters", "current_ma", "signal_uv", "spectrum")
    summary = pd.DataFrame([{k: v for k, v in row.items() if k not in arrays} for row in fits])
    summary.to_csv(RESULTS / "fits.csv", index=False, float_format="%.6g")
    tuning_table(fits[0]["parameters"]).to_csv(RESULTS / "tuning.csv", index=False, float_format="%.4f")
    np.savez(RESULTS / "fits.npz", **{f"{row['entry']}/{name}": row[name] for row in fits for name in arrays})
    print(summary.T.to_string())
