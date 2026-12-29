# What causes the dips in the S1-D1-waveguide current scan?

First analysed by Claude on 21 December 2026 from an image of the plot; redone on 22 December from
the raw data in datman. The conclusion did not change.

## Conclusion

The dips near 70, 77, 82 and 91 mA are almost certainly absorption by water vapour in the air along
the beam path. The laser tunes across four water features as the current rises. The spec sheet shows
the same four features at lower currents, because it was measured at 25 °C.

This rests on line positions, depths and widths. It has not been confirmed by experiment; the tests
at the end would do that.

![Scan, fit and water lines](water_lines_fit.png)

From top to bottom, with a dotted line at every water line:

1. The scan, the fit, and the smooth profile in the fit, without water and fringes.
2. The water cross-section at the laser's wavenumber.
3. The fringes: the scan divided by the profile and the absorption of the fit, and the fitted sinusoid.
4. The residual (measured − fit), with a band of ± one standard deviation.

| Fitted current | H2O line (cm⁻¹) | Vacuum wavelength | Fitted depth | Predicted at 25 °C from the tuning chart | Feature on the 25 °C power curve (read by eye) |
|---|---|---|---|---|---|
| 70.4 mA | 3423.24 + 3423.28 | 2921.19 nm | 14% | 52.0 mA | small notch, 51 mA |
| 77.5 mA | 3422.33 + 3422.37 | 2921.99 nm | 10% | 59.9 mA | kink, 59 mA |
| 81.9 mA | 3421.74 | 2922.49 nm | 15% | 64.7 mA | kink, 64 mA |
| 90.6 mA | 3420.50 | 2923.55 nm | 38% | 74.3 mA | clear dip, 73 mA |

Two weaker lines are in range as well: 3419.95 cm⁻¹ at 94.4 mA (7%) and 3424.09 cm⁻¹ at 63.9 mA (2%).
The data do dip near 94.4 mA, but fringes of similar size make this only weak support.

## Files

| File | What it is |
|---|---|
| `fit_water_lines.py` | The whole analysis. Start reading at `main` |
| `water_lines_fit.png` | The figure above, redrawn by every run |
| `reference/hitran_h2o_lines.csv` | The 11 H2O lines stronger than 5e-23 cm/molecule, 3417–3431 cm⁻¹ |
| `reference/hitran_other_gases_strongest.csv` | Five strongest lines of CO2, N2O, CH4 and NH3, 3418–3425 cm⁻¹. Read by people only |
| `reference/spec_sheet_*.png` | Photos of the laser's spec sheet |

The raw data is the datman entry `20261218-153332-0dn6` of `exp-cavity_scan` (370 points, y-polarizer
in front of the objective).

Both HITRAN tables were compared with the output of the HITRAN server on 22 December 2026, and every
value agrees:

- Water: `https://hitran.org/lbl/api?iso_ids_list=1&numin=3417&numax=3431&request_params=nu,sw,gamma_air,delta_air,n_air,elower`
- Other gases: `https://hitran.org/lbl/api?iso_ids_list=7,21,32,45,76&numin=3418&numax=3425&request_params=molec_id,nu,sw`

## Running it

From the root of the repository, with its environment active:

```
pip install -r requirements.txt
cd studies/2026-12-19_S1-D1-U1-WG_modeling
python fit_water_lines.py
python fit_water_lines.py --save
```

The first command prints all results and redraws the figure; it saves nothing to datman. With `--save`
the results also become a sealed entry of `ana-cavity_scan`, and the raw entry gets a note that points
to it. Each `--save` makes a new entry.

| File in the entry | Contents |
|---|---|
| `fit.json` | The headline numbers, also in the metadata, and the baseline |
| `lines.csv` | Each line's current and depth, and where the spec sheet puts it |
| `pressures.csv` | The fit at other air pressures |
| `start_wavenumbers.csv` | The first step of the fit, from every start position |
| `code/`, `reference/` | Copies of the script and of its inputs |

## Method

**Model.** Only points above 62 mA are used (168 points).

```
signal(I)     = baseline(I) × exp(−water_column · cross_section(wavenumber(I))) × fringes(I)
wavenumber(I) = wavenumber − slope·(I − 80) − curvature·(I − 80)²
fringes(I)    = 1 + amplitude · cos(2π · path · wavenumber(I) + phase)
```

- `baseline` is a smooth cubic spline with 7 knots, standing in for the laser's power curve.
- `cross_section` is a sum of Voigt profiles. The Doppler width is for 22 °C; the pressure width and
  shift use HITRAN's air values at 0.83 atm. That pressure is an **assumption**, typical for the
  altitude of Colorado. Self-broadening and the 1 K difference from HITRAN's 296 K are ignored.
- `water_column` is shared by all lines.
- `fringes` is the interference of two beams with an optical path difference `path`. It is a sinusoid in
  the wavenumber, with the same phase and nearly the same relative amplitude over the whole scan. In
  the current it is not periodic, because the laser does not tune linearly.

The loss function limits the pull of outliers (soft L1, 12 µV scale). The one point flagged as an
overload (89.13 mA) looks normal and is kept.

**Step 1, line assignment, without fringes.** The position of the laser was not taken from the spec
sheet. The fit was started from every wavenumber between 3419.5 and 3424.4 cm⁻¹ in steps of 0.1, and
the best one was kept. The slope was limited to 0.105–0.150 cm⁻¹/mA and the curvature to
±0.002 cm⁻¹/mA².

**Step 2, with fringes.** The strongest sinusoid in the residual of step 1 gives the start values of the
fringes, then all parameters are fitted again.

| Result | Step 1, without fringes | Step 2, final |
|---|---|---|
| Residual | 9.7 µV | 5.1 µV |
| Wavenumber at 80 mA | 3421.992 cm⁻¹ | 3421.991 cm⁻¹ |
| Slope | 0.1370 cm⁻¹/mA | 0.1365 cm⁻¹/mA |
| Curvature | 0.00041 cm⁻¹/mA² | 0.00041 cm⁻¹/mA² |
| Tuning rate at 70 and 90 mA (sheet: 0.106) | 0.110 and 0.124 nm/mA | 0.109 and 0.124 nm/mA |
| Water column | 2.87e19 molecules/cm² | 2.85e19 molecules/cm² |
| Lowest point of the 77 mA dip (measured: 77.1 mA) | 77.5 mA | 77.0 mA |
| Fringe amplitude | | 2.6% of the signal, 10 to 14 µV |
| Fringe period in frequency | | 4.81 GHz = 0.1603 cm⁻¹ |
| Fringe period in current | | 1.25 mA at 70 mA, 1.11 mA at 90 mA |
| Optical path difference | | 6.24 cm |

The water result does not depend on the fringes. A second harmonic does not improve the fit. The
largest residuals left, about 20 µV, are on the steep side of the 91 mA dip, where an error of 0.1 mA
in the current is enough to cause them.

**Competing solution.** The next distinct minimum of step 1, at 3424.3 cm⁻¹, has a residual of 14.0 µV,
and 13.1 µV with fringes. It needs the tuning to slow down as the current rises, pushes the slope to
its lower limit, and puts the 91 mA dip near 2921.2 nm, almost 3 nm from the sheet's 22 °C curve. It was
rejected on these grounds.

**Spec sheet.** Marker positions on the 20 and 25 °C tuning curves were read by eye from the photo
(error about 1 mA) and fitted with quadratics; they are in `spec_sheet_tuning`. Placed on the 25 °C
curve, the fitted lines fall within about 1.5 mA of the four features on the 25 °C power curve. That
curve was not used in the fit, so this is an independent check.

**What is assumed, fitted and inferred.**

| Quantity | Value | Status |
|---|---|---|
| Air temperature | 22 °C | Assumed |
| Air pressure in the fit | 0.83 atm | Assumed, typical for the altitude of Colorado |
| Relative humidity | 30% | Assumed. Not used by the fit, only to turn the water column into a path |
| Water column | 2.85e19 molecules/cm² | Fitted |
| Path through air | 1.46 m | Inferred from the water column at the assumed humidity |
| Air pressure | 0.75 ± 0.04 atm | Inferred from the line widths, by a separate fit with the pressure left free |

The error of the pressure is statistical only: the spread of 100 fits to points drawn at random from the
scan (bootstrap). The value suits open air rather than a low-pressure cell, and the assumed 0.83 atm is
about two standard deviations away. The line assignment is the same at every pressure:

| Assumed pressure | Residual | Path at 30% humidity |
|---|---|---|
| 0.5 atm | 7.4 µV | 1.16 m |
| 0.7 atm | 5.0 µV | 1.33 m |
| 0.83 atm (used) | 5.1 µV | 1.46 m |
| 1.0 atm | 6.0 µV | 1.63 m |
| 1.2 atm | 7.4 µV | 1.74 m |

**Other gases.**

- CO2 and CH4: their lines here are at least 10,000 times weaker than the main water line.
- N2O and NH3: their lines are within a factor of about 10 of the main water line, but normal air
  holds only about 0.3 ppm N2O and typically a few ppb NH3, against roughly 1% water.
- C2H2: HITRAN lists no lines in this range.

Gases beyond these five were not checked.

## Open points

- **Origin of the fringes.** Two beams that differ by 6.24 cm of optical path (refractive index ×
  length) make them. For a reflection back and forth between two surfaces that is 3.1 cm of air, or
  less in a material. Which surfaces these are is not known.
- **Temperature mismatch.** At 22 °C the sheet predicts the dips at about 61, 69, 73 and 82 mA, roughly
  9 mA below where they are. The laser behaves as if it were at about 19 °C. Less self-heating under
  pulsed or modulated drive, or a temperature sensor offset, could explain this. The cause is not
  established.
- **Path length.** The fit gives a water column, not a path. It means about 2.2, 1.5 or 1.1 m at 20, 30
  or 40% relative humidity and 22 °C. Compare this with the setup and the actual humidity.

## Tests that would confirm it

1. Purge the path with dry N2: all the dips should shrink together while the fringes stay.
2. Change the length of the air path: the dips should deepen with more air.
3. Warm the laser by 1 °C: all the dips should move down by about 2.6–3 mA.
