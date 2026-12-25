# Where do the fringes in the waveguide scans come from?

Analysed by Claude on 24 December 2026, from the raw data in datman, tidy3d simulations of the device, the layout
of the setup (`tool-Olayout/breadboard-v4.olayout.json`) and the model of the objective (`sim-reflective_objective`).

## Conclusion

**The fringes come from the reflective objective.** The middle of its convex secondary mirror sends a little of the
input beam straight back into the output beam. This stray beam never reaches the chip, and interferes with the signal,
which travels 62.5 mm further. Four results support this, none of them using a fitted parameter of the objective:

| | Measured | Stray beam from the secondary mirror |
|---|---|---|
| Path difference | 62.54 ± 0.07 mm | 62.66 mm (62.61 to 62.77 for misaligned beams) |
| Contrast against signal, same setup, other device | signal^−0.52, −0.49, −0.40 | signal^−0.5 |
| Contrast with y-polarized light | 1.4 to 2.6% (waveguides) | 3.5% at best alignment |
| Contrast without polarizer | 16% (waveguide) | between 3.5% (y) and 29% (x) |

It is not yet confirmed by an experiment on the objective itself. The first test below would do that.

![Stray beam](fringes_stray.png)

## What is ruled out

- **The waveguide.** A round trip is 0.24 mm of optical path, 250 times too short. The simulated device alone varies by
  ± 0.004% over the scan.
- **Everything the signal passes on its way**: fibers, lenses, polarizer, pellicles, beam expanders, detector. Fringes
  made there have the same contrast for every device. Measured on 18 December, they grow from 2.6% to 5.6% (M0) and 7.0% (M8)
  when the signal falls from 444 to 74 µV.
- **Shortcuts from the input to the output arm.** In the layout they all save at least 108.9 mm. To save 62.5 mm, the light must
  turn around 31.2 mm of path before the chip, and the back face of the objective is already 54.6 mm away. The point
  is therefore inside the objective: z = 23.41 mm from its back face, where the secondary mirror is at 23.37 mm.
- **Any two parts of the setup.** No pair is within 2.8 mm of the right path difference. The nearest are 57.6 mm (chopper and M26), 59.6 mm
  and 65.3 mm. Moving, tilting or removing the chopper left the path unchanged, as did cleaning a mirror and taking the pellicles off.
- **Other faces of the objective**: the mount (109 mm) and the plane of the primary (83 mm) are far off, and the best scans show at most 0.3% there.

## How the numbers were made

**Path and contrast** (`stray_beam.py`): the fit below, on the logarithm of the signal, for all eight long scans. The four
precise ones give 62.32 to 62.79 mm, which scatters more than their errors; the error of the mean includes this.

**Stray beam** (`objective.py`): overlap of the input and the output beam on the surface of the secondary mirror, for beams of 2.2 mm radius
that meet at ± 5.67 mrad. It carries 1.35e-6 of the input power, from a patch about 0.1 mm in radius. Beams of 1.9 to 2.6 mm,
up to 1 mm off the axis, give 0.35e-6 to 2.5e-6.

**Signal** (`objective.py --run`): tidy3d, with the ring-shaped focus of the objective on the couplers. Its shape agrees with
`lmm40x.py` (overlap 1.000 without the vanes, 0.987 with them). From input beam to output beam 4.5e-3 of the power gets through for y and
6.5e-5 for x. This is why x-polarized light shows the fringes so clearly: the stray beam is as strong, the signal 70 times weaker.

## The fit and the mapping

Same model as in `2026-12-19_S1-D1-U1-WG_modeling`, for currents above 62 mA (`fit_scans.py`).

![Fit](fringes_fit.png)

For `20261223-154227-5t4v`, valid from 62 to 99.5 mA (`results/tuning.csv`), I in mA:

    wavenumber [cm⁻¹] = 3421.991 − 0.13573 (I − 80) − 0.000413 (I − 80)²

| Current | 62 mA | 70 mA | 80 mA | 90 mA | 99 mA |
|---|---|---|---|---|---|
| Vacuum wavelength | 2920.30 nm | 2921.15 nm | 2922.28 nm | 2923.47 nm | 2924.61 nm |

## The device alone

`simulate.py` uses an ideal Gaussian spot and a wide spectrum. The waveguide does make fringes of its own, but one
period is about 33 nm, and the scan covers 4.3 nm.

![Device](fringes_source.png)

## What is not settled

- The predicted contrast is 1.3 to 2.4 times the measured one for the waveguides with polarizer. Larger or off-centre beams at the
  objective explain a factor of up to 2. The real beam sizes were not measured; 2.2 mm is the average of the layout.
- Something else within about 0.1 mm of the mirror's vertex along the axis, such as its mount, would give the same path.
- The strong fringes without polarizer (15 to 18%) are only explained if about 91 to 96% of the light is x-polarized **and** the coupling was
  6 to 8 times worse than in the scan with polarizer. The signal did rise from 78 to 334 µV when the polarizer went in and the
  coupling was redone (18 December), and a polarizer cannot add light. The polarization itself was never measured. These two numbers were chosen to fit
  the scans, so this is not a test of the model.
- The scans with the laser straight on the detector cannot rule anything out: two do not follow the laser power, and the others are too noisy.
- The substrate below the device and the three vanes of the objective are not in the simulation.

## Tests and cures

1. **Step the chip along z at a fixed current**, best on M8 without the polarizer. Only the signal's path changes, so it must oscillate with
   a period of 1.57 µm. This is more than half a wavelength (1.46 µm) because the light arrives at an angle; it comes from the simulated
   device and focus. Fringes from anywhere in the beam path would not move.
2. **Cure without new parts: read every point at three heights, z − 0.78, z and z + 0.78 µm, and average X and Y with weights 1 : 2 : 1.**
   The stray beam's fringes cancel. In the model 0.1% of them is left, and 3% if the steps are 10% wrong (two heights: 16%). Random position errors
   of 50 nm leave 12%. The signal itself changes by 2%, equally for all wavelengths.
   With couplers 1 µm off sideways and beams 1 mm off the axis it changes by 20%; three heights still leave 0.5% at most, a sine 4%.
   Here z is the growth direction, which is **x of the stage** (`CHIP_TO_STAGE` in `exp-cavity_scan/alignment.py`).
3. **Better cure: shake z during the scan**, as a sine of 1.20 µm peak to peak at about 19 Hz. It needs no extra time, whereas each step of
   cure 2 has to wait for the lock-in (2.3 s for 0.5 s time constant, first order).
   - Any frequency from 5 to 60 Hz leaves less than 0.1% with 1 s averages. It only has to be fast against the average, not against the chopper (600 Hz).
     Avoid 150 Hz and above: 24% is left at 200 Hz, 62% at 600 Hz.
   - An amplitude error of 5% leaves 6%, one of 10% leaves 13%. Tune the amplitude until R no longer changes when the mean z moves by 0.4 µm.
   - BPC303 (manual 22883-D03): about 200 Hz bandwidth in closed loop. EXT IN is added to the software value, 10 V is the full scale,
     so 0.60 V peak to peak at 20 µm of travel. Kinesis also has a built-in waveform (`PBC_SetLUTwaveParams`), not tried yet.
   - Stage: resonance 375 Hz empty, 200 Hz with 275 g, 150 Hz with 575 g. Thorlabs lists this for the MAX312D; not confirmed for the MAX311D.
4. **See the stray beam alone**: without polarizer, move the chip to a blank area. About 0.3 to 0.75 µV must stay, and vanish when the input beam is blocked.
   The noise is 0.3 to 0.4 µV per point, so average for a minute.
5. **Opaque dot of 2.0 to 2.4 mm on the back face of the objective**, centred. The objective blocks this part of the beam anyway. The model gives
   5 to 20 times weaker fringes, not zero, because light bends around the dot. 60 mm further away it works less well.
6. Keep the polarizer, and optimize the coupling: contrast falls with the square root of the signal.

## Files

| File | What it is |
|---|---|
| `waveguide.gds` | The layout: pieces merged, 1 nm cracks closed, centred, arms equally long. Layer 0 tantala, 1 undercut |
| `format_gds.py` | Made it from `Fab-2_waveguide-clip.gds`, which is no longer in this folder |
| `fit_scans.py` | Fit of four waveguide scans, 10 s; writes `tuning.csv`, `fits.*` |
| `simulate.py`, `analyze.py` | The device alone in tidy3d (`--run`, 0.3 FlexCredits), and the first two figures |
| `layout_paths.py` | All path differences in the setup. Runs in the environment of `tool-Olayout` |
| `objective.py` | Stray beam and signal through the objective (`--run`, 0.1 FlexCredits) |
| `stray_beam.py` | All long scans against the model, and the third figure |
| `results/`, `reference/` | Outputs of the scripts; water lines, copied from the earlier study |

tidy3d reads its key from the environment variable `SIMCLOUD_APIKEY`. It is in `.env` at the top of the repository, which git ignores.
Load it in Git Bash, from there, with `set -a; source .env; set +a`.
