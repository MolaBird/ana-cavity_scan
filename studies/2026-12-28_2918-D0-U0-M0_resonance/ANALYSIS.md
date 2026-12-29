# Is there a resonance in 2918-D0-U0-M0?

Analysed by Claude on 28 December 2026.

## Motivation

2918-D0-U0-M0 is a photonic crystal cavity of design-0, scaled to 2918 nm, without mirror holes (names: `CLAUDE.md`). In the simulation it
resonates at about 2918.07 nm with Q ≈ 6.6e3, nearly all of it limited by the light leaving along the beam, which is what we detect.

The measurement was done in air. The Ta₂O₅ is sputtered with an ion beam and should hold very little OH in the bulk, so the main loss is probably water on
the surface. If this absorption alone gives Q ≈ 1e3, the resonance is about 8 times wider and much lower than designed. On top of this, the errors of the
fabrication are unknown, so it can sit at another wavelength. Such a weak and wide peak cannot be seen in the raw spectrum. The waveguide next to the cavity
(2918-D0-U0-wg) was therefore scanned 25 minutes earlier, with the same dither and lock-in settings (1 s per point instead of 2 s). It is scaled to the cavity scan and subtracted, to look for anything like a resonance.

| | Entry in datman |
|---|---|
| Cavity, 2918-D0-U0-M0 | `20261228-184806-1kd3` |
| Background, 2918-D0-U0-wg | `20261228-182311-a3e2` |
| Control without cavity, 2923-D0-U0-wg | `20261226-163423-xd7n`, `20261223-154227-5t4v` |

## Result

**No resonance found.** The cavity scan is the waveguide scan times 0.079, within −2.2 and +3.2%, from 2916.9 to 2924.8 nm.

![Result](resonance.png)

- **The expected peak is not there.** With an absorption Q of 1000 it would have a loaded Q of 870, be 3.4 nm wide and reach 1.6% of the waveguide signal, which is 20% of
  the background. The fit at 2918.07 nm gives −1.1%. When the expected peak is added to the data, the fit finds +18.9%, so the subtraction does not hide it.
- **The strongest bump, +3% at 2924.1 nm, is not convincing.** The phase of the lock-in jumps right before it (2923.9 nm), and the scans without cavity rise
  there as well, so part of it comes from the waveguide scan that all of them are divided by. It is also about 0.7 nm wide; a cavity mode that narrow should be 100 times stronger.
- **Bumps of a few percent prove nothing here.** Another plain waveguide, treated in the same way, differs by −8 to +7%, and by 15% at the short end. This pattern
  is the same on 23 and 26 December.

What this says about the cavity, if its resonance is within the scan and its couplers work like those of the waveguide:

| Loaded Q | Expected peak, % of background | Conclusion |
|---|---|---|
| above 1500 | 60 or more | Ruled out: 3 times more than any difference between waveguides |
| 870 (absorption Q 1000) | 20 | Unlikely: the backgrounds would have to differ by just the opposite, and waveguides do differ by up to 20% when fitted with so wide a peak |
| below 400 | less than 4 | Would not be noticed |

So either the resonance is outside the scan, or absorption is stronger than assumed, or less light reaches this cavity than the waveguide.

## Two remarks on the estimate

- The peak falls with the **square** of Q: (870 / 6900)² = 1.6%, about 60 times less than designed, not 10 times.
- I read Q ≈ 6.6e3 from the simulated trend for no mirror holes, not 8e3 (Q/V is 8.7e3). With 8e3 the expected peak would be 14% of the background instead of 20%.

## What to measure next

1. **Scan M0 cavities of neighbouring targets** (2908, 2913, 2923, 2928, …), each with its waveguide. A resonance moves by 5 nm from one to the next, everything else stays. The laser
   covers only 8 nm, and 2918.07 nm is just 1.2 nm from its short end. From the simulated scaling, an error of 0.2% of all in-plane sizes already moves the resonance by 4 nm.
2. **Measure the waveguide before and after the cavity**, and a second waveguide of the same target (2918-D0-U1-wg). This gives the real error of the background.
3. **Stay with M0.** With two mirror holes the peak would be 15 times lower at the same absorption.
4. **Find out where the 8% background comes from.** On the Connor chip M0 and M8 both gave 17% of the waveguide, so this light does not go through the cavity mode. Less of it makes any peak clearer.
5. Dry the chip (nitrogen, vacuum or heat) and repeat. A peak that was limited by water must grow.

## Method

`python find_resonance.py` (10 s) does everything.

1. **Wavelength:** the water lines in the waveguide scan, with a cubic tuning curve. 37 mA is 2917.97 nm, 80 mA is 2922.27 nm. More or fewer knots in the baseline change this by 0.002 nm.
2. **Background:** cavity = scale × waveguide + offset, fitted to X and Y together, for currents above 24 mA. The offset (5 µV, constant) matters: at low current, which is where 2918 nm is, it turns the phase of the
   weak cavity signal. A small shift in current (−0.016 mA) and a difference in water vapour are fitted as well.
3. **Search:** a Lorentzian of every loaded Q from 300 to 6600 at every wavelength, fitted together with scale and offset.
4. **Expected peak:** symmetric cavity, added to the background. If it interferes with the background instead, its effect is larger, so this is the careful case.
