# Study: Fringes Modeling

As found in `2026-12-19_S1-D1-U1-WG_modeling`, 
the transmission signal of the waveguide consists of: 

- a smooth current-outpower curve intrinsic to the laser itself
- water absorption dips around 2923 nm
- sinusoidal fringes.

In this study I want to find out the source of this fringe. 

## The setup

As you can find the datman gallery. There are two separate set of devices: Connor_devices, Fab-2_devices.
The waveguide devices are identical in these two set, and the gds file is provided

Use the data 20261223-154227-5t4v for analysis.

Coordinate system: x=along nanobeam, y=transverse to nanobeam, z=growth direction

## Current understanding

If you compare 20261216-185821-0d2s and 20261218-153332-0dn6. The difference is that the ladder one has a y-polarizer (corresponding to excitation of TE fundamental mode), and the fringe contrast is drastically reduced because of that. And note that for cavities similar fringes can be oberved as well in Connor devices (in Fab-2 devices the mirror is too good and barely saw transmission)

My guess is that x-polarized light propagates back and forth in the waveguide and interferes with itself. 
The grating couplers on both end could also played a role. However, 20261222-203240-shk0 used a different coupler designs and got identical fringes so it's less likely than waveguide interference.

## Tasks

1. Format the gds file if it's not formatted well yet.
2. Do the same fit as `2026-12-19_S1-D1-U1-WG_modeling`, and get a mapping between current and wavelength
3. With tidy3d, check whether the fringes can be reproduced and under what condition. The API key is in `.env` at the top of the repository (not in git).

## Other

- use the same plotting style as in exp-cavity_scan as well as in previous studies
- don't save the data to datman directly, I'll do it once it's done
- keep thing compact, organized and lightweight in this folder since it will be packed to datman
- you can install packaged in this workplace venv but remember to add it to requirements.txt
