This project is the data analysis project for exp-cavity_scan, which you will have access to read there. Everything is managed by datman

## Names of the devices on the Fab-2 chip

`2918-D0-U0-M0`, in this order:

- `2918`: target wavelength in nm of the cavity with mirror holes. The design is scaled in the plane to reach it: 2878 to 2968 in steps of 5
- `D0`: design-0 (0 to 4)
- `U0`: replica unit 0 (4 replicas of each design and scale)
- `M0`: number of mirror holes on each side, here 0 (0, 2, 4, 6 or 8). `wg` instead of `M…` is the plain waveguide of the same unit, without holes: the background for its cavities

Designs and simulations: `OneDrive - UCB-O365/MyFiles/Notes/Atom-Photonics/Fab-2 Design` (`main.tex`, `images/pcc`).
