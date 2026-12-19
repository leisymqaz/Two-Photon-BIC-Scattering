# Q059 / S7: four-conductor vacuum electrostatics (Python)

This folder contains a fresh solution, not a replay of saved field energies or a wrapper around commercial software. The only device inputs are the dimensions, homogeneous relative permittivity, and boundary voltages in `geometry.json`. It models the originally specified **electrostatic cell**, not an actual fabricated chip.

## Geometry and model

Coordinates are in µm. The vacuum domain is the box [-10,10] × [-4,4] × [-4,4], whose six walls are grounded. Three metal boxes centered at x = −6, 0, 6, each of size 2 × 2 × 0.35, extend from z = 0.50 to 0.85. The 16 × 2.6 × 0.35 bus extends from z = −0.85 to −0.50. Each metal is equipotential on all six faces. No substrate, dielectric loss, magnetic penetration depth, substrate-dependent fields, or finite-frequency metal response is supplied or inferred. Fields solve div(ε grad V)=0 in the vacuum. Metal volume is represented as constant-potential nodes, so no internal-field mesh approximation to a finite skin depth is required.

## Run

Requires Python 3.10+, NumPy and SciPy. The checked cloud run used NumPy 2.3.5, SciPy 1.17.0. The geometry and script are portable. From this folder on Linux/macOS:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python solve_field.py --max-level 3 --output run
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python solve_field.py --max-level 3 --edge-power 1.40 --output edge_check
```

For PowerShell set `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"` before the same two Python commands. Omitting `--max-level 3` stops one refinement earlier by default. NPZ files are field data, not rendered images; use `numpy.load` without pickle. No external data are downloaded and no specialized solver binary or licence is needed. Each finest run solves about 2.43 million free potentials per excitation.

## Numerical method and outputs

The tensor grid is fitted to every metal and shield face. A vertex-centered 7-point finite-volume stencil uses dual-face area divided by edge length for the bond conductance. Dirichlet voltages are eliminated, then each of the four independent 1 V drives is solved with a symmetric geometric multigrid V-cycle and conjugate gradients; the base-grid linear solve is direct. The second mesh family clusters points more strongly towards face planes, resolving conductor edges and corners differently with the same number of unknowns.

- `run/C_L3.json` is the baseline fine 4 × 4 electrode charge matrix, **fF**. Matrix rows and columns are [left, center, right, bus] in physical x order, not a circuit Hamiltonian ordering. Q = CV; mutual Cij are negative, and the closed grounded shield is excluded from this 4 × 4 matrix. Do not interpret −Cij as a frequency before circuit reduction.
- `edge_check/C_L3.json` is the alternate edge-graded four-terminal solution. Coarser L0, L1 and L2 for each family are retained. Last-step differences are empirical mesh changes, **not certified bounds**; tighter iterative residual tolerances do not remove spatial discretization error.
- `field_y0_L3.npz` in either run gives user-geometry coordinates x,z and electrostatic potentials V at y=0 in all four independent 1 V excitation settings. It is an x–z electrostatic potential slice, not a quantum wavefunction or an electromagnetic eigenmode.
- All JSONs record the port-charge matrix, an independent field-energy integral (VᵀCV/2), total charge closure including the grounded shield, reflection symmetry, reciprocity, eigenvalue sign, residuals, grid spacings and sizes. A two-plate analytic case with insulating lateral walls checks normalization. Grounded enclosure results are not extrapolated to free space.

The circuit Hamiltonian, transmon parameters and two-photon state inference are separate from this electrostatic calculation.

## Verified results

The reference mesh sequence used 3,648, 34,215, 293,739 and 2,429,883 free nodes. For all sixteen raw coefficients, the maximum relative change (relative to the finer value) was 33.12%, 10.60%, then 3.64%. Across the two *finest* mesh families the values differed by 0.31% to 0.93%. These are two different empirical checks, not bounds on the continuum solution. Baseline final electrostatic capacitances (fF): left–bus −0.08068, center–bus −0.08585, left–right −0.000005232. See JSON for all coefficients and checks. The energy and conductor-flux calculations agreed at about 10⁻¹² fF; this checks the algebraic solution, not mesh accuracy. No adjustments to geometry or permittivity were made to target any prior capacitance.
