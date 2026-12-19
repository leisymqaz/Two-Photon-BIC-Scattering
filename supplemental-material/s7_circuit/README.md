# S7 / Fig. S6: independent Python electrostatics and circuit checks

This module contains no outputs or raw solver files from the former field
calculation. The electrostatic input is the geometry and boundary data in
electrostatic/field/geometry.json. It is a grounded vacuum cell with four
equipotential rectangular electrodes. Two mesh families were tested. The
circuit map uses weak-coupling capacitance ratios and fixes the mean bus
coupling at Delta/sqrt(3); detunings and Kerr shifts are prescribed.
"Ideally canceled" means the off-diagonal direct hoppings are set to zero
at fixed bus couplings; it is not a realized compensation circuit.

From this directory (requires NumPy, SciPy and Matplotlib):

    python electrostatic/run.py --out trial
    python transmon_check.py transmon_output.json

The first command recomputes four 3D fields, their Maxwell matrix, the
two finite-lead unitary trajectories, and blind fits from two new sets of
synthetic complex port data. The calculation at 10.35 microseconds gives
22.05% and 22.00% pair retention. Inversion returns visible dimensions
6 and 5, and dark counts 0 and 1. The new finest reference mesh has
about 2.43 million free nodes. For a quick solve, add --level 2.
A second edge-graded mesh gives the same model counts, not a strict
continuum error bound. No experimental measurements are claimed.

The second command reproduces the independent transmon-bus design in
the second half of S7. It performs the Eq. (S50) charge-matrix calculation,
the rank-9/rank-10 pair comparison, and the auxiliary 10 kHz loss budget.
The earlier, unrelated geometry-specific branch of these source
programs was excluded; Eq. (S50) and its numerical checks are unchanged.
