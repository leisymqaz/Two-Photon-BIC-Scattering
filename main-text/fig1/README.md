# Figure 1, phase-referenced count (D08.5 §S2)

`python fig1/replay.py --plot` independently regenerates numerical panels
(b) and (c), and checks the core-state dimensions behind (a). The original
publication-ready artwork is preserved separately under `reference/`.
The code uses the paper's disjoint input/output partitions and exact
finite-band lead surface Green function. The full-band single-variable
convolution is equivalent to the ordered-pair integral of Eq. (S10) for
double occupations. The unordered-pair on-shell columns include the
factor √2. Output phases of the unregistered block are irrelevant to its
singular values; registered inertia is evaluated via Eq. (S19).

Expected at |δ| = 10⁻⁴, Δ=1:

- e=1/2: six isolated levels there, contact rank four, two dark states;
  all nine projections give net jump +2.
- e=−3/2: one isolated level there, contact rank one, no dark state;
  all nine projections give zero net jump.
- Both singular-value products scale quadratically. A log-linear fit
  over 10⁻⁴ to 10⁻² gives slopes near 2, not a claim of finite-offset
  equality to exactly 2. At ±10⁻⁴ the relative quadrature discrepancy
  for 320 vs 480 is under 1.2×10⁻⁸ on the reference run.
- Active interaction rank two, g=(4,0,−4,0): all nine signed jumps are +1
  at e=−3/2 after projecting onto the nonzero channel range.
- Eight synthetic one-photon reflection samples independently recover
  the four one-particle poles and their four contact weights.

Outputs: CSV (no preloaded curves), JSON, and optionally PDF. Panel (a)
is checked against the model but its schematic is not redrawn. A double
precision replay can vary slightly across BLAS versions. For the no-BIC
quadratic zero, the individual branch signs need not be trivial; the
inertia is always reported as a **net** jump.
