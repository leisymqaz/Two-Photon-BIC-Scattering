# Q059 D08.5 · SM S6: finite-packet phase contrast (Fig. S5)

**Rerun, not a digitization.** Starting from the real three-mode Hamiltonian and a single tight-binding lead, the program integrates the connected complex two-photon kernel, checks the 481 × 6 projected 3 × 3 matrices against the archived arrays, then regenerates 2048 synthetic receiver scans for every control and noise level. It does not use an experiment, fit a linewidth, or infer a strict BIC from a noisy phase reversal.

## Run

Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 were used for the reference run. SymPy is required for the optional exact checks, and Matplotlib only for the diagnostic figure. From this module:

    python reproduce.py
    python reproduce.py --plot
    python exact.py

Each command writes to `outputs/` by default; pass `--out <directory>` to keep the supplied files intact. Set `OPENBLAS_NUM_THREADS=1` if your BLAS runtime starts many threads for small matrices. The physics and receiver replay typically takes a few seconds. The default replay asserts agreement with the stored complex matrices, all 12 count triples (and raw determinant controls) and 12 quantiles per row. The amplitudes/quantiles allow small numerical-library differences; the count checks are exact.

### Data flow

1. `upstream/bus_phase.py`: original retarded tight-binding propagator, two-body resolvent integral, and normalized port-partition wave packets. The one-body parameters are h = [[669,300,0],[300,-131,0],[0,0,469]]/700, w = (1,1,2)/4 and J = 1.5 in units of Δ. g₂ = g₃ = −1; the array order is g₁ = −1, −0.8, −1.2, −0.98, −1.001, −0.999. E★ = 0.34, partition intensity RMS = 0.004, total-energy intensity RMS = 0.003 and local pure dephasing γφ = 0.0005. This is the vacuum-to-pair coherence at zero temperature; no shot records from hardware are used. The full dephased forward integration is rerun for the figure, not inferred from the archived forwards.
2. `upstream/packets.py`: original cubic interpolation of the complex matrices and original correlated Gaussian receiver law. The phase ratio is det S / [S₂₂ cofactor₂₂(S)]; each synthetic scan combines the two wings of five finite-energy pairs before classification. All scans are numerical. The figure uses `one_run`, not the distinct 3000-trial stress-test routine in the upstream physics script. Seeds and original quantiles are frozen in `reference/receiver_rows.csv`.
3. `reproduce.py`: runs six settings at both ε = 3×10⁻⁵ and 10⁻⁴ (12 × 2048 synthetic scans), writes all clean spacings for Fig. S5(a) and scan quantiles and counts for Fig. S5(b). The optional PDF is a new, labeled data check, not an attempt to reproduce the published typography. `exact.py` checks the external determinant, the dark-source derivative norm, and the ideal dark multiplicity with rational arithmetic. The analytic sign-stability inequalities elsewhere in S6 are not Monte Carlo claims.

### What was recovered

The original `Q059_Bus_FigureSource.zip` provided the two upstream scripts and the frozen reference arrays; the same forward script and arrays are byte-identical in the separate phase-evidence archive. Only the relevant pure-dephasing slice and 12 matching receiver rows are distributed here. These sources predate the D08.5 layout; their inputs and results were matched to the D08.5 SM itself. Archived SHA-256:

| Unmodified upstream object | SHA-256 |
|---|---|
| `inputs/bus_phase.py` | `5b13997fd85aa9dcabfc7b0197920dad5e6a05b4c61459850dc38844955e1684` |
| `inputs/packets.py` | `c4e7f95ffb1fdeaa283b128aa7f675d9db4734146266dcf24a1964d3b78615fa` |
| `inputs/bus_packets.npz` (nine γ values, source of the selected slice) | `20fdecbc358816525e51ee682ffea1388901b049f4b30054af62d5e2531ca9d6` |
| `inputs/bus_packets.csv` (source of the selected rows) | `ac105303060d5620695cd33a648d4bea24a87c3276cefde74e21fb4bde953b81` |

### Key checks

At s = 0.008, the ideal dephased phase cosines (z) are −0.970065, +0.860776, +0.857199 and −0.741359 for the first four settings. The smallest normalization denominator in the whole grid is 2.03426×10⁻⁶. All 2048 true-BIC scans and both sets of 2048 near-dark scans pass the crossing-like gate at the figure noise level. 2047/2048 and 2048/2048 far-control scans are touch-like; all 2048 intermediate scans are unresolved. Thus the phase pattern is meaningful at finite resolution but cannot distinguish strict darkness from the two detuned long-lived controls.

At ε = 10⁻⁴, 1814 and 1863 scans, respectively, are touch-like in the two far-detuned settings. The remaining 234 and 185 scans **in those two settings** are unresolved; this is not a statement that every scan of every other setting is unresolved. The full count table is in `outputs/S5b_receiver_all.csv`. Exact lossless multiplicities come separately from `outputs/monochromatic_exact.json`.

### Sign-stability examples in the opening of S6

    python sign_stability.py

This uses the sibling `s1_s2_ports/replay.py` distributed in the SM bundle. When running this module separately, specify `--port-replay PATH/TO/replay.py`. It reuses the four-mode forward propagator to obtain the median count intervals [0,0] and [−1,1] at offsets 10⁻³ and 10⁻⁴ from −3/2. The two minimum eigenvalue magnitudes are 2.65001×10⁻⁸ and 2.66796×10⁻¹⁰. A separate three-mode boundary calculation for Models I and II of S4 returns minimum endpoint gaps 2.58121×10⁻⁴ and 4.58413×10⁻⁶. These are independent ideal-model checks of the numerical examples accompanying the bounds, not receiver simulations and not proofs of the general inequalities.
