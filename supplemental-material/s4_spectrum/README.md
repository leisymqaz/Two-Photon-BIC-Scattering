# Fig. 2 and selected S4 computations | Q059 D08.5

Run from this directory, using Python 3, NumPy and SciPy. No external datasets, GPU or network are needed. Confirmed on Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Keep assertions enabled. One BLAS thread is sufficient (on Windows PowerShell set `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"`).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python reproduce_fig2.py --output run/fig2
python reproduce_fig2.py --regenerate --full --output run/fig2_full
python reproduce_five_mode.py --output run/five
python noise_trial.py --trials 24 --errors 1e-10 1e-8 1e-6 --raw-dir run/noise_raw --output run/noise.json
```

For the noise command alone first create the parent `run` folder. The default Fig. 2 command decodes all six archived records but spot-checks 16 points in panel (d). The full command synthesizes the six sets of raw data afresh, compares them with the archive, then recomputes all 650 plotted detunings from those new records. Output directories are not part of the original sources. The package reproduces numerical values and tests them; the final typeset artwork is supplied in `reference/Fig2_manuscript.pdf`. The checks do not equate an older plot layout with the current figure. `C_boundary_count.csv` excludes the singular point itself; use the one-sided counts there.

| Computation | What it tests |
|---|---|
| Fig. 2(a) | Builds the three constituent amplitudes, verifies that their contact vectors add to zero, checks the visible rank at the coincident energy, and verifies the shifted branch with direct diagonalization. This site-basis calculation is a control, not an input to the blind inversion. |
| Fig. 2(b) | Emits the 24 fit and 9 held-out complex one-photon reflections, the real/imaginary entries of the held-out (7×7) connected kernel at 3.78, and the relative norm error for the prediction of that kernel. First index = output partition; second = input. The 3.78 matrix is not used to fit the spectrum. |
| Fig. 2(c) and S4 clean six-case table | Independently inverts six records using the originally released decoder. Starts with known lead hopping and observations only; fits 16 kernels, predicts seven other kernels, measures the Loewner order and residue ranks, finds global dark steps, checks the entire archived local count curve for the equal-shift and near-detuned cases. At the common pole the result is (N_0+I_B^+−I_B^−−N_{vis}), not the unsigned change of a measured intensity. |
| Fig. 2(d) | Compares independent site-basis transition and fitted-port calculations of the near-zero Hermitian eigenvalue on the original grid, including the 400-point inset. This is a local check, not an input to the global fit. Full-run max absolute difference: (3.53×10^{-8}) in units of inverse Δ, (7.79×10^{-9}) in the inset. |
| S4 five-mode sufficient-sampling example | Independently synthesizes 10 reflection fit nodes and 21 totals with (5×5) complex entries each. The unchanged blind decoder returns visible order 13, one BIC at −2.000000000033907 and one at 3.000000000027244 in units of Δ. Direct Hamiltonian diagonalization independently confirms the counts and energies. Maximum relative error on seven held-out connected kernels: (5.37×10^{-11}). This is a numerical example at the stated bound, not a proof of minimality. |
| S4 fixed-seed finite-precision table | Simulates the original 216 pairs of noisy sweeps plus three clean cases (seed 759406). All nine noisy rows repeat the archived right/wrong/unassigned/false-positive counts. Of 144 noisy negative controls, 30 were assigned zero correctly and 114 had no assigned count. This is synthetic, not a detector noise model. |

**Reading a clean result.** The optical model is in energy units Δ=1. At (E_*=0.34), case p0 has free multiplicity 1, residue rank 2, and boundary inertia 0→2, hence one dark level; p5 has 0→1, hence none. Four further controls are included. A held-out error of a few (10^{-12}) on this grid is a floating-point calculation, not an experimental uncertainty. Raw records and fresh forward synthesis agree at about (10^{-15}) relative in this checkout. Tiny last-digit platform differences are expected, especially near an ill-conditioned pole.

**Data/implementation provenance.** `raw_3mode/p0.npz` to `p5.npz` are unmodified numerical records from the original C20 Fig. 2 reproducibility archive. The public command reads `J,x,r,x_fit_count,E,E_fit_count,split,S2c` only. The physical settings are stored separately in the synthetic source `generate.py`, never imported by `blind.py`. The original study's common operators, generator and decoder were preserved byte-for-byte. Raw six-setting regression records came from C20; panel (a),(c),(d) archived display arrays came from C22. The D06 finite-precision implementation, output and CSV were matched to the D08.5 table before inclusion. Both versions of panel (c) use the same integer: older archive keys call it `j`, D08.5 uses (I_B=n_-(G_0-G)). `reproduce_fig2.py` and `reproduce_five_mode.py` are new orchestration/replay scripts, not the historical figure-layout source. The five-mode generator is a reimplementation of the stated S4 model and grids; it does not claim to be the authors' original five-mode script.

**Output and limits.** `verified/` contains the actual fresh results from the runs above (apart from a duplicate of the 1,501-position panel-c table already in `reference/`). The `archived_inputs_fresh_decode.json` file uses unmodified NPZ records; `fig2_summary.json` uses the freshly synthesized NPZ records. `reference/` holds historical benchmark data, not input for the blind fitter. These scripts cover Fig. 2, the six-case S4 fit, the five-mode example and the specified finite-precision test only. They are not a recreation of the 0.438Δ two-model test or of the finite-packet or circuit studies. Units, conditions, energy grids and matrix normalization are in the D08.5 Letter and S4.

## Fig. S2 extension for the Supplemental Material package

Run `python reproduce_regular_0438.py --output run/regular_0438`.
This independent implementation starts with D08.5 Eq. (S36), generates the
full complex inputs for Models I and II, and carries out a blind fit using
the 2401 / 2053 quadrature orders for synthesis / inversion. It verifies
the zero of each central 3 × 3 boundary difference by exact rational
arithmetic, the leading two minors and the complementary minor behind
Eq. (S37). It also checks the determinant identity at two exact test
energies, not by general symbolic proof, and recovers `I_B:2→3` vs
`2→2`. The computed port slopes on both flanks are near 1 vs near 2.
This extension **is** the 0.438Δ model missing from the standalone
main-figure package. It emits new synthetic NPZ inputs, sweep CSVs and
the JSON report. The comments under “Output and limits” above describe
the older Fig. 2 entry points only.
