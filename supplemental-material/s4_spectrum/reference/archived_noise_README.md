# Q059 D06 numerical replay

This is a simulation stress test of the Fig. 2 three-mode scattering inversion in Supplemental Material S4. It is not a circuit, instrument, or experimental noise model. The link to the main theory is a distinction: exact finite-data uniqueness can hold even when the fixed-grid strict dark count has no uniform positive error tolerance.

## Run

Python 3.13, NumPy 2.4.4 and SciPy 1.17.1 were used. A fresh run takes roughly two minutes on the computer used to build the manuscript. The included raw arrays are the unperturbed endpoint-normalized reflection and connected scattering kernels. The generator can recreate them from the model parameters given in S4.

    python noise_trial.py --trials 24 --errors 1e-10 1e-8 1e-6 --raw-dir raw_rebuilt --output replay.json

For reproducible runtime, set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 before invoking Python. The reported run used a fixed seed of 759406. Noise draws are keyed by experiment setting, scale, and trial. The result includes all 216 noisy trial pairs and three noiseless checks. Each row in summary.csv uses all trials as the denominator. results.json gives each stage of each trial and the individual candidate energies or rejection reason.

## Forward and inverse operators

- generate.py solves the one-photon endpoint boundary problem in the physical site basis, then synthesizes the continuum connected two-photon amplitude using 480-point Gauss--Legendre quadrature per subinterval. The released arrays include 24 reflections and 16 complex 7-by-7 kernels for fitting, plus nine reflections and seven other kernels reserved for testing. In/out partitions are disjoint.
- noise_trial.py applies raw complex amplitude and partition-index phase errors before any inversion. The additive connected-kernel error is relative to the Frobenius entry RMS of each unperturbed kernel. The one-body and channel phases are shared over energies within one sweep but redrawn across sweeps. These are synthetic errors, not estimates for a real receiver. No experiment-dependent phase registration or loss is modeled.
- The one-body calibration starts with a real degree-bounded rational solve and refits the complex raw reflection with positive one-body residues and a sans-point-spectrum edge test for this model. It uses an order upper bound of three, not a prescribed actual mode count. The de-embedding removes the known leads via the calibrated wave functions, free Green function, and Dyson identity before the rational fit; it never computes the phase-aligned Z used in the local sign method. Quadrature on the inverse side uses 320 nodes per subinterval.
- The empirical rank threshold is max(1e-9, 3 times the difference norm of the two Loewner sweeps divided by twice the Loewner norm from mean input). The first discarded normalized singular value must be at most 0.8 times the cutoff and the last retained one at least 1.25 times the cutoff. The common rank and positive pole/residue checks follow the nominal S4 decoder in blind.py. Additional held-out raw amplitude comparisons reject poorly predicted sweeps; no held-out node feeds back into the inference.
- The estimator searches the [-3.97 J, 3.97 J] grid for steps of the cumulative count and refines the brackets. A nondecreasing scan, agreeing left baselines and consistency with the fitted visible rank are numerical consistency checks; they are not certificates for arbitrary models. Ground-truth dark energies, actual Kerr shifts and counts are accessed in synthesis and post-fit scoring only.

The raw outputs for the three cases are p0 (strict BIC), p5 (near detuning), and p1 (larger detuning). The near-detuned control returns no accepted count at epsilon=1e-8 or 1e-6. Zero observed false positives applies to the 30 accepted noisy control trials, not to the rejected trials or to the full model class.

