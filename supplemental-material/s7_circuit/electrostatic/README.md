# S7 electrostatics and circuit calculations

An independent numerical replacement for the electrostatic-coupling
example and Fig. S6, not a replacement for the rest of the SI.
No COMSOL binary, saved energies, fields, circuit matrix or spectra are read.
No laboratory data. The manuscript has not been edited.

## Usage

From the extracted directory, with Python 3.12 recommended:

```sh
python -m pip install -r requirements.txt
python run.py --out trial_results
```

The default goes through mesh L3 (approximately 2.43 million unknowns).
Allow multiple GiB of RAM; use `--level 2` to reduce the mesh for a smoke
test. The output must be new or empty. At L3 the driver solves the
four electrode potentials starting from `field/geometry.json`, constructs
the effective circuit, recomputes unitary pair propagation, synthesizes
and blind-inverts fresh complex port matrices, and draws a diagnostic.
`reference/` contains actual outputs, not inputs to the entry point.

## Geometry and method

A 20×8×8 μm vacuum box is grounded on all six faces. The three top
electrodes and bottom bus are equipotential rectangular solids, with
dimensions and positions from the model specification. Each electrode
is driven separately at 1 V. A nonuniform face-aligned Cartesian
discretization enforces the boundary conditions; finite-volume flux and
discrete field energy independently extract the 4×4 Maxwell matrix.
See `field/README.md` for the mesh and solver tests. The field panel is a
fresh numerical derivative of the in-plane potential at y=0.

The circuit uses the prior model's stated weak-coupling map for converting
mutual capacitance to hopping, the left-right reflection symmetrization,
and a prescribed normalization fixing the mean bus coupling at
1/sqrt(3) MHz. The local detunings and Kerr shifts are model inputs.
This is not a determination of absolute circuit frequencies from the
vacuum electrostatic geometry. “Ideally canceled” sets the three direct
hoppings to zero by hand at fixed bus couplings; it does not model an
implemented compensator.

## Baseline independently generated at L3

- Raw max last-step matrix changes between L2 and L3 are 1.08%–3.64%
  across distinct nonzero entries. A same-size edge-graded check shifts
  these entries by 0.31%–0.93%. These are empirical grid checks, not
  formal continuum error bounds.
- Circuit hopping: u=36.6564 Hz, v=8.38911 kHz; common bus couplings to
  the resonators are approximately (565.292, 565.292, 601.467) kHz
  in left–right–center ordering.
- At 10.345 μs, retained vs ideally canceled pair survival is
  22.0463% vs 21.9986%. Explicit 300-/330-site leads agree along the
  reported time series to numerical precision.
- Synthetic fit uses 20 single-photon energies and 12 total pair
  energies with one complex 3×3 connected block each. 5 and 3 nodes
  are held out, respectively. The sixth normalized Loewner singular
  value is ~4.11e-5 vs the numerical floor (~1e-14). Computed visible
  ranks are 6 vs 5. Exact arithmetic separately gives zero vs one BIC
  for the serialized finite-mesh circuit at the stated model parameters.
  Exact arithmetic does not certify an actual fabricated structure.
