# Supplemental Material: data and code / 补充材料数据与代码

Data and code for the Supplemental Material of *What Scattering Reveals
about Two-Photon Bound States in the Continuum*, including the Python
electrostatics calculation for Fig. S6.

## Run / 运行

Use Python 3.11 or 3.12 from this directory:

```sh
python -m pip install -r requirements.txt
python reproduce_sm.py --out results
```

Use a new or empty output directory. Use `python3` if that is the
interpreter name on your computer. No solver license or remote service
is required for the packaged Python checks. `--only s6 s7` runs the
wavepacket and circuit modules. `--only s4 --full-s4` also runs the full
Fig. 2 sweep and 216 paired noisy S4 trials. The default S4 entry includes
six clean three-mode fits, the regular-energy example and the five-mode
example. See each module's README for direct commands and output meanings.

| SI scope | Reproducible result |
|---|---|
| **S1–S2** | Eight-sample one-photon calibration; two quadratic zeros with signed counts 2 and 0; rank-two interaction check. |
| **S3–S4 / Fig. S1** | Complex port inversion and Loewner singular spectra, five-mode sufficient-sample example, and seed-pinned S4 noise table. |
| **S4 / Fig. S2** | Eq. (S36) Models I and II: synthesize and fit separately, recover 0.438 in Model I and no dark level in Model II. One-sided counts 2→3 vs 2→2; local log slopes 1 vs 2. |
| **S5 / Figs. S3 and S4** | 300-site/745-term histories; equal-trace R/S with distinct dark energies; projector displacement at unchanged scattering and residue growth under detuning. Also includes the exact four-realization certificate and two occupation spectra. |
| **S6 / Fig. S5** | Six families of complex packet matrices from forward integration and seeded receiver scans at both noise levels; separate monochromatic check. |
| **S7 / Fig. S6** | The 3D vacuum cell is solved anew in Python. Field, capacitance, finite-lead evolution and synthetic port spectra are regenerated; the independent Eq. (S50) transmon calculation is also checked. |

The reference PDF for Fig. S6 is included. For the source-figure mapping of Figs. S1–S5, see `reference/PROVENANCE.md`. The full S7 electrostatics calculation uses several GiB of memory; its module README gives a smaller test.
The scripts reproduce the listed numerical or exact evidence, not every
analytic proof or visual design decision. The full hypotheses and proofs
remain in the Supplemental Material. Sample-node checks do not
replace exact identities. Small numerical residuals can vary with BLAS.
No records in this package are experimental measurements.

## 中文速览

这是单独的 SM 包。主入口会运行数值对照、完整波包积分和电路后处理。
S4 完整的固定随机种子噪声表用 `--only s4 --full-s4` 复算。S6 中，
真暗和近暗都可能呈现有限带宽相位反转；代码不把它当成严格 BIC 证书。
S7 从几何与边界条件开始求解，不读取旧场或旧散射结果。完整覆盖范围见各节说明。
