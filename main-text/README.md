# Main text: data and code / 正文数据与代码

*What Scattering Reveals about Two-Photon Bound States in the Continuum*.
This companion package is separate from the LaTeX submission source. It
contains model parameters, synthetic input data where needed, programs
that recompute the three main results, checks, and the archived figure
assets. All computations use Δ as the energy unit.

## Quick start

From the folder containing `reproduce.py`, using Python 3.11 or 3.12:

```sh
python -m pip install -r requirements.txt
python reproduce.py --out results
```

If Python is installed as `python3`, use that name in both commands.
The output folder must be new or empty. The Python runner is the same on
Windows and Linux. No solver license or online service is required once
dependencies are installed. See `verification/ENVIRONMENT.txt` for the
tested versions. Run one section with `--only fig1`, `--only fig2`, or
`--only fig3`. Add `--full-fig2` to run the complete near-zero Fig. 2(d)
sweep, or `--regenerate-fig2` to regenerate the six synthetic input
datasets before decoding instead of reading the verified archived inputs.

| Module | Numerical or exact result | What it does not claim |
|---|---|---|
| `fig1/` | Computes the two quadratic zeros from the finite-band pair Green function and gets nine net counts of 2 and 0. Independently verifies the single-photon calibration and the two dark states in panel (a). | The plotted replay is not a pixel copy of the original artwork. |
| `fig2/` | Decodes complex synthetic port records without the true Kerr shifts, checks held-out reflections and pair kernels, and recovers one dark energy at 0.34. Also includes the S4 five-mode and fixed-seed noise checks. | This is not a laboratory detection. Numerical residuals depend on the platform. |
| `fig3/` | Recomputes all four onsite realizations and their two occupation spectra. Checks the exact boundary-preserving unitary and nonzero minor of rank three. | Exhaustion applies to this particular fixed scattering response, not to all degenerate onsite networks. |

The raw Fig. 2 records are compressed NumPy arrays; `fig2/README.md`
describes schemas and entry points. The optional full Figure 2 replay is
slower than the default representative sweep. Figure 3 output includes
the normalized occupations in CSV, a numerical audit in JSON, the
symbolic certificate and a regenerated figure.

The final vector PDFs are in `reference/manuscript_figures/`. Code paths
and scope are stated in each module. The S4 five-mode and 216-pair synthetic noise commands are listed in
`fig2/README.md`. They are optional, separate from the main entry point.
The additional S4 comparison at 0.438, the S6 finite-wavepacket tests,
and the S7 circuit simulations are not reproduced by this bundle. No
COMSOL or instrument data are claimed here. The
package does not execute as a LaTeX extension and is not a substitute
for the proofs or Supplemental Material.

## 中文速览

运行 `python reproduce.py --out results`，会依次核验三张主图的核心
数值或精确代数结论。各目录说明了哪些结果是从模型重新算出来的、哪些原图
只作为版式参照，以及默认和完整复算的入口。Fig. 2 用合成复振幅做反演，
不是实测；Fig. 3 的四种实现只针对论文给定的完整散射数据。目录中的
`MANIFEST.sha256` 记录交付文件的校验值，便于归档和后续上传。
