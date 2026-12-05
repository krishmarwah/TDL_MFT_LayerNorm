# LayerNorm and principal consensus

A standalone CPU study of whether feature centering changes agreement under repeated uniform attention. The ambient value spectrum stays (3,2,-1), while its compression to the centered feature plane crosses from two positive eigenvalues to one. The project derivation notes and unchanged pilot are in `references/`.

Read the [results report](runs/paper/report.md), [numerical manifest](runs/paper/manifest.json), and [data dictionary](reports/data-dictionary.md). The full run contains 1,024 paired starts at each of 24 angles, two horizons (2,000 and 10,000), three 101×101 basin grids, 600 derivative/energy checks, and twelve positive-epsilon mode checks. Four figures are saved as vector PDF and 320-dpi PNG.

The [five-page research paper](output/pdf/layernorm-consensus-paper.pdf) includes the theory, background, experimental setup, results, discussion and eight external references. Its [editable LaTeX sources and build instructions](paper/README.md) include all four paper figures and a standalone bibliography.

## Install and test

Tested on macOS arm64 with CPython 3.14.7. The implementation uses Python 3.11+ APIs. The exact tested dependency pins below were verified with Python 3.14; other Python versions can install compatible dependencies with `python -m pip install -e '.[test]'` instead. NumPy and Matplotlib are the only runtime dependencies; pytest is for verification.

```bash
cd layernorm-consensus
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pytest -q
```

The exact full authoring environment, including the PDF inspection tool, is exported separately in `environment-authoring.txt`. PDF inspection is not needed to reproduce experiments or figures.

## Reproduce

Run the complete paper pipeline with one command after installation:

```bash
python -m layernorm_consensus pipeline --profile paper --out runs/reproduction
```

Use a new, empty output directory for each numerical run; existing results are protected against overwriting. A smoke run exercises every experiment at reduced sweep/grid sizes (the exact 256-pair pilot still runs):

```bash
python -m layernorm_consensus pipeline --profile smoke --out runs/smoke-check
```

Individual stages and rendering from the delivered results:

```bash
python references/LayerNorm-Pilot.py
python -m layernorm_consensus run --profile paper --out runs/new-paper
python -m layernorm_consensus plot --run runs/new-paper
python -m layernorm_consensus report --run runs/new-paper
python -m layernorm_consensus plot --run runs/paper
python -m layernorm_consensus report --run runs/paper
```

Plot/report read persisted arrays, tables and metadata; they never rerun trajectories. Numerical manifests include checksums and source hashes. A missing, modified or incompatible numerical artifact causes a clear error. Derived intervals and summaries are also saved. Output paths and links work when this whole repository is moved. Keep reports under `runs/<name>` to preserve their relative reference links.

Default settings are mirrored in `configs/paper.json` and `configs/smoke.json`. Override with, for example, `--config configs/paper.json`; copied JSON settings can change horizons, sample size and odd grid resolution. η=0.1 is held fixed in this calibrated study. CLI and figure rotation angles are degrees; basin chart coordinates α and s are radians. All RNG seeds are explicit in the configuration and manifest.

## Mathematical contract

The array convention is **batch × tokens × features**, in float64. Matrix action on row tokens is by the transpose. Token means preserve the token axis for broadcasting; feature centering and normalization use the last axis. Every layer is synchronous. The physical LayerNorm state and reduced state satisfy `x = sqrt(3) * u @ Q.T`; ideal physical tokens have norm √3, while reduced tokens have norm one. Positive-epsilon states are never renormalized to the unit sphere. No hidden epsilon is inserted into ideal normalization, which fails explicitly if undefined.

Three independently checkable functions implement ambient 3D L2, physical LayerNorm, and the reduced map in `dynamics.py`. A specialized two-token loop is tested against the reference on sampled trajectories and classifications. It runs fixed horizons without early stopping, batches grid evaluations and retains only checkpoints. A small benchmark, actual stage timings and peak process RSS are in each manifest.

The global sufficient theorem developed in the paper requires a symmetric compressed matrix, a simple largest eigenvalue, a positive second eigenvalue, and η‖A‖₂<1/2. The rank-one equality case has a separate two-token argument. Negative κ permits an open antipodal basin alongside locally stable principal consensus. Finite-depth labels and empirical proportions are reported separately from these mathematical statements. The positive-epsilon theorem is local.

The separately named **ordinary L2 2D counterexample**, with diag(3,-1), concerns Theorem 1 as printed in [Altafini, arXiv:2610.13518v1, Section III](https://arxiv.org/html/2610.13518v1#S3). It is different from the controlled **ambient L2 3D** experiment, whose second eigenvalue is always +2. The paper develops the consensus proof and source comparison; the original internal derivation notes are retained for project provenance.

## Delivered artifacts

| Artifact | Purpose |
|---|---|
| [Report](runs/paper/report.md) | Question, assumptions, measured results, captions and limitations |
| [Figure 1](runs/paper/figures/figure_1.png) / [PDF](runs/paper/figures/figure_1.pdf) | Same centered tokens, two outcomes |
| [Figure 2](runs/paper/figures/figure_2.png) / [PDF](runs/paper/figures/figure_2.pdf) | Local multiplier and random-start proportions |
| [Figure 3](runs/paper/figures/figure_3.png) / [PDF](runs/paper/figures/figure_3.pdf) | Basin geometry and exact invariant sets |
| [Figure 4](runs/paper/figures/figure_4.png) / [PDF](runs/paper/figures/figure_4.pdf) | Four positive-epsilon modes |
| [Manifest](runs/paper/manifest.json) | Configuration, seeds, source provenance, numerical runtimes |
| [Validation record](reports/validation.json) | Clean installation, test, pipeline and visual checks |
| [Full interval table](runs/paper/opposition_intervals.csv) | All angles, methods, horizons and Wilson intervals |
| [Transition table](runs/paper/label_transitions.csv) | All 3×3 label transitions, including zero cells |

There are no pilot regression discrepancies. The report retains unresolved finite-depth basin states; their existence does not contradict the analytic equality-case limit theorem. Scientific scope is uniform attention with tied symmetric weights, unit gains and zero biases.
