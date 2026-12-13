# Ariadne 0.3.5 Release Inventory

## Baseline

The comparison baseline is Ariadne **0.3.1**. It reports absolute 2D Pareto costs and keeps the front, random, and sampling paths in plant-specific cost units. It has no common-objective-space clustering or PERMANOVA/PERMDISP workflow.

## Added in 0.3.5

### Common objective space

- Normalized coordinates `L / L_mst` and `(D/N) / D_sat`.
- Common-space production cost for the front, random baseline, and region-classification sampler.
- Ratio-based 2D Pareto and sampling plots.
- `L_mst`/`D_sat` common-space references and `L_steiner`/`D_frontsat` tradeoff references exposed in the Pareto CSV alongside absolute costs.

### Multivariate workflows

- Ward clustering for single batches with automatic `k` selection by silhouette.
- PERMANOVA and PERMDISP for multiple batches.
- Global tests, pairwise tests when either global test is significant, and Benjamini-Hochberg correction.
- Interactive clustering and PERMANOVA/PERMDISP HTML reports.

### Sampling and reporting

- Default sampling count 2000.
- Default region radius 1.0.
- Quartic sampling weight `(1 - d_norm²)²`.
- Determinate 2D and 3D front-generation progress in the loading window.
- Digitized `Ramosity`/`Centered Ramosity` and straightened variants documented in the CSV field reference.

### Architecture

- `analyze.py` orchestrates single- and multi-RSA workflows.
- `quantify_cos.py` contains clustering, PERMANOVA, and PERMDISP statistics.
- `visual_js.py` contains Plotly, HTML, and JavaScript rendering.
- Research comparisons remain on the raw non-normalized analytical pipeline.

## Changed in 0.3.5

| Area | 0.3.1 | 0.3.5 |
|---|---|---|
| 2D plot costs | Absolute total length and average travel | `L / L_mst` and `(D/N) / D_sat` |
| Front cost | Excess-over-best internally, absolute reporting | Common-space optimization and reporting |
| Random baseline | Raw candidate evaluation | Common-space candidate evaluation when greedy rounds are used |
| Sampling optimization | Raw candidate evaluation | Common-space candidate evaluation |
| Sampling default count | 5000 | 2000 |
| Sampling default radius | 0.5 | 1.0 |
| Sampling weight | Linear decline `1 - d_norm` | Quartic `(1 - d_norm²)²` |
| Multi-batch comparison | Not available | PERMANOVA and PERMDISP |
| Single-batch grouping | Not available | Ward clustering |
| Renderer | Mixed into analysis modules | `visual_js.py` |
| Research cost path | Shared functions | Explicit raw path isolated from production normalization |

## Fixed in 0.3.5

- Production plots no longer show plant-specific absolute costs.
- Random and semi-random candidate evaluation now uses the same normalized cost as the front.
- Research comparisons no longer accidentally use the production normalized cost.
- Version references and documentation now identify 0.3.5.

## Verification

- Full test suite: **259 passed, 1 skipped**.
- OpenSpec validation: **7 passed, 0 failed**.
- `uv lock --check`: passed.
- `py_compile`: passed.
- `git diff --check`: passed.

## Release files

- `src/ariadne_roots/analyze.py`
- `src/ariadne_roots/main.py`
- `src/ariadne_roots/pareto_functions.py`
- `src/ariadne_roots/quantify.py`
- `src/ariadne_roots/quantify_cos.py`
- `src/ariadne_roots/research.py`
- `src/ariadne_roots/visual_js.py`
- `README.md`
- `CHANGELOG.md`
- `docs/README.md`
- `docs/output-fields.md`
- `docs/scientific-methods.md`
- `pyproject.toml`
- `uv.lock`
- `tests/`

## Unchanged

- Trace GUI and tracing workflow.
- 3D path-tortuosity algorithm and reports.
- 3D random spanning-tree baseline.
- Raw research analytical, fixed-spacing, and randomization comparisons.
- The digitized-RSA report and its measurement definitions.
