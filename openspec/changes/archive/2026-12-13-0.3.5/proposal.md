## Why

Ariadne 0.3.5 moves the 2D analysis, optimization, randomization, and reporting workflow into the common excess-over-best objective space. It also separates orchestration from statistics and rendering, adds clustering and PERMANOVA/PERMDISP reports for the common space, and updates the sampling defaults and kernel.

The 0.3.1 release still reported absolute 2D costs in the plots and kept the analytical, random, and sampling paths in plant-specific cost units. This release makes the common-space representation consistent across the front, random baseline, sampling, plots, and multivariate analyses.

## What Changes

- **Common-space normalization.** Production 2D costs use `L / L_mst` and `(D/N) / D_sat`.
- **Normalized analytical and randomized paths.** The 2D front, random baseline, and region-classification sampler evaluate candidates with the common-space cost.
- **Normalized plots.** Static and interactive Pareto and sampling plots display `L / L_mst` and `(D/N) / D_sat`.
- **CSV references.** The Pareto CSV retains absolute straightened costs, exposes `L_mst` and `D_sat` as common-space references, and exposes `L_steiner` and `D_frontsat` as the tradeoff references used by `Length_ratio` and `Distance_ratio`.
- **Clustering.** Single-batch Ward clustering is reported in the common objective space with automatic silhouette-based `k` selection.
- **PERMANOVA and PERMDISP.** Multi-batch comparisons use Euclidean distances in the common objective space, with global and pairwise permutation tests and Benjamini-Hochberg correction.
- **Sampling defaults.** The default sampling count is 2000 and the default radius is 1.0.
- **Quartic weighting.** Region classification uses the smooth compact kernel `(1 - d_norm²)²`.
- **Module separation.** `analyze.py` is the workflow orchestrator, `quantify_cos.py` contains common-objective-space statistics, and `visual_js.py` owns interactive rendering.
- **Research isolation.** The research workflow keeps the raw non-normalized analytical and semi-random generators for comparisons with the older fixed-spacing workflows; production normalized functions are not used there.
- **Version and documentation.** The package and documentation identify version 0.3.5.

## Impact

- Affected specs: `analysis-output`, `csv-output`, `gui`, `documentation`, `testing`
- Affected code:
  - `src/ariadne_roots/analyze.py`
  - `src/ariadne_roots/pareto_functions.py`
  - `src/ariadne_roots/quantify.py`
  - `src/ariadne_roots/quantify_cos.py`
  - `src/ariadne_roots/main.py`
  - `src/ariadne_roots/research.py`
  - `src/ariadne_roots/visual_js.py`
- Affected outputs:
  - 2D Pareto PNG/SVG/HTML plots
  - region-sampling HTML
  - clustering HTML
  - PERMANOVA/PERMDISP HTML
  - 2D Pareto CSV interpretation
- **Compatibility:** production 2D plots now use ratios rather than absolute costs. The CSV continues to provide absolute straightened costs and also provides the ratios. The research module remains on the raw path.
