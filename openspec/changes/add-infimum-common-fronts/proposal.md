## Why

The common-objective-space reports currently plot individual RSA points and batch hulls, but do not summarize where the best achievable combination of length and travel lies across several RSAs. An alpha-wise infimum makes that envelope visible and gives downstream analyses a compact, 120-point synthetic reference that is independent of any one plant.

## What Changes

- **Infimum function.** Add `normalize_pareto_front()` and `infimum_pareto_front()` to `pareto_functions.py`. For every alpha, the infimum takes the componentwise minima of `L / L_mst` and `(D/N) / D_sat` across the supplied fronts; missing alphas inherit the previous non-empty point.
- **Overall and batch fronts.** Compute one overall infimum across all RSAs and, for multiple batches, one batch-wide common front per batch.
- **Wide CSV.** Write `report_infimum_<timestamp>.csv` with 120 columns. The first two rows are the overall infimum length and travel ratios; each batch adds one row pair when multiple batches are analyzed.
- **Clustering overlay.** Add the overall infimum front to the single-batch clustering report.
- **PERMANOVA/PERMDISP overlay.** Add the overall infimum in black and each batch-wide common front in its batch color.
- **Interaction and hover.** Front traces are toggleable from the legend but carry no RSA hover payload because they do not represent individual RSAs.
- **Documentation and tests.** Document the algorithm, CSV layout, and overlays, and add unit tests for normalization, alpha inheritance, the 120-point contract, CSV layout, and rendered traces.

## Impact

- Affected specs: `analysis-output`, `csv-output`, `gui`, `documentation`, `testing`
- Affected code:
  - `src/ariadne_roots/pareto_functions.py`
  - `src/ariadne_roots/analyze.py`
  - `src/ariadne_roots/visual_js.py`
  - `src/ariadne_roots/main.py`
- Affected outputs:
  - `report_infimum_<timestamp>.csv` (new)
  - clustering HTML
  - PERMANOVA/PERMDISP HTML
- **Compatibility:** existing CSV reports and plots keep their current data; the new report and traces are additive.
