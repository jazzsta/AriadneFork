## 1. Common objective space

- [x] 1.1 Define `L / L_mst` and `(D/N) / D_sat` as the production 2D coordinates.
- [x] 1.2 Use the normalized excess-over-best cost for analytical front generation.
- [x] 1.3 Use the normalized cost for random-baseline candidate evaluation.
- [x] 1.4 Use the normalized cost for region-classification sampling.
- [x] 1.5 Keep the raw non-normalized research path isolated from production normalization.

## 2. Plotting and CSV

- [x] 2.1 Display common-space ratios in static Pareto plots.
- [x] 2.2 Display common-space ratios and hover labels in interactive Pareto plots.
- [x] 2.3 Display common-space ratios in static and interactive sampling plots.
- [x] 2.4 Retain absolute straightened costs and expose `L_mst`/`D_sat` and `L_steiner`/`D_frontsat` in the Pareto CSV.

## 3. Multivariate workflows

- [x] 3.1 Implement Ward clustering with silhouette-based `k` selection.
- [x] 3.2 Add interactive clustering HTML reports with toggling and isolation.
- [x] 3.3 Implement global PERMANOVA and PERMDISP.
- [x] 3.4 Implement pairwise tests with Benjamini-Hochberg correction.
- [x] 3.5 Add interactive PERMANOVA/PERMDISP HTML reports with group hulls.

## 4. Sampling defaults

- [x] 4.1 Set the default sample count to 2000.
- [x] 4.2 Set the default radius to 1.0.
- [x] 4.3 Replace the linear sampling weight with the quartic kernel `(1 - d_norm²)²`.

## 5. Architecture and progress

- [x] 5.1 Make `analyze.py` the single- and multi-RSA orchestrator.
- [x] 5.2 Move common-objective-space statistics to `quantify_cos.py`.
- [x] 5.3 Move Plotly/HTML/JavaScript rendering to `visual_js.py`.
- [x] 5.4 Add determinate 2D and 3D front-generation progress.

## 6. Documentation and packaging

- [x] 6.1 Update README, scientific-methods, output-fields, and CHANGELOG.
- [x] 6.2 Set the package version to 0.3.5 in `pyproject.toml` and `uv.lock`.
- [x] 6.3 Update OpenSpec current specifications and project context.
- [x] 6.4 Update documentation and asset links to 0.3.5.
- [x] 6.5 Document digitized and straightened Ramosity fields in the CSV reference.

## 7. Verification

- [x] 7.1 Update stale travel-distance and front expectations for average 2D costs.
- [x] 7.2 Add quartic-kernel and sampling-default tests.
- [x] 7.3 Add normalized-cost and multiple-base-connection tests.
- [x] 7.4 Add research raw-path verification tests.
- [x] 7.5 Remove redundant GUI layout and obsolete generator-equivalence tests.
- [x] 7.6 Run the full test suite: **259 passed, 1 skipped**.
- [x] 7.7 Validate OpenSpec: **7 passed, 0 failed**.
- [x] 7.8 Verify `uv lock --check`, `py_compile`, and `git diff --check`.

## 8. Review gate

- [x] 8.1 Present the common-space normalization, multivariate workflows, defaults, and test results for review.
- [x] 8.2 Confirm that the 3D path-tortuosity pipeline is unchanged.
- [x] 8.3 Confirm that research comparisons remain on the raw non-normalized path.

## 9. Corrected common-space references

- [x] 9.1 Replace the misleading `L_best` symbol with `L_mst` in the production package, CSV fields, plots, and docs.
- [x] 9.2 Use `L_mst` and `D_sat` for plots, infimum fronts, random baseline, and sampling; keep `Length_ratio` and `Distance_ratio` on the front corners.
- [x] 9.3 Keep the front-resulting `L_steiner` and `D_frontsat` corners only for the paper-defined `Tradeoff` metric and its components.
- [x] 9.4 Add `L_mst`, `D_sat`, `L_steiner`, and `D_frontsat` to the Pareto CSV and scaling coverage.
- [x] 9.5 Full suite after the reference correction: **285 passed, 1 skipped**.
- [x] 9.6 Document and test that `D_sat` is the direct satellite tree mean, not a greedy front endpoint.
