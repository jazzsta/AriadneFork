# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Equal-axis preference in HTML plots.** Common-space HTML reports now default to equal x/y data scaling (`yaxis.scaleanchor="x"`, `scaleratio=1`) and include an **Equal axes** button that disables the anchor and restores independent autoranging.
- **Domination cleaning for infimum plots.** Interactive infimum/common-front traces hide dominated points and duplicate coordinates while `report_infimum_*.csv` keeps all 120 alpha pairs unchanged.

## [0.3.6] - 2026-12-13

Ariadne 0.3.6 adds alpha-wise infimum fronts: a synthetic overall common front across RSAs and, for multiple batches, a batch-wide common front per batch.

### Added

- **Synthetic common fronts.** An alpha-wise infimum across RSAs, with a batch-wide common front for each batch. The clustering report shows the overall infimum; the PERMANOVA/PERMDISP report shows the overall infimum in black and each batch front in its batch color.
- **Wide infimum CSV.** `report_infimum_<timestamp>.csv` stores 120 alpha columns, with the overall infimum first and one row pair per batch when several batches are analyzed.

### Changed

- Synthetic infimum/common fronts are toggleable from the report legend and deliberately carry no RSA hover payload.
- Every synthetic-front alpha is now a visible marker; its native hover label reports α and both costs.
- Clustering points now report their interpolated α in their hover labels.
- The clustering Voronoi guide now uses the nearest labeled RSA rather than the nearest centroid, so a plotted RSA cannot appear on the wrong side of the guide. It remains a visual guide, not an exact Ward boundary.
- **Corrected common-space references.** Removed the misleading `L_best` symbol from the production package and documentation. The common objective space for plots, sampling, and infimum fronts now uses `L_mst` (critical-node MST length) and `D_sat` (satellite tree mean direct base-to-tip distance). The paper-defined `Tradeoff` metric and its `Length_ratio`/`Distance_ratio` components use only the front-resulting `L_steiner` and `D_frontsat` corners; `D_frontsat` is the constrained minimum-travel corner, not the direct satellite mean.
- **GUI region-factor validation.** The Analyzer now accepts any positive finite region factor, matching the API; the previous `[0, 1]` restriction was removed.
- **Legacy code boundaries.** The raw `pareto_front()` and `pareto_cost()` paths moved to `research.py` and `legacy.py`; `pareto_functions.py` retains the production front, shared references, and 3D algorithms.

## [0.3.5] - 2026-12-08

Ariadne 0.3.5 moves the 2D analysis and reporting workflow into the common excess-over-best objective space and separates analysis orchestration from statistics and rendering.

### Added

- **Common objective-space reporting.** Pareto and sampling plots display `L / L_mst` and `(D/N) / D_sat`; the Pareto CSV retains absolute lengths along with the `L_mst` and `D_sat` normalizers.
- **Common-space random and semi-random generation.** Random baselines and region-classification sampling evaluate candidate attachments with the normalized excess-over-best cost.
- **Multiple root-base connections.** The analytical front, random baseline, and sampler support direct base-to-tip attachments when the input has more than one connection to the base.
- **Front-generation progress.** The loading window reports percentage progress for the 2D and 3D fronts.
- **Independent Ramosity and Centered Ramosity** metrics.

### Changed

- **Analysis architecture.** `analyze.py` is the orchestrator for single- and multi-RSA workflows, `quantify_cos.py` contains the cross-plant common-objective-space statistics, and `visual_js.py` owns Plotly/HTML/JavaScript rendering.
- **Region classification defaults.** The default sampling count is 2000 and the default neighborhood radius is 1.0.
- **Quartic weighting.** Sampling uses the smooth compact kernel `(1 - d_norm²)²`.
- **Pareto plots** now show ratios instead of absolute total length and average travel distance.

## [0.3.1] - 2026-11-14

Ariadne 0.3.1 restructures the CSV outputs, clarifies digitized versus straightened measurements, and fixes several measurement and scaling inconsistencies.

### Added

- **Separate CSV reports.** `report_rsa_*.csv` contains digitized RSA measurements, `report_pareto_*.csv` contains the straightened-RSA Pareto analysis, and `report_3d_*.csv` contains the optional 3D Pareto analysis.
- **Digitized costs in the RSA report.** `Total root length` and `Travel distance` are now reported from the original digitized graph.
- **Straightened cost names.** The corresponding Pareto fields are now `Total root length (straightened)` and `Travel distance (straightened)`.

### Changed

- Tradeoff components are now `Length_ratio` and `Distance_ratio`, with `Tradeoff = Length_ratio / Distance_ratio`.
- Scaling is dimension-aware: lengths use the scale factor, areas use its square, and inverse-length densities use its inverse.
- 3D corner tortuosity fields are no longer length-scaled.
- Documentation now describes the three CSV reports, the digitized/straightened distinction, and the corrected scaling rules.

### Fixed

- Corrected basal, branched, and apical zone boundaries so insertion segments are assigned to the correct zone.
- `find_lowermost_node_of_primary_root()` now identifies the primary root by `LR_index is None` and works with directed or undirected graphs.
- Corrected `calculate_tradeoff()` to use the ratio-based formulation from the referenced paper.
- Pareto front cleaning now removes weak dominance by sorting on both wiring and travel.

## [0.3] - 2026-11-09

Ariadne 0.3 keeps the trace GUI, analyze workflow, scaling, tradeoff fields, alpha interpolation, existing CSV field names, and 3D path-tortuosity analysis. The 2D scientific values can differ from 0.2.0 because the front generator, actual reference, and random baseline changed.

### Added

- **Analytical 2D Pareto front.** Replaced the steiner greedy 2D generator with a continuous analytical tip-preserving generator in fully greedy mode. New trees preserve every original tip, use binary branching, enforce the minimum-length/nude-zone constraint, and are rejected unless every tip is connected. Dominated front points are removed, and the actual reference is now the straightened RSA.
- **Randomized analytical 2D baseline.** `random_steiner_wrapper_analytical()` draws `alpha` uniformly from `[0, 1]` and uses `optimization_rounds = 0`, applying the same tip, branching, minimum-length, and completeness constraints as the front. `analyze()` uses 100 random trees by default; the GUI uses 500.
- **Optional region classification.** Sampling-based estimation of optimization level and local trade-off direction, with six optional CSV fields and GUI controls for enabling classification, sample count (default 5000), and region factor (default 0.5).
- **Interactive HTML reports.** Pareto and region-sampling reports include hover panels showing the corresponding RSA. Static PNG and SVG Pareto output is retained, and reports share a local `plotly.min.js`.
- **Research workflow.** Import-safe `ariadne_roots.research` module and `Ariadne0.3_Exploration.ipynb`, with headless graph loading through `quantify.get_graph_from_json()`.

### Changed

- 2D Pareto values, `alpha`, scaling distance, and tradeoff values can differ from 0.2.0 for the same input.
- `Total root length (random)`, `Travel distance (random)`, `alpha (random)`, and `scaling (random)` now describe the randomized analytical baseline rather than the 0.2.0 random-spanning-tree model.
- Version bumped to `0.3`; added `plotly` as a runtime dependency and JupyterLab, ipykernel, and nbconvert to the development dependencies.
- Updated `README.md` and the scientific-methods and output-field documentation.
- Analysis progress is now reported in a responsive loading window with per-file progress and phase labels.
- The Analysis Settings dialog now uses clearer option labels: numbering was removed, and the two options that add computation are marked with `->` (`-> Add path tortuosity to Pareto (3D, slower)` and `-> Run region classification (adds report columns)`).

## [0.2.0] - 2026-08-03

### Fixed

- README images/GIFs and internal doc links were broken on the PyPI project page (relative paths don't resolve through PyPI's readme renderer). Switched to absolute `raw.githubusercontent.com` / `github.com` URLs pinned to the `v0.2.0` tag.

### Note

This release promotes the 3D Pareto path tortuosity work from [0.2.0a1](#020a1---2026-02-18-pre-release) to stable. See that section below for the full feature list.

## [0.2.0a1] - 2026-02-18 (Pre-release)

### Added

- **3D Pareto path tortuosity analysis** (PR #19) - Major new capability for analyzing root system architecture in three dimensions
  - GUI checkbox "Add path tortuosity to Pareto (3D, slower)" in scale dialog for optional 3D analysis
  - 3D surface plot visualization using Delaunay triangulation for Pareto front
  - Surface colored by path coverage using viridis colormap with colorbar
  - Graceful fallback to scatter plot when triangulation fails (collinear points)
  - `enable_3d` parameter to `analyze()` function (default: True for backward compatibility)
- **Tradeoff calculation** for comparing actual root architecture to optimal Steiner/Satellite architectures (Conn et al., 2019)
  - New `calculate_tradeoff()` function computes Steiner (material-optimal) and Satellite (transport-optimal) points
  - 7 new CSV output fields: `Tradeoff`, `Steiner_length`, `Steiner_distance`, `Satellite_length`, `Satellite_distance`, `Actual_ratio`, `Optimal_ratio`
- **Alpha interpolation** for more precise characteristic alpha values in Pareto front analysis
  - `distance_from_front()` now interpolates between the two closest discrete alpha values
  - Returns Python floats (not strings) for clean CSV serialization
- Comprehensive test suite for 3D Pareto functions (`tests/test_pareto_3d.py`, `tests/test_scientific_integration.py`)
- Scientific documentation (`docs/scientific-methods.md`, `docs/output-fields.md`)
- Explicit exclusions in scaling.py for 3D ratio fields: "Path tortuosity", "alpha_beta"

### Fixed

- **3D Pareto robustness fixes:**
  - Cycle detection in `graph_costs_3d_path_tortuosity` now returns 3 inf values (was returning 2)
  - Division by zero protection for coincident nodes in path tortuosity calculation
  - Parameter validation: `alpha + beta <= 1` assertion in `pareto_cost_3d_path_tortuosity`
  - Invalid (alpha, beta) combinations now skipped in `pareto_front_3d_path_tortuosity`
- 3D results scaling now applied consistently with 2D results in main.py
- 3D plot internal scaling to match CSV output values
- Fixed `np.float64` serialization in CSV output for LR angles, lengths, and other numeric fields
- Fixed double-scaling bug in Pareto front graph visualization where data was scaled twice
- Restored "Tortuosity" key name in results dict (was incorrectly renamed during branch merge)

### Changed

- `plot_all_3d()` now uses triangulated surface instead of line plot for better visualization
- 3D analysis is optional via GUI checkbox (disabled by default for performance)
- Dimensionless ratio fields excluded from scaling transformation

**Note**: This is a pre-release version (alpha 1 of 0.2.0) for testing the new 3D Pareto analysis features.

## [0.1.0a1] - 2024-11-11 (Pre-release)

### Added

- `/test` command for running pytest with common options and filters
- `/changelog` command for maintaining CHANGELOG.md following Keep a Changelog format
- `/release` command for complete PyPI release workflow
- OpenSpec proposal system for managing development changes
- Comprehensive command integration (test, coverage, lint, changelog, pr-description, review-pr, release, cleanup-merged)
- CHANGELOG.md file following Keep a Changelog format

**Note**: This is a pre-release version (alpha 1) for testing the new command infrastructure.

## [0.0.3] - 2024-11-11

### Added

- Custom scaling dialog for converting pixel measurements to real-world units (#29)
- Support for mm, cm, and µm unit selection in GUI
- Automated scaling transformation applied to all measurements in CSV output
- Comprehensive test coverage for buffer calculation edge cases (#32)
- Security scanning documentation in README
- Claude commands for development workflow (`/coverage`, `/lint`, `/pre-merge-check`, `/pr-description`, `/review-pr`, `/cleanup-merged`)
- Improved CI workflow with uv best practices (#30)
- Coverage requirement enforcement in CI (90% threshold)

### Changed

- Pareto front visualizations now use improved buffer calculation
- Output CSV files include properly scaled measurements with units
- CI workflow migrated to use uv package manager
- Test framework with pytest and comprehensive fixtures

### Fixed

- Fixed buffer calculation for negative coordinates and zero values (#26)
- Fixed matplotlib errors when plotting degenerate coordinate ranges
- Fixed UnboundLocalError in buffer calculation with comprehensive test coverage

## [0.0.2] - 2024-06-27

### Added

- Initial release with core root system architecture analysis
- Pareto front analysis for optimal root networks
- Comprehensive trait calculations (lengths, angles, density, tortuosity)
- Tkinter GUI for interactive root analysis
- CSV export of analysis results
- Multi-file batch processing
- NetworkX-based graph algorithms for root networks

[Unreleased]: https://github.com/jazzsta/AriadneFork/compare/v0.3.6...HEAD
[0.3.6]: https://github.com/jazzsta/AriadneFork/compare/v0.3.5...v0.3.6
[0.3.5]: https://github.com/jazzsta/AriadneFork/compare/v0.3.1...v0.3.5
[0.3.1]: https://github.com/jazzsta/AriadneFork/compare/v0.3...v0.3.1
[0.3]: https://github.com/jazzsta/AriadneFork/compare/v0.2.0...v0.3
[0.2.0]: https://github.com/jazzsta/AriadneFork/compare/v0.2.0a1...v0.2.0
[0.2.0a1]: https://github.com/jazzsta/AriadneFork/compare/v0.1.0a1...v0.2.0a1
[0.1.0a1]: https://github.com/jazzsta/AriadneFork/compare/v0.0.3...v0.1.0a1
[0.0.3]: https://github.com/jazzsta/AriadneFork/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/jazzsta/AriadneFork/releases/tag/v0.0.2