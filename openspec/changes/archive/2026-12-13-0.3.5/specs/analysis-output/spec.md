## ADDED Requirements

### Requirement: Common Objective-Space Optimization

The production 2D analysis SHALL evaluate analytical and randomized candidates in the common excess-over-best objective space.

#### Scenario: Analytical front uses normalized costs
- **WHEN** `pareto_front_excess_best()` evaluates an alpha value
- **THEN** each candidate is scored with `α·L/L_mst + (1−α)·(D/N)/D_sat`

#### Scenario: Semi-random sampling uses normalized costs
- **WHEN** `estimate_rounds_for_region()` samples semi-random architectures with `normalized_cost=True`
- **THEN** candidate attachments are evaluated with the same common-space cost

#### Scenario: Research path stays raw
- **WHEN** `research.sample_region()` is called with its default arguments
- **THEN** it uses `normalized_cost=False`
- **AND** its semi-random helper passes `cost_function_factory=None`

### Requirement: Common Objective-Space Clustering

Ariadne SHALL support Ward clustering of a single batch in the common objective space.

#### Scenario: Automatic cluster count
- **GIVEN** a single batch with at least three valid common-space points
- **WHEN** clustering is run
- **THEN** candidate solutions over `k = 2` through `min(8, n_points − 1)` are evaluated
- **AND** the solution with the highest silhouette score is selected

#### Scenario: Raw common-space coordinates
- **GIVEN** points described by `L/L_mst` and `(D/N)/D_sat`
- **WHEN** Ward clustering is run
- **THEN** no PCA, PCoA, or extra standardization is applied

### Requirement: PERMANOVA and PERMDISP in the Common Objective Space

Ariadne SHALL compare multiple batches using PERMANOVA and PERMDISP on Euclidean distances in the common objective space.

#### Scenario: Global tests
- **GIVEN** more than one batch with at least two valid points per batch
- **WHEN** the multivariate workflow runs
- **THEN** global PERMANOVA and PERMDISP are reported

#### Scenario: PERMDISP internal ordination
- **WHEN** PERMDISP is run
- **THEN** the Euclidean distances in `[L/L_mst, (D/N)/D_sat]` are used to form the distance matrix
- **AND** PERMDISP uses scikit-bio’s internal PCoA ordination to compute distances to group medians
- **AND** no PCA/PCoA is applied to the plotted coordinates or to PERMANOVA
- **AND** 999 permutations are used by default

#### Scenario: Pairwise tests and correction
- **GIVEN** a significant global PERMANOVA or PERMDISP result
- **WHEN** pairwise tests are run
- **THEN** pairwise p-values are Benjamini-Hochberg adjusted separately for PERMANOVA and PERMDISP
- **AND** a pair is called different when either adjusted test is significant

#### Scenario: Global statistics shown in the plot
- **WHEN** the PERMANOVA/PERMDISP HTML report is written
- **THEN** the objective-space plot includes a statistics card with the global PERMANOVA and PERMDISP statistics, p-values, significance labels, sample count, group count, alpha, and permutation count

## MODIFIED Requirements

### Requirement: Common Objective-Space Plot Presentation

The 2D Pareto visualization pipeline SHALL display costs as excess-over-best ratios, not absolute lengths.

#### Scenario: Static Pareto plot uses ratios
- **GIVEN** 2D Pareto analysis results from `analyze.analyze()`
- **WHEN** `plot_all()` is called
- **THEN** the x-axis is `L / L_mst`
- **AND** the y-axis is `(D/N) / D_sat`
- **AND** the front, actual tree, and random trees are normalized by `L_mst` and `D_sat`, not by front minima

#### Scenario: Interactive Pareto plot uses ratios
- **GIVEN** 2D Pareto results with hover payloads
- **WHEN** `visual_js.save_pareto_html()` is called
- **THEN** the Plotly axes and hover labels use `L / L_mst` and `(D/N) / D_sat`

### Requirement: Region Sampling Kernel and Defaults

The region-classification sampler SHALL default to 2000 samples and radius 1.0, and SHALL weight accepted points with a quartic kernel.

#### Scenario: Default sampling parameters
- **WHEN** `estimate_rounds_for_region()` is called without sampling parameters
- **THEN** `n_samples` defaults to 2000
- **AND** `region_factor` defaults to 1.0

#### Scenario: Quartic proximity weight
- **GIVEN** a sampled tree at normalized elliptical distance `d_norm` from the actual tree
- **WHEN** `d_norm` is between 0 and 1
- **THEN** its weight is `(1 - d_norm²)²`
- **AND** samples outside the ellipse have weight zero
