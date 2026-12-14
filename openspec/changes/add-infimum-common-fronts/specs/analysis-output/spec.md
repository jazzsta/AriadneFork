## ADDED Requirements

### Requirement: Alpha-Wise Common Front Infimum

Ariadne SHALL compute a synthetic infimum front from the 2D Pareto fronts of several RSAs. Each front SHALL be normalized by its own `L_mst` and `D_sat` before pooling its points with the other fronts. For every alpha in `DEFAULT_FRONT_ALPHAS`, the infimum SHALL use the componentwise minima of `L / L_mst` and `(D/N) / D_sat` across all supplied points at that alpha.

#### Scenario: Componentwise minimum per alpha
- **GIVEN** two normalized fronts with points at the same alpha
- **WHEN** the infimum is computed
- **THEN** its length coordinate is the smaller of the two length ratios
- **AND** its travel coordinate is the smaller of the two travel ratios

#### Scenario: Raw fronts are normalized first
- **GIVEN** two fronts with absolute `(L, D/N)` costs
- **WHEN** the infimum is computed
- **THEN** each front is divided by its own `L_mst` and `D_sat`
- **AND** the minima are taken from the normalized values

### Requirement: Infimum Alpha Coverage

The infimum SHALL contain exactly one point per requested alpha. When no point exists at an alpha, the previous non-empty infimum point SHALL be carried forward; leading gaps SHALL use the first available point.

#### Scenario: Missing alpha inherits the previous point
- **GIVEN** a front that has no point at an intermediate alpha
- **WHEN** the infimum is computed
- **THEN** that alpha uses the previous non-empty infimum point

#### Scenario: Default grid produces 120 points
- **WHEN** `infimum_pareto_front()` is called without an alpha grid on a non-empty set of fronts
- **THEN** it returns exactly 120 points
- **AND** every point has finite length and travel coordinates

### Requirement: Overall and Batch-Wide Common Fronts

Ariadne SHALL compute one overall infimum across all analyzed RSAs and SHALL compute a batch-wide common front for every batch that contributes valid fronts.

#### Scenario: Overall and per-batch fronts are available
- **GIVEN** two batches with at least one valid front each
- **WHEN** the multivariate workflow runs
- **THEN** an overall infimum is available for both reports
- **AND** a batch-wide common front is available for each batch

### Requirement: Synthetic Fronts in Multivariate Reports

The clustering report SHALL display the overall infimum front. The PERMANOVA/PERMDISP report SHALL display the overall infimum in black and each batch-wide common front as a dashed line in that batch's color. Traces SHALL be toggleable, carry no RSA hover payload, and plot only non-dominated points, keeping the first duplicate. Plotted markers SHALL report their alpha and both costs on native hover. Plot cleaning SHALL NOT modify the 120-point CSV front.

#### Scenario: Clustering overlay
- **WHEN** the single-batch clustering HTML report is written
- **THEN** its figure contains a line trace named `Infimum front`

#### Scenario: PERMANOVA/PERMDISP overlays
- **WHEN** the multi-batch PERMANOVA/PERMDISP HTML report is written
- **THEN** its figure contains a black `Infimum front` trace
- **AND** it contains one `<batch> common front` trace per batch
- **AND** each batch front uses that batch's color

#### Scenario: No RSA hover panel for synthetic fronts
- **GIVEN** a synthetic infimum or batch common front point
- **WHEN** the user hovers over it
- **THEN** no RSA tree panel is shown
- **AND** the native hover label reports the alpha value
- **AND** it reports the length and travel ratios

#### Scenario: Dominated points are hidden in plots
- **GIVEN** a synthetic front containing dominated points or duplicate coordinates
- **WHEN** the report draws that synthetic front
- **THEN** dominated points are omitted from the trace
- **AND** duplicate coordinates are drawn only once
- **AND** each remaining marker uses the front's line color
- **AND** its native hover label reports the retained point's alpha and both costs
