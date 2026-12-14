# csv-output Specification

## Purpose
Define CSV serialization, field naming, report layout, and unit-scaling behavior for Ariadne analysis outputs.
## Requirements
### Requirement: Clean CSV Serialization

All analysis results written to CSV SHALL serialize cleanly without Python type wrapper representations.

#### Scenario: CSV contains no numpy type strings
- **WHEN** analysis results are written to CSV
- **THEN** the CSV content does NOT contain "np.float64"
- **AND** the CSV content does NOT contain "np.int64"
- **AND** the CSV content does NOT contain "numpy"

#### Scenario: Array fields serialize as readable lists
- **GIVEN** results with array fields like "LR angles", "LR lengths"
- **WHEN** the results are written to CSV
- **THEN** array values appear as `[1.23, 4.56, 7.89]` not `[np.float64(1.23), ...]`

### Requirement: Numeric Field Type Safety

All numeric fields in the results dictionary SHALL be Python native types suitable for JSON/CSV serialization.

#### Scenario: Scalar fields are native Python types
- **WHEN** `analyze.analyze()` returns results
- **THEN** numeric scalar fields are `int` or `float`, not `numpy.int64` or `numpy.float64`

#### Scenario: Array fields contain native Python types
- **WHEN** `analyze.analyze()` returns results with array fields
- **THEN** each element in "LR angles", "LR lengths", "LR minimal lengths" is a Python `float`
- **AND** no element is an instance of `numpy.floating` or `numpy.integer`

### Requirement: Tradeoff and Common-Space CSV References

The Pareto CSV SHALL retain absolute straightened costs, the tradeoff components, and the common-objective-space reference values. `calculate_tradeoff()` SHALL use only the front-resulting corners `L_steiner` and `D_frontsat`.

#### Scenario: Absolute costs and references are present
- **WHEN** `split_analysis_results()` processes 2D analysis results
- **THEN** the Pareto report contains `Total root length (straightened)` and `Average travel distance (straightened)`
- **AND** it exposes `L_mst` and `D_sat` as common-space reference values
- **AND** `L_mst` is the critical-node MST length
- **AND** `D_sat` is the satellite tree’s mean direct base-to-tip distance
- **AND** it exposes `L_steiner` and `D_frontsat` as tradeoff reference values
- **AND** `L_steiner` is the minimum total length on the greedy front
- **AND** `D_frontsat` is the minimum average travel on the greedy front

#### Scenario: Tradeoff components use the front corners
- **WHEN** `calculate_tradeoff()` is called
- **THEN** `Length_ratio` equals `actual_length / L_steiner`
- **AND** `Distance_ratio` equals `actual_distance / D_frontsat`
- **AND** `Tradeoff` equals `Length_ratio / Distance_ratio`
- **AND** `L_mst` and `D_sat` are not used by `calculate_tradeoff()`

#### Scenario: Ramosity fields are present
- **WHEN** `split_analysis_results()` processes 2D analysis results
- **THEN** `report_rsa_*.csv` contains `Ramosity` and `Centered Ramosity`
- **AND** `report_pareto_*.csv` contains `Ramosity (straightened)` and `Centered Ramosity (straightened)`

### Requirement: 3D Dimensionless Field Scaling Exclusion

The scaling module SHALL exclude all 3D Pareto dimensionless fields from length-based scaling transformations.

Dimensionless fields are ratios and weights that have no length unit and should remain unchanged when converting between pixel and physical length units.

#### Scenario: 3D weight fields are not scaled
- **GIVEN** results containing `beta_3d`, `gamma_3d` (Pareto weight parameters)
- **WHEN** `scale_results()` is called with a scale factor
- **THEN** `beta_3d` and `gamma_3d` retain their original values
- **AND** the values remain in the range [0, 1]

#### Scenario: 3D epsilon fields are not scaled
- **GIVEN** results containing `epsilon_3d`, `epsilon_3d_material`, `epsilon_3d_transport`, `epsilon_3d_coverage`
- **WHEN** `scale_results()` is called with a scale factor
- **THEN** all epsilon fields retain their original values
- **AND** the values remain >= 1.0 (multiplicative distance indicator)

#### Scenario: Random tree 3D dimensionless fields are not scaled
- **GIVEN** results containing `beta_3d (random)`, `gamma_3d (random)`, `epsilon_3d (random)`, and related fields
- **WHEN** `scale_results()` is called with a scale factor
- **THEN** all random tree dimensionless fields retain their original values

### Requirement: Wide Synthetic-Front CSV

Ariadne SHALL write `report_infimum_<timestamp>.csv` when a non-empty overall infimum is available. The file SHALL have exactly one column per alpha in `DEFAULT_FRONT_ALPHAS` (120 columns) and SHALL NOT contain a header row.

The first two rows SHALL contain the overall infimum length ratios and travel ratios. When at least two batches contribute fronts, each batch-wide common front SHALL follow as an additional pair of rows in batch order.

#### Scenario: Single-batch layout
- **GIVEN** one batch with a valid overall infimum
- **WHEN** the synthetic-front CSV is written
- **THEN** the file contains 2 rows and 120 columns
- **AND** row 1 contains `L / L_mst` values
- **AND** row 2 contains `(D/N) / D_sat` values

#### Scenario: Three-batch layout
- **GIVEN** three batches with common fronts
- **WHEN** the synthetic-front CSV is written
- **THEN** the file contains 8 rows and 120 columns
- **AND** rows 1-2 are the overall infimum
- **AND** rows 3-8 are the three batch fronts in batch order

#### Scenario: Invalid front length is rejected
- **GIVEN** a front with fewer or more than 120 points
- **WHEN** the synthetic-front CSV is written
- **THEN** the writer raises `ValueError`

#### Scenario: Plot cleaning does not alter the CSV
- **GIVEN** a synthetic front containing dominated or duplicate points
- **WHEN** the synthetic-front CSV is written
- **THEN** all 120 alpha columns retain their original coordinate pairs
- **AND** the plot-only domination cleaning does not change the file

