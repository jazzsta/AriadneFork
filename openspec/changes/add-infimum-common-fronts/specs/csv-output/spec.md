## ADDED Requirements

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
