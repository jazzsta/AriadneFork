## MODIFIED Requirements

### Requirement: Excess-over-Best CSV Coordinates

The Pareto CSV SHALL retain absolute straightened costs and SHALL also expose the common-objective-space coordinates.

#### Scenario: Absolute and ratio fields are present
- **WHEN** `split_analysis_results()` processes 2D analysis results
- **THEN** the Pareto report contains `Total root length (straightened)` and `Average travel distance (straightened)`
- **AND** it also contains `Length_ratio` and `Distance_ratio`
- **AND** `Length_ratio` equals `actual_length / L_best`
- **AND** `Distance_ratio` equals `actual_travel / D_sat`

#### Scenario: Ramosity fields are present
- **WHEN** `split_analysis_results()` processes 2D analysis results
- **THEN** `report_rsa_*.csv` contains `Ramosity` and `Centered Ramosity`
- **AND** `report_pareto_*.csv` contains `Ramosity (straightened)` and `Centered Ramosity (straightened)`
