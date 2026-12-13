## MODIFIED Requirements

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
