## ADDED Requirements

### Requirement: Synthetic-Front Documentation

The documentation SHALL describe the alpha-wise infimum formula, its normalization by each RSA's own `L_mst` and `D_sat`, the previous-point inheritance rule, and the 120-point contract.

#### Scenario: Scientific method documented
- **WHEN** a reader opens `docs/scientific-methods.md`
- **THEN** they find the componentwise infimum definition
- **AND** they find how missing alpha values are filled
- **AND** they find that plots hide dominated points while the CSV retains all 120 alpha pairs
- **AND** they find that plotted markers retain alpha/cost hover

#### Scenario: CSV layout documented
- **WHEN** a reader opens `docs/output-fields.md`
- **THEN** they find the 120-column layout and row-pair ordering
- **AND** the documentation explains that no header row is written

#### Scenario: README describes the overlays
- **WHEN** a reader opens `README.md`
- **THEN** the results and common-space sections mention the overall infimum, batch common fronts, and the new CSV
