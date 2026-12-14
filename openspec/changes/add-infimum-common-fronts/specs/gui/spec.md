## ADDED Requirements

### Requirement: Synthetic-Front Legend Interaction

The Analyzer reports SHALL expose every synthetic infimum and batch common front as its own legend entry so the user can toggle it together with the other report layers.

#### Scenario: Toggle an infimum front
- **GIVEN** a clustering or PERMANOVA/PERMDISP report with an infimum trace
- **WHEN** the user clicks the `Infimum front` legend entry
- **THEN** the trace is hidden or shown without changing the RSA points

#### Scenario: Toggle a batch common front
- **GIVEN** a multi-batch report with a batch common-front trace
- **WHEN** the user clicks that batch's common-front legend entry
- **THEN** only that synthetic front is hidden or shown

#### Scenario: Inspect the alpha of a synthetic point
- **GIVEN** a synthetic front with non-dominated alpha markers
- **WHEN** the user hovers over one marker
- **THEN** the native hover label shows the alpha value
- **AND** it shows the length and travel ratios
- **AND** no RSA tree panel opens
