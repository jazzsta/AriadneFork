## ADDED Requirements

### Requirement: Common Objective-Space Workflow Tests

The test suite SHALL cover the common-space production and research paths.

#### Scenario: Normalized cost factory
- **WHEN** `excess_over_best_cost_factory()` is evaluated
- **THEN** the wiring and travel terms are normalized by `L_best` and `D_sat`
- **AND** the active travel divisor is respected

#### Scenario: Sampling defaults and kernel
- **WHEN** `estimate_rounds_for_region()` is inspected or called with defaults
- **THEN** `n_samples` is 2000 and `region_factor` is 1.0
- **AND** the quartic weight is 1 at the center and 0 at the boundary

#### Scenario: Research raw path
- **WHEN** research helpers are called
- **THEN** they disable the production normalizers
- **AND** `research.sample_region()` defaults to `normalized_cost=False`

#### Scenario: Multiple base connections
- **WHEN** the excess-best generator is called with `multiple_base_connections=True`
- **THEN** it can produce more than one attachment to the base
